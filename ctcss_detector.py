#!/usr/bin/env python3
"""RTL-SDR CTCSS detection POC

Listen on a given frequency, FM demodulate, and detect standard CTCSS tones.
"""

import argparse
import logging
import math
#import os
#import sys
import time

import numpy as np
from scipy import signal
from rtlsdr import RtlSdr
'''
# Comprehensive workaround for missing rtlsdr symbols (dithering, GPIO, etc.)
import ctypes
_original_cdll_getattr = ctypes.CDLL.__getattr__

def _patched_cdll_getattr(self, name):
    # Stub out any missing rtlsdr functions
    if name.startswith('rtlsdr_'):
        def stub(*args, **kwargs):
            return 0
        return stub
    return _original_cdll_getattr(self, name)

ctypes.CDLL.__getattr__ = _patched_cdll_getattr

try:
    from rtlsdr import RtlSdr

    # Workaround for older librtlsdr builds that may return 0 from rtlsdr_get_tuner_gains
    # (pyrtlsdr treats 0 as failure). This ensures we can still open device with fallback.
    _orig_init_device_values = RtlSdr.init_device_values

    def _safe_init_device_values(self):
        try:
            _orig_init_device_values(self)
        except Exception as e:
            logging.warning('Init device values failed (%s), using fallback gains and defaults', e)
            try:
                self.gain_values = [0]
                self.valid_gains_db = [0.0]
                self.set_sample_rate(self.DEFAULT_RS)
                self.set_center_freq(self.DEFAULT_FC)
                # do not set gain if this is likely to fail
            except Exception:
                pass

    RtlSdr.init_device_values = _safe_init_device_values

except ImportError:
    print("Please install pyrtlsdr (pip install pyrtlsdr)")
    sys.exit(1)
'''
CTCSS_TONES_HZ = [
    67.0, 71.9, 74.4, 77.0, 79.7, 82.5, 85.4, 88.5, 91.5, 94.8, 97.4, 100.0,
    103.5, 107.2, 110.9, 114.8, 118.8, 123.0, 127.3, 131.8, 136.5, 141.3,
    146.2, 151.4, 156.7, 162.2, 167.9, 173.8, 179.9, 186.2, 192.8, 203.5,
    210.7, 218.1, 225.7, 233.6, 241.8, 250.3, 254.1,
]


def goertzel_power(data, fs, f_target):
    n = len(data)
    if n <= 0:
        return 0.0
    k = int(0.5 + (n * f_target) / fs)
    omega = (2.0 * math.pi * k) / n
    coeff = 2.0 * math.cos(omega)

    q0 = 0.0
    q1 = 0.0
    q2 = 0.0
    for x in data:
        q0 = coeff * q1 - q2 + x
        q2 = q1
        q1 = q0

    power = q1 * q1 + q2 * q2 - coeff * q1 * q2
    return power if power >= 0 else 0.0


def fm_demodulate(iq, sample_rate):
    """FM demodulate complex IQ samples into baseband audio (Hz deviation)."""
    phase = np.angle(iq)
    unwrapped = np.unwrap(phase)
    d_phase = np.diff(unwrapped)
    d_phase = np.concatenate(([d_phase[0]], d_phase))

    # Scale to frequency deviation (Hz)
    # d_phase is in radians per sample, so multiply by sample_rate/(2*pi)
    fm_audio = d_phase * (sample_rate / (2.0 * math.pi))
    return fm_audio


def resample_signal(signal_data, original_fs, target_fs):
    if original_fs == target_fs:
        return signal_data
    # Use resample_poly with integer factors for good behavior
    orig = int(round(original_fs))
    targ = int(round(target_fs))
    gcd_val = math.gcd(orig, targ)
    up = targ // gcd_val
    down = orig // gcd_val
    if down <= 0:
        return signal_data
    return signal.resample_poly(signal_data, up, down)


def bandpass_filter(data, fs, lowcut=50.0, highcut=300.0, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    if low <= 0 or high >= 1 or low >= high:
        return data

    # FIR bandpass for stability in long streaming contexts
    numtaps = 129  # moderate taps for good transition
    b = signal.firwin(numtaps, [low, high], pass_zero=False)
    return signal.lfilter(b, [1.0], data)


def detect_ctcss(audio, fs, min_ratio=4.0, absolute_threshold=1e-8):
    if len(audio) < 16:
        return None, None

    energies = [(tone, goertzel_power(audio, fs, tone)) for tone in CTCSS_TONES_HZ]
    energies.sort(key=lambda item: item[1], reverse=True)

    best_tone, best_power = energies[0]
    second_power = energies[1][1]

    if best_power < absolute_threshold:
        return None, None

    if second_power == 0 or (best_power / (second_power + 1e-12)) >= min_ratio:
        return best_tone, best_power

    return None, None


def main():
    parser = argparse.ArgumentParser(description='RTL-SDR CTCSS tone detector POC')
    parser.add_argument('--freq', type=float, default=433.0, help='Center frequency in MHz')
    parser.add_argument('--rate', type=float, default=2.4e6, help='RTL-SDR sample rate in Hz')
    parser.add_argument('--gain', default='auto', help='RTL-SDR gain (dB) or auto')
    parser.add_argument('--block', type=int, default=256*1024, help='Samples per read')
    parser.add_argument('--timeout', type=float, default=0.5, help='Seconds to read per iteration')
    parser.add_argument('--audio-rate', type=float, default=4800.0, help='Audio sample rate after demod')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    logging.info('Starting CTCSS detector on %.3f MHz', args.freq)

    sdr = RtlSdr()
    try:
        sdr.sample_rate = args.rate
        sdr.center_freq = args.freq * 1e6
        if args.gain == 'auto':
            sdr.gain = 'auto'
        else:
            sdr.gain = float(args.gain)

        while True:
            try:
                n = int(args.rate * args.timeout)
                n = max(4096, min(n, args.block))
                # Avoid oversized reads with older hardware; smaller blocks are safer.
                n = min(n, 32768)

                iq_samples = sdr.read_samples(n)

                audio_base = fm_demodulate(iq_samples, args.rate)

                audio_resampled = resample_signal(audio_base, args.rate, args.audio_rate)
                audio_filtered = bandpass_filter(audio_resampled, args.audio_rate, lowcut=60.0, highcut=290.0)

                tone, power = detect_ctcss(audio_filtered, args.audio_rate, min_ratio=5.0, absolute_threshold=1e-8)

                if tone is not None:
                    logging.info('Detected CTCSS %.1f Hz (power %.2e)', tone, power)
                else:
                    logging.info('CTCSS not found')

            except KeyboardInterrupt:
                logging.info('User interrupt, exiting')
                break
            except Exception as e:
                logging.error('Error: %s', e)
                time.sleep(0.2)
    finally:
        try:
            sdr.close()
        except Exception:
            pass

if __name__ == '__main__':
    main()
