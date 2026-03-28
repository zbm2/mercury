#!/usr/bin/env python3
"""RTL-SDR CTCSS detection POC - rtl_sdr version

Uses rtl_sdr for IQ sampling, Python for FM demodulation and CTCSS detection.
"""

import argparse
import logging
import math
import subprocess
import sys
import threading
import time

import numpy as np
from scipy import signal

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


def fm_demodulate(iq_data, sample_rate):
    """FM demodulate complex IQ samples."""
    # Convert to magnitude/phase
    phase = np.angle(iq_data)
    # Unwrap phase
    unwrapped = np.unwrap(phase)
    # Differentiate to get frequency deviation
    d_phase = np.diff(unwrapped)
    d_phase = np.concatenate(([d_phase[0]], d_phase))
    # Scale by sample rate to get frequency deviation in Hz
    fm_audio = d_phase * (sample_rate / (2 * np.pi))
    return fm_audio


def bandpass_filter(data, fs, lowcut=50.0, highcut=300.0, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    if low <= 0 or high >= 1 or low >= high:
        return data
    b, a = signal.butter(order, [low, high], btype='band')
    return signal.filtfilt(b, a, data)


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


def process_iq_stream(sample_rate=2400000, audio_rate=48000, block_size=4096, debug_save=False):
    """Process IQ stream from rtl_sdr, demodulate FM, detect CTCSS."""
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')

    buffer = np.array([], dtype=np.complex64)
    target_fs = float(audio_rate)

    try:
        chunk_count = 0
        while True:
            # Read IQ data from stdin (from rtl_sdr)
            # rtl_sdr outputs 8-bit unsigned IQ pairs
            raw_bytes = sys.stdin.buffer.read(block_size * 2)  # 2 bytes per IQ sample
            if not raw_bytes:
                break

            # Convert to complex IQ samples
            iq_data = np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32)
            iq_data = (iq_data - 127.5) / 127.5  # Normalize to -1.0 to 1.0
            iq_data = iq_data[0::2] + 1j * iq_data[1::2]  # I + j*Q

            # Debug: Save first chunk of raw IQ data
            if chunk_count == 0 and len(iq_data) > 1000:
                np.save('debug_iq_raw.npy', iq_data[:1000])

            # Accumulate buffer
            buffer = np.concatenate((buffer, iq_data))

            # Process in chunks
            chunk_samples = int(sample_rate * 0.5)  # 0.5 second chunks
            if len(buffer) >= chunk_samples:
                chunk_count += 1
                # Take chunk and FM demodulate
                chunk = buffer[:chunk_samples]
                buffer = buffer[chunk_samples:]

                # FM demodulation
                fm_audio = fm_demodulate(chunk, sample_rate)

                # Debug: Check signal levels
                iq_power = np.mean(np.abs(chunk) ** 2)
                iq_dc = np.mean(chunk)
                logging.info('Chunk %d: IQ samples=%d, IQ power=%.2e, IQ DC=%.2e%+.2ej', 
                           chunk_count, len(chunk), iq_power, iq_dc.real, iq_dc.imag)

                # Check FM deviation
                fm_std = np.std(fm_audio)
                fm_mean = np.mean(fm_audio)
                logging.info('FM demod: std=%.2e, mean=%.2e', fm_std, fm_mean)

                # Resample to audio rate (more carefully)
                if sample_rate != target_fs:
                    # Use decimation for large ratios
                    gcd_val = math.gcd(int(sample_rate), int(target_fs))
                    up = int(target_fs) // gcd_val
                    down = int(sample_rate) // gcd_val
                    if down > 1:
                        fm_audio = signal.decimate(fm_audio, down, ftype='iir', zero_phase=True)
                    if up > 1:
                        fm_audio = signal.resample_poly(fm_audio, up, 1)

                # Bandpass filter for CTCSS range
                filtered = bandpass_filter(fm_audio, target_fs, lowcut=60.0, highcut=290.0)

                # Debug: Check filtered signal
                filtered_power = np.mean(filtered ** 2)
                logging.info('Filtered power=%.2e, RMS=%.2e', filtered_power, np.sqrt(filtered_power))
                # Check for any audio signal (broadband)
                if len(filtered) > 1000:
                    # Compute FFT to check for signal content
                    fft = np.fft.rfft(filtered[:4096])
                    freqs = np.fft.rfftfreq(len(filtered[:4096]), 1.0/target_fs)
                    power_spectrum = np.abs(fft) ** 2
                    total_power = np.sum(power_spectrum)
                    peak_power = np.max(power_spectrum)
                    peak_freq = freqs[np.argmax(power_spectrum)]
                    logging.info('Audio spectrum: total power=%.2e, peak=%.2e at %.1f Hz', 
                               total_power, peak_power, peak_freq)
                # Save debug data if requested
                if debug_save and chunk_count <= 3:
                    np.save(f'debug_iq_chunk_{chunk_count}.npy', chunk)
                    np.save(f'debug_fm_chunk_{chunk_count}.npy', fm_audio)
                    np.save(f'debug_filtered_chunk_{chunk_count}.npy', filtered)
                    logging.info('Saved debug data for chunk %d', chunk_count)

                # Detect CTCSS
                tone, power = detect_ctcss(filtered, target_fs, min_ratio=3.0, absolute_threshold=1e-10)

                if tone is not None:
                    logging.info('✅ CTCSS detected: %.1f Hz (power %.2e)', tone, power)
                else:
                    logging.info('❌ No CTCSS tone detected')

    except KeyboardInterrupt:
        logging.info('Processing interrupted')
    except Exception as e:
        logging.error('Error in IQ processing: %s', e)


def main():
    parser = argparse.ArgumentParser(description='RTL-SDR CTCSS detector - rtl_sdr version')
    parser.add_argument('--freq', type=float, default=433.0, help='Center frequency in MHz')
    parser.add_argument('--rate', type=int, default=2400000, help='RTL-SDR sample rate in Hz')
    parser.add_argument('--gain', type=int, default=40, help='RTL-SDR gain in dB')
    parser.add_argument('--audio-rate', type=int, default=48000, help='Audio sample rate after FM demod')
    parser.add_argument('--ppm', type=int, default=0, help='Frequency correction in PPM')
    parser.add_argument('--debug-save', action='store_true', help='Save debug data to files')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    logging.info('Starting CTCSS detector on %.3f MHz using rtl_sdr', args.freq)

    # Build rtl_sdr command
    rtl_sdr_cmd = [
        'rtl_sdr',
        '-f', str(int(args.freq * 1e6)),  # frequency in Hz
        '-s', str(args.rate),             # sample rate
        '-g', str(args.gain),            # gain
        '-p', str(args.ppm),             # ppm correction
        '-'                              # output to stdout
    ]

    logging.info('rtl_sdr command: %s', ' '.join(rtl_sdr_cmd))

    try:
        # Start rtl_sdr process
        rtl_sdr_proc = subprocess.Popen(
            rtl_sdr_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0
        )

        # Start IQ processing thread
        def process_thread():
            # Redirect stdout to stdin for processing
            import os
            os.dup2(rtl_sdr_proc.stdout.fileno(), 0)
            process_iq_stream(args.rate, args.audio_rate, debug_save=args.debug_save)

        proc_thread = threading.Thread(target=process_thread, daemon=True)
        proc_thread.start()

        # Monitor rtl_sdr stderr for errors
        while True:
            line = rtl_sdr_proc.stderr.readline()
            if not line:
                break
            logging.warning('rtl_sdr: %s', line.decode().strip())

        # Wait for processing to finish
        proc_thread.join()

    except KeyboardInterrupt:
        logging.info('Interrupted by user')
    except Exception as e:
        logging.error('Error: %s', e)
    finally:
        if 'rtl_sdr_proc' in locals():
            rtl_sdr_proc.terminate()
            rtl_sdr_proc.wait()


if __name__ == '__main__':
    main()
