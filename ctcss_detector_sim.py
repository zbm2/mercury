#!/usr/bin/env python3
"""RTL-SDR CTCSS detection POC - Simulation Mode

Simulates FM-demodulated audio with synthetic CTCSS tones.
Tests detection algorithm without hardware.
"""

import argparse
import logging
import math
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


def generate_ctcss_tone(frequency, duration, sample_rate, amplitude=0.1):
    """Generate synthetic CTCSS tone."""
    t = np.arange(int(sample_rate * duration)) / sample_rate
    tone = amplitude * np.sin(2.0 * np.pi * frequency * t)
    return tone


def generate_noise(duration, sample_rate, snr_db=20.0):
    """Generate white noise."""
    noise = np.random.normal(0, 1, int(sample_rate * duration))
    # Scale noise by SNR
    signal_power = 0.1 ** 2
    noise_power = 10 ** (-snr_db / 10.0) * signal_power
    noise_scale = np.sqrt(noise_power)
    return noise * noise_scale


def simulate_fm_with_ctcss(tone_freq, duration=1.0, sample_rate=4800.0, snr_db=20.0):
    """
    Simulate FM-demodulated audio with CTCSS tone + noise.
    Returns: audio samples as if they came from FM demodulation.
    """
    # Generate CTCSS tone
    tone = generate_ctcss_tone(tone_freq, duration, sample_rate, amplitude=0.05)
    # Add noise
    noise = generate_noise(duration, sample_rate, snr_db)
    audio = tone + noise
    return audio


def main():
    parser = argparse.ArgumentParser(description='RTL-SDR CTCSS detector - Simulation Mode')
    parser.add_argument('--tone', type=float, default=88.5, help='CTCSS tone frequency (Hz)')
    parser.add_argument('--duration', type=float, default=1.0, help='Simulation duration (seconds)')
    parser.add_argument('--audio-rate', type=float, default=4800.0, help='Audio sample rate (Hz)')
    parser.add_argument('--snr', type=float, default=20.0, help='Signal-to-noise ratio (dB)')
    parser.add_argument('--snr-sweep', action='store_true', help='Sweep SNR from 30 to 5 dB')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(message)s')

    if args.snr_sweep:
        logging.info('CTCSS Detection - SNR Sweep Test')
        logging.info('=' * 60)
        for snr in np.arange(30, 4, -2):
            audio = simulate_fm_with_ctcss(args.tone, args.duration, args.audio_rate, snr)
            audio_filtered = bandpass_filter(audio, args.audio_rate, lowcut=60.0, highcut=290.0)
            detected_tone, power = detect_ctcss(audio_filtered, args.audio_rate, min_ratio=5.0, absolute_threshold=1e-8)
            
            status = f"✓ Detected {detected_tone:.1f} Hz" if detected_tone else "✗ No detection"
            logging.info(f"SNR {snr:5.1f} dB: {status} (power: {power:.2e})")
    else:
        logging.info('CTCSS Detection - Single Tone Test')
        logging.info(f'Injected tone: {args.tone:.1f} Hz')
        logging.info(f'SNR: {args.snr:.1f} dB')
        logging.info('=' * 60)

        audio = simulate_fm_with_ctcss(args.tone, args.duration, args.audio_rate, args.snr)
        audio_filtered = bandpass_filter(audio, args.audio_rate, lowcut=60.0, highcut=290.0)

        detected_tone, power = detect_ctcss(audio_filtered, args.audio_rate, min_ratio=5.0, absolute_threshold=1e-8)

        if detected_tone:
            logging.info(f'✓ CTCSS detected: {detected_tone:.1f} Hz (power: {power:.2e})')
            if abs(detected_tone - args.tone) < 1.0:
                logging.info('✓ Correct tone detected!')
            else:
                logging.info(f'⚠ WARNING: Expected {args.tone:.1f} Hz, got {detected_tone:.1f} Hz')
        else:
            logging.info('✗ No CTCSS tone detected above threshold')


if __name__ == '__main__':
    main()
