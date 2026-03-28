#!/usr/bin/env python3
"""RTL-SDR CTCSS detection POC - Command Line Version

Uses rtl_fm for FM demodulation, pipes audio to Python for CTCSS detection.
Bypasses pyrtlsdr compatibility issues.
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


def bandpass_filter(data, fs, lowcut=50.0, highcut=300.0, order=5):
    """Simple bandpass filter using FIR design."""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    
    # Use a simple FIR filter instead of IIR
    from scipy.signal import firwin, lfilter
    numtaps = 101  # Filter length
    b = firwin(numtaps, [low, high], pass_zero=False)
    return lfilter(b, 1.0, data)


def detect_ctcss(audio, fs, min_ratio=4.0, absolute_threshold=1e-8):
    if len(audio) < 16:
        return None, None, []

    energies = [(tone, goertzel_power(audio, fs, tone)) for tone in CTCSS_TONES_HZ]
    energies.sort(key=lambda item: item[1], reverse=True)

    best_tone, best_power = energies[0]
    second_power = energies[1][1] if len(energies) > 1 else 0
    third_power = energies[2][1] if len(energies) > 2 else 0

    if best_power < absolute_threshold:
        return None, None, energies[:3]

    if second_power == 0 or (best_power / (second_power + 1e-12)) >= min_ratio:
        return best_tone, best_power, energies[:3]

    return None, None, energies[:3]


def process_audio_stream(audio_rate=48000, block_size=4096):
    """Process audio stream from rtl_fm, detect CTCSS tones."""

    buffer = np.array([], dtype=np.float32)
    sample_rate = float(audio_rate)

    try:
        while True:
            # Read raw audio data from stdin (from rtl_fm)
            # rtl_fm outputs 16-bit signed integers
            raw_data = sys.stdin.buffer.read(block_size * 2)  # 16-bit int = 2 bytes
            if not raw_data:
                break

            # Convert 16-bit signed ints to float32 (-1.0 to 1.0)
            audio_chunk = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32)
            audio_chunk /= 32768.0  # Normalize to -1.0 to 1.0

            # Accumulate buffer
            buffer = np.concatenate((buffer, audio_chunk))

            # Process in chunks
            chunk_samples = int(sample_rate * 0.5)  # 0.5 second chunks
            if len(buffer) >= chunk_samples:
                # Take chunk and filter
                chunk = buffer[:chunk_samples]
                buffer = buffer[chunk_samples:]

                # Bandpass filter for CTCSS range
                filtered = bandpass_filter(chunk, sample_rate, lowcut=60.0, highcut=290.0)

                # Detect CTCSS
                tone, power, top_energies = detect_ctcss(filtered, sample_rate, min_ratio=5.0, absolute_threshold=1e-8)

                if tone is not None:
                    logging.info('CTCSS detected: %.1f Hz (power %.2e)', tone, power)
                else:
                    # Log top 3 energies for debugging
                    energy_str = ', '.join(f'{t:.1f}Hz:{p:.2e}' for t, p in top_energies)
                    logging.info('No CTCSS detected | Top energies: %s', energy_str)

    except KeyboardInterrupt:
        logging.info('Processing interrupted')
    except Exception as e:
        logging.error('Error in audio processing: %s', e)


def main():
    parser = argparse.ArgumentParser(description='RTL-SDR CTCSS detector - Command Line Version')
    parser.add_argument('--freq', type=float, default=433.0, help='Center frequency in MHz')
    parser.add_argument('--gain', type=int, default=50, help='RTL-SDR gain in dB')
    parser.add_argument('--audio-rate', type=int, default=48000, help='Audio sample rate from rtl_fm')
    parser.add_argument('--ppm', type=int, default=0, help='Frequency correction in PPM')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    logging.info('Starting CTCSS detector on %.3f MHz using rtl_fm', args.freq)

    # Build rtl_fm command for narrowband FM
    rtl_fm_cmd = [
        'rtl_fm',
        '-f', str(int(args.freq * 1e6)),  # frequency in Hz
        '-s', str(args.audio_rate),       # demodulation sample rate
        '-g', str(args.gain),            # gain
        '-p', str(args.ppm),             # ppm correction
        '-'                              # output to stdout
    ]

    logging.info('rtl_fm command: %s', ' '.join(rtl_fm_cmd))

    try:
        # Start rtl_fm process
        rtl_fm_proc = subprocess.Popen(
            rtl_fm_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0
        )

        # Start audio processing thread
        def process_thread():
            # Redirect stdout to stdin for processing
            import os
            os.dup2(rtl_fm_proc.stdout.fileno(), 0)
            process_audio_stream(args.audio_rate)

        proc_thread = threading.Thread(target=process_thread, daemon=True)
        proc_thread.start()

        # Monitor rtl_fm stderr for errors
        while True:
            line = rtl_fm_proc.stderr.readline()
            if not line:
                break
            logging.warning('rtl_fm: %s', line.decode().strip())

        # Wait for processing to finish
        proc_thread.join()

    except KeyboardInterrupt:
        logging.info('Interrupted by user')
    except Exception as e:
        logging.error('Error: %s', e)
    finally:
        if 'rtl_fm_proc' in locals():
            rtl_fm_proc.terminate()
            rtl_fm_proc.wait()


if __name__ == '__main__':
    main()
