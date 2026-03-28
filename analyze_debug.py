#!/usr/bin/env python3
"""Analyze debug data from CTCSS detector"""

import numpy as np
from scipy import signal
import math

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

def analyze_debug_data():
    print("Analyzing debug data from CTCSS detector...")

    for chunk_num in [1, 2, 3]:
        print(f"\n=== Chunk {chunk_num} ===")

        # Load data
        iq_data = np.load(f'debug_iq_chunk_{chunk_num}.npy')
        fm_data = np.load(f'debug_fm_chunk_{chunk_num}.npy')
        filtered_data = np.load(f'debug_filtered_chunk_{chunk_num}.npy')

        print(f"IQ samples: {len(iq_data)} (complex)")
        print(f"FM samples: {len(fm_data)} (float)")
        print(f"Filtered samples: {len(filtered_data)} (float)")

        # Analyze IQ data
        iq_magnitude = np.abs(iq_data)
        iq_power = np.mean(iq_magnitude ** 2)
        print(".2e")

        # Analyze FM data
        fm_power = np.mean(fm_data ** 2)
        fm_rms = np.sqrt(fm_power)
        print(".2e")
        print(".2e")

        # Analyze filtered data
        filtered_power = np.mean(filtered_data ** 2)
        filtered_rms = np.sqrt(filtered_power)
        print(".2e")
        print(".2e")

        # Check for CTCSS tones in filtered data
        fs_filtered = 48000.0  # Assuming 48kHz after resampling
        print(f"\nCTCSS tone analysis (fs={fs_filtered}Hz):")

        energies = []
        for tone in CTCSS_TONES_HZ:
            power = goertzel_power(filtered_data, fs_filtered, tone)
            energies.append((tone, power))

        energies.sort(key=lambda x: x[1], reverse=True)

        print("Top 5 detected tones:")
        for i, (tone, power) in enumerate(energies[:5]):
            print(".1f")

        # Check if any tone meets detection criteria
        if len(energies) >= 2:
            best_tone, best_power = energies[0]
            second_power = energies[1][1]

            threshold = 1e-10
            ratio = 3.0

            if best_power > threshold:
                if second_power == 0 or (best_power / (second_power + 1e-12)) >= ratio:
                    print(f"✅ DETECTED: {best_tone:.1f} Hz (power {best_power:.2e})")
                else:
                    print(f"❌ Ratio too low: {best_tone:.1f} Hz (ratio {best_power/second_power:.1f})")
            else:
                print(f"❌ Below threshold: {best_power:.2e} < {threshold:.2e}")
if __name__ == '__main__':
    analyze_debug_data()