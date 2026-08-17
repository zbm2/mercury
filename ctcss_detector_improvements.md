# CTCSS Detector Improvements & Suggestions

RtlSdr with latest functions
https://github.com/pinkavaj/rtl-sdr/tree/fix_r820t_02


## Overview
RTL-SDR CTCSS detector POC is working correctly. These are suggested improvements for robustness, configurability, and performance.

## 1. Configurable Constants via Command Line Args
Currently hardcoded values should be configurable:
- `--ctcss-min` / `--ctcss-max` (default 60.0 / 290.0)
- `--threshold` (default 1e-8)
- `--ratio` (default 5.0)
- `--chunk-duration` (default 0.5)

## 2. Optimize Buffer Management
Current `np.concatenate` in audio processing loop is O(n²) over time.
- Use `collections.deque` with max length
- Or pre-allocated numpy ring buffer
- Or accumulate chunks in list, concatenate once per processing cycle

## 3. Improve CTCSS Detection Resilience
- Add minimum power floor relative to signal RMS: `abs_thresh * np.mean(np.abs(audio))`
- Prevent false detection from noise spikes
- Consider dynamic threshold based on background noise level

## 4. Log Level Control
- Add `--verbose` flag to toggle DEBUG logging
- Keep normal operation at INFO level
- Separate debug output from production output

## 5. Add Liveness Indicators
- Print "no signal" when filtered audio RMS is below threshold
- Distinguish between "no audio" vs "audio present but no CTCSS"
- Show signal strength metrics periodically

## 6. Frequency Drift Compensation
- Expose PPM correction: `--ppm` (default 0)
- Log actual tuned frequency from rtl_fm
- Consider automatic frequency correction based on detected carrier

## 7. Optional Features
- `--audio-output FILE` : Save filtered audio for analysis
- `--plot` : Generate spectrum plots (requires matplotlib)
- `--dump-energies` : Save tone energies to CSV for analysis

## 8. Goertzel Algorithm Improvements
Current implementation uses integer bin approximation. For better accuracy:
- Use exact frequency calculation: `omega = 2*np.pi*f_target/fs`
- Implement with complex exponential for precise binning
- Consider checking adjacent bins for peak detection

## Code Example: Improved Goertzel
```python
def goertzel_power_exact(data, fs, f_target):
    n = len(data)
    omega = 2 * np.pi * f_target / fs
    cos_ = np.cos(omega)
    sin_ = np.sin(omega)
    coeff = 2 * cos_

    q0 = q1 = q2 = 0.0
    for x in data:
        q0 = coeff * q1 - q2 + x
        q2 = q1
        q1 = q0

    # Real and imaginary parts
    real = q1 - q2 * cos_
    imag = q2 * sin_
    power = real*real + imag*imag
    return max(0, power)
```

## Testing Recommendations
- Test with various CTCSS tones (67.0, 88.5, 131.8 Hz)
- Verify no false positives on adjacent frequencies
- Test with different signal strengths
- Validate performance with 0.5s vs 1.0s chunk durations

## Performance Considerations
- Current implementation processes ~48k samples/second
- FIR filter uses 101 taps - could be optimized for speed
- Goertzel per tone is efficient but scales with number of tones (39)

## Future Enhancements
- Real-time spectrum display
- Multiple frequency monitoring
- CTCSS tone learning/training mode
- Integration with SDR# or other SDR software