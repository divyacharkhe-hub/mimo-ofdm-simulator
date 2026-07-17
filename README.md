# 5G NR-style MIMO-OFDM Physical Layer Simulator

An end-to-end simulation of a 2x2 MIMO-OFDM wireless communication link, built in Python from first principles — covering digital modulation, OFDM waveform generation, MIMO spatial multiplexing, channel estimation, and BER performance analysis. Models the core physical-layer building blocks used in 4G LTE and 5G NR.

## Overview

This project extends a baseline single-antenna (SISO) OFDM simulator into a full 2x2 MIMO-OFDM system, then evaluates it under increasingly realistic conditions — from perfect channel knowledge down to real pilot-based channel estimation.

**Pipeline:** `Bits → QAM Modulation → IFFT (OFDM) → Cyclic Prefix → MIMO Channel → Zero-Forcing Detection → FFT → Demodulation → BER`

## Features

| Phase | What it does |
|---|---|
| **Baseline** | SISO-OFDM over AWGN and Rayleigh fading channels (16-QAM) |
| **Phase 1** | 2x2 MIMO spatial multiplexing with Zero-Forcing (ZF) detection |
| **Phase 2** | Full MIMO-OFDM: IFFT/cyclic-prefix integrated with per-symbol block-fading MIMO channel and per-subcarrier ZF detection |
| **Phase 3** | Realistic channel estimation — orthogonal pilot-based **LS** and **MMSE** estimators, benchmarked against perfect CSI |
| **Phase 4** | Modulation comparison — QPSK vs 16-QAM vs 64-QAM under MMSE-estimated channel |
| **Phase 5** | MIMO constellation diagrams (detected symbols vs ideal constellation) |

## Key Results

### MIMO-OFDM vs SISO-OFDM, and Channel Estimation Impact
![MIMO Results](mimo_ofdm_results.png)

- MIMO spatial multiplexing operates at a higher BER than SISO at the same SNR — this is the expected **rate-reliability trade-off**: two independent data streams share the same time-frequency resource, so per-stream energy and post-detection SNR are lower, but net data rate doubles.
- MMSE channel estimation consistently outperforms LS at low-to-mid SNR, since it uses knowledge of the noise level to shrink noisy estimates toward the known channel statistics. At high SNR, LS and MMSE converge, matching theory (the MMSE shrinkage factor → 1 as noise → 0).

### Modulation Comparison
![Modulation Comparison](modulation_comparison.png)

QPSK is the most robust (widely spaced constellation points), 64-QAM is the most fragile but carries 3x the data rate per symbol — the same trade-off exploited by adaptive modulation and coding (AMC) in real 4G/5G systems.

### MIMO Constellation Diagram
![MIMO Constellation](mimo_constellation.png)

Detected symbols (blue) scattered around the ideal constellation points (red) at SNR = 20 dB with MMSE channel estimation, for both spatial streams independently.

## How MIMO Channel Estimation Works

Two orthogonal pilot subcarriers are reserved in every OFDM symbol:
- Subcarrier 0: both Tx antennas send `+p`
- Subcarrier 1: Tx1 sends `+p`, Tx2 sends `-p`

This orthogonal design gives a clean closed-form Least-Squares estimate:
```
H[:,0] = (Y0 + Y1) / 2p      (Tx1's channel column)
H[:,1] = (Y0 - Y1) / 2p      (Tx2's channel column)
```

MMSE then applies a scalar Wiener shrinkage factor using the known noise power:
```
alpha = sigma_h^2 / (sigma_h^2 + sigma_error^2)
H_mmse = alpha * H_ls
```

## Tech Stack
- Python 3
- NumPy (FFT/IFFT, linear algebra for MIMO detection)
- Matplotlib (BER curves, constellation plots)

## Running the Simulation

```bash
pip install -r requirements.txt
python main_mimo.py
```

This runs the full pipeline (baseline SISO-OFDM + all 5 MIMO phases) and saves all plots as PNG files in the working directory.

## System Parameters
- Subcarriers: 64 (FFT size)
- Cyclic Prefix length: 16
- Antenna configuration: 2x2 (spatial multiplexing)
- Detection: Zero-Forcing (ZF)
- Channel model: block Rayleigh fading (new 2x2 channel realization per OFDM symbol)

## Background

This project builds on an earlier single-antenna OFDM simulation covering 4G/5G physical-layer concepts (digital modulation, wireless channel modeling, BER analysis), extending it into the MIMO domain with realistic channel estimation — concepts directly relevant to telecom, wireless communication, and network engineering roles.

## Author
Divya Charkhe — Electrical Engineering Graduate | Telecom & Wireless Communication
