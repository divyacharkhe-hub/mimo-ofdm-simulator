"""
OFDM Communication System Simulation
--------------------------------------
Simulates an end-to-end OFDM transceiver:
Bits -> QAM Modulation -> IFFT (OFDM) -> Cyclic Prefix -> Channel (AWGN/Rayleigh)
-> Remove CP -> FFT -> QAM Demodulation -> BER Calculation

Author: (your name here)
"""

import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# System Parameters
# ----------------------------
NUM_SUBCARRIERS = 64        # Total subcarriers (FFT size)
CP_LENGTH = 16               # Cyclic prefix length
QAM_ORDER = 16                # 16-QAM (4 bits per symbol)
NUM_OFDM_SYMBOLS = 500        # Number of OFDM symbols to simulate
SNR_DB_RANGE = np.arange(0, 26, 2)   # SNR range for BER curve


# ----------------------------
# QAM Modulation / Demodulation
# ----------------------------
def qam_constellation(order):
    """Generate a normalized square QAM constellation."""
    m = int(np.sqrt(order))
    re = np.arange(-(m - 1), m, 2)
    im = np.arange(-(m - 1), m, 2)
    constellation = np.array([complex(r, i) for i in im for r in re])
    constellation /= np.sqrt((np.abs(constellation) ** 2).mean())  # normalize energy
    return constellation


def bits_to_symbols(bits, constellation, bits_per_symbol):
    """Map bit groups to QAM symbols using simple binary indexing (not Gray-coded)."""
    bits = bits.reshape(-1, bits_per_symbol)
    indices = bits.dot(1 << np.arange(bits_per_symbol - 1, -1, -1))
    return constellation[indices]


def symbols_to_bits(symbols, constellation, bits_per_symbol):
    """Demodulate by nearest-neighbor detection against the constellation."""
    distances = np.abs(symbols[:, None] - constellation[None, :])
    indices = np.argmin(distances, axis=1)
    bits = ((indices[:, None] & (1 << np.arange(bits_per_symbol - 1, -1, -1))) > 0).astype(int)
    return bits.flatten()


# ----------------------------
# OFDM Transmitter
# ----------------------------
def ofdm_modulate(symbols, num_subcarriers, cp_length):
    """Convert frequency-domain QAM symbols into a time-domain OFDM signal with CP."""
    symbols = symbols.reshape(-1, num_subcarriers)
    time_domain = np.fft.ifft(symbols, axis=1) * np.sqrt(num_subcarriers)
    cp = time_domain[:, -cp_length:]
    with_cp = np.hstack([cp, time_domain])
    return with_cp.flatten()


def ofdm_demodulate(signal, num_subcarriers, cp_length):
    """Remove CP and convert time-domain OFDM signal back to frequency domain."""
    symbol_len = num_subcarriers + cp_length
    signal = signal.reshape(-1, symbol_len)
    no_cp = signal[:, cp_length:]
    freq_domain = np.fft.fft(no_cp, axis=1) / np.sqrt(num_subcarriers)
    return freq_domain.flatten()


# ----------------------------
# Channel Models
# ----------------------------
def awgn_channel(signal, snr_db):
    """Add complex AWGN noise for a target SNR (dB)."""
    signal_power = np.mean(np.abs(signal) ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise = np.sqrt(noise_power / 2) * (np.random.randn(*signal.shape) + 1j * np.random.randn(*signal.shape))
    return signal + noise


def rayleigh_fading_channel(signal, snr_db):
    """Apply flat Rayleigh fading followed by AWGN, with simple equalization."""
    h = (np.random.randn() + 1j * np.random.randn()) / np.sqrt(2)
    faded = signal * h
    noisy = awgn_channel(faded, snr_db)
    equalized = noisy / h  # ideal channel equalization (perfect CSI)
    return equalized


# ----------------------------
# MIMO Channel + Zero-Forcing Detector (Phase 1)
# ----------------------------
def generate_mimo_channel(num_rx=2, num_tx=2):
    """Generate a random flat-fading MIMO channel matrix H (num_rx x num_tx).
    Each entry is i.i.d. complex Gaussian (Rayleigh-distributed magnitude)."""
    H = (np.random.randn(num_rx, num_tx) + 1j * np.random.randn(num_rx, num_tx)) / np.sqrt(2)
    return H


def mimo_transmit_receive(tx_symbols_stream1, tx_symbols_stream2, snr_db):
    """
    Simple 2x2 spatial multiplexing MIMO transmission for ONE symbol at a time.
    tx_symbols_stream1, tx_symbols_stream2: equal-length arrays of QAM symbols
    (one independent stream per Tx antenna).
    Returns: detected symbols for stream1 and stream2 after ZF equalization.
    """
    n_symbols = len(tx_symbols_stream1)
    detected1 = np.zeros(n_symbols, dtype=complex)
    detected2 = np.zeros(n_symbols, dtype=complex)

    # signal power for noise scaling (assume unit average symbol energy)
    signal_power = 1.0
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear

    for i in range(n_symbols):
        x = np.array([tx_symbols_stream1[i], tx_symbols_stream2[i]])  # 2x1 tx vector
        H = generate_mimo_channel(num_rx=2, num_tx=2)                 # new channel realization per symbol

        noise = np.sqrt(noise_power / 2) * (np.random.randn(2) + 1j * np.random.randn(2))
        y = H @ x + noise  # 2x1 received vector

        # Zero-Forcing detection: x_hat = H^-1 * y
        H_inv = np.linalg.inv(H)
        x_hat = H_inv @ y

        detected1[i] = x_hat[0]
        detected2[i] = x_hat[1]

    return detected1, detected2


# ----------------------------
# Simulation: BER vs SNR
# ----------------------------
def run_ber_simulation(channel_type="awgn"):
    constellation = qam_constellation(QAM_ORDER)
    bits_per_symbol = int(np.log2(QAM_ORDER))
    total_bits = NUM_SUBCARRIERS * NUM_OFDM_SYMBOLS * bits_per_symbol

    ber_results = []

    for snr_db in SNR_DB_RANGE:
        tx_bits = np.random.randint(0, 2, total_bits)
        tx_symbols = bits_to_symbols(tx_bits, constellation, bits_per_symbol)
        tx_signal = ofdm_modulate(tx_symbols, NUM_SUBCARRIERS, CP_LENGTH)

        if channel_type == "awgn":
            rx_signal = awgn_channel(tx_signal, snr_db)
        else:
            rx_signal = rayleigh_fading_channel(tx_signal, snr_db)

        rx_symbols = ofdm_demodulate(rx_signal, NUM_SUBCARRIERS, CP_LENGTH)
        rx_bits = symbols_to_bits(rx_symbols, constellation, bits_per_symbol)

        bit_errors = np.sum(tx_bits != rx_bits)
        ber = bit_errors / total_bits
        ber_results.append(max(ber, 1e-6))  # avoid log(0) on plot

        print(f"[{channel_type.upper()}] SNR = {snr_db:2d} dB  ->  BER = {ber:.6f}")

    return np.array(ber_results)


# ----------------------------
# Plotting
# ----------------------------
def plot_results(ber_awgn, ber_rayleigh):
    plt.figure(figsize=(8, 6))
    plt.semilogy(SNR_DB_RANGE, ber_awgn, 'o-', label='AWGN Channel', linewidth=2)
    plt.semilogy(SNR_DB_RANGE, ber_rayleigh, 's-', label='Rayleigh Fading Channel', linewidth=2)
    plt.xlabel('SNR (dB)')
    plt.ylabel('Bit Error Rate (BER)')
    plt.title(f'{QAM_ORDER}-QAM OFDM System: BER vs SNR ({NUM_SUBCARRIERS} subcarriers)')
    plt.grid(True, which='both', linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig('ber_vs_snr.png', dpi=150)
    print("\nSaved plot as 'ber_vs_snr.png'")


def plot_constellation():
    """Show a received constellation at moderate SNR for visual sanity check."""
    constellation = qam_constellation(QAM_ORDER)
    bits_per_symbol = int(np.log2(QAM_ORDER))
    total_bits = NUM_SUBCARRIERS * 20 * bits_per_symbol

    tx_bits = np.random.randint(0, 2, total_bits)
    tx_symbols = bits_to_symbols(tx_bits, constellation, bits_per_symbol)
    tx_signal = ofdm_modulate(tx_symbols, NUM_SUBCARRIERS, CP_LENGTH)
    rx_signal = awgn_channel(tx_signal, snr_db=15)
    rx_symbols = ofdm_demodulate(rx_signal, NUM_SUBCARRIERS, CP_LENGTH)

    plt.figure(figsize=(6, 6))
    plt.scatter(rx_symbols.real, rx_symbols.imag, alpha=0.4, s=10, label='Received')
    plt.scatter(constellation.real, constellation.imag, color='red', marker='x', s=100, label='Ideal')
    plt.xlabel('In-Phase')
    plt.ylabel('Quadrature')
    plt.title(f'{QAM_ORDER}-QAM Constellation at 15 dB SNR')
    plt.grid(True, alpha=0.4)
    plt.legend()
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig('constellation.png', dpi=150)
    print("Saved plot as 'constellation.png'")


# ----------------------------
# Main
# ----------------------------
# ----------------------------
# Phase 2: Full MIMO-OFDM (IFFT/CP + per-subcarrier ZF)
# ----------------------------
def mimo_ofdm_transmit_receive(symbols_stream1, symbols_stream2, num_subcarriers, cp_length, snr_db):
    """
    Full 2x2 spatial-multiplexing MIMO-OFDM link:
    - Each Tx antenna independently OFDM-modulates its own symbol stream (IFFT + CP)
    - A new random 2x2 channel H is drawn per OFDM symbol (block flat-fading, same
      style as rayleigh_fading_channel in the SISO code)
    - Receiver removes CP + FFTs each Rx antenna, then does per-subcarrier
      Zero-Forcing detection: X_hat[k] = H_inv @ Y[k]
    Returns detected frequency-domain symbols for stream1 and stream2.
    """
    tx_time1 = ofdm_modulate(symbols_stream1, num_subcarriers, cp_length)
    tx_time2 = ofdm_modulate(symbols_stream2, num_subcarriers, cp_length)

    symbol_len = num_subcarriers + cp_length
    n_ofdm_symbols = len(tx_time1) // symbol_len

    rx_time1 = np.zeros_like(tx_time1)
    rx_time2 = np.zeros_like(tx_time2)

    signal_power = 1.0
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear

    H_per_symbol = []
    for i in range(n_ofdm_symbols):
        s, e = i * symbol_len, (i + 1) * symbol_len
        x1_block, x2_block = tx_time1[s:e], tx_time2[s:e]

        H = generate_mimo_channel(num_rx=2, num_tx=2)
        H_per_symbol.append(H)

        noise1 = np.sqrt(noise_power / 2) * (np.random.randn(symbol_len) + 1j * np.random.randn(symbol_len))
        noise2 = np.sqrt(noise_power / 2) * (np.random.randn(symbol_len) + 1j * np.random.randn(symbol_len))

        rx_time1[s:e] = H[0, 0] * x1_block + H[0, 1] * x2_block + noise1
        rx_time2[s:e] = H[1, 0] * x1_block + H[1, 1] * x2_block + noise2

    rx_freq1 = ofdm_demodulate(rx_time1, num_subcarriers, cp_length).reshape(n_ofdm_symbols, num_subcarriers)
    rx_freq2 = ofdm_demodulate(rx_time2, num_subcarriers, cp_length).reshape(n_ofdm_symbols, num_subcarriers)

    det1 = np.zeros_like(rx_freq1)
    det2 = np.zeros_like(rx_freq2)
    for i in range(n_ofdm_symbols):
        H_inv = np.linalg.inv(H_per_symbol[i])
        Y = np.vstack([rx_freq1[i], rx_freq2[i]])       # shape (2, num_subcarriers)
        X_hat = H_inv @ Y
        det1[i], det2[i] = X_hat[0], X_hat[1]

    return det1.flatten(), det2.flatten()


def test_phase2_mimo_ofdm():
    """Compare full MIMO-OFDM BER against the original SISO Rayleigh-OFDM BER."""
    print("=" * 55)
    print(" PHASE 2 TEST: FULL MIMO-OFDM (IFFT/CP) vs SISO-OFDM")
    print("=" * 55)

    constellation = qam_constellation(QAM_ORDER)
    bits_per_symbol = int(np.log2(QAM_ORDER))
    n_ofdm_symbols = NUM_OFDM_SYMBOLS
    n_bits = n_ofdm_symbols * NUM_SUBCARRIERS * bits_per_symbol

    snr_range = [0, 5, 10, 15, 20, 25]
    ber_mimo_list, ber_siso_list = [], []

    for snr_db in snr_range:
        # --- MIMO-OFDM (2 streams) ---
        bits1 = np.random.randint(0, 2, n_bits)
        bits2 = np.random.randint(0, 2, n_bits)
        sym1 = bits_to_symbols(bits1, constellation, bits_per_symbol)
        sym2 = bits_to_symbols(bits2, constellation, bits_per_symbol)

        det1, det2 = mimo_ofdm_transmit_receive(sym1, sym2, NUM_SUBCARRIERS, CP_LENGTH, snr_db)

        rx_bits1 = symbols_to_bits(det1, constellation, bits_per_symbol)
        rx_bits2 = symbols_to_bits(det2, constellation, bits_per_symbol)
        ber_mimo = (np.sum(bits1 != rx_bits1) + np.sum(bits2 != rx_bits2)) / (2 * n_bits)
        ber_mimo_list.append(ber_mimo)

        # --- SISO-OFDM baseline (your original Rayleigh channel) ---
        bits_s = np.random.randint(0, 2, n_bits)
        sym_s = bits_to_symbols(bits_s, constellation, bits_per_symbol)
        tx_sig = ofdm_modulate(sym_s, NUM_SUBCARRIERS, CP_LENGTH)
        rx_sig = rayleigh_fading_channel(tx_sig, snr_db)
        rx_sym_s = ofdm_demodulate(rx_sig, NUM_SUBCARRIERS, CP_LENGTH)
        rx_bits_s = symbols_to_bits(rx_sym_s, constellation, bits_per_symbol)
        ber_siso = np.sum(bits_s != rx_bits_s) / n_bits
        ber_siso_list.append(ber_siso)

        print(f"SNR = {snr_db:2d} dB  |  MIMO-OFDM BER = {ber_mimo:.6f}  |  SISO-OFDM BER = {ber_siso:.6f}")

    return snr_range, ber_mimo_list, ber_siso_list


# ----------------------------
# Phase 3: Pilot-Based Channel Estimation (LS + MMSE)
# ----------------------------
def estimate_channel_ls(y_pilot0, y_pilot1, pilot_amp=1.0):
    """
    Least-Squares channel estimate from 2 orthogonal pilot subcarriers.
    y_pilot0, y_pilot1: 2-element arrays [rx_antenna1, rx_antenna2] observed
    at pilot subcarrier 0 (both Tx send +p) and subcarrier 1 (Tx2 sends -p).
    Returns estimated 2x2 channel matrix H_hat.
    """
    H_hat = np.zeros((2, 2), dtype=complex)
    H_hat[:, 0] = (y_pilot0 + y_pilot1) / (2 * pilot_amp)   # Tx1 column
    H_hat[:, 1] = (y_pilot0 - y_pilot1) / (2 * pilot_amp)   # Tx2 column
    return H_hat


def estimate_channel_mmse(H_ls, noise_power, pilot_amp=1.0, channel_variance=1.0):
    """
    Scalar MMSE (Wiener) refinement of the LS estimate, assuming i.i.d.
    unit-variance Rayleigh channel taps and known noise power.
    """
    sigma_e2 = noise_power / (2 * pilot_amp ** 2)          # LS estimation error variance
    alpha = channel_variance / (channel_variance + sigma_e2)
    return alpha * H_ls


def mimo_ofdm_transmit_receive_v2(symbols_stream1, symbols_stream2, num_subcarriers, cp_length,
                                   snr_db, channel_knowledge="perfect", pilot_amp=1.0):
    """
    Same as mimo_ofdm_transmit_receive, but reserves subcarriers 0 & 1 of every
    OFDM symbol as orthogonal pilots and detects using one of:
      channel_knowledge = "perfect" | "ls" | "mmse"
    """
    n_data_sub = num_subcarriers - 2
    n_ofdm_symbols = len(symbols_stream1) // n_data_sub

    tx_grid1 = np.zeros((n_ofdm_symbols, num_subcarriers), dtype=complex)
    tx_grid2 = np.zeros((n_ofdm_symbols, num_subcarriers), dtype=complex)
    tx_grid1[:, 0], tx_grid2[:, 0] = pilot_amp, pilot_amp          # pilot subcarrier 0
    tx_grid1[:, 1], tx_grid2[:, 1] = pilot_amp, -pilot_amp         # pilot subcarrier 1
    tx_grid1[:, 2:] = symbols_stream1.reshape(n_ofdm_symbols, n_data_sub)
    tx_grid2[:, 2:] = symbols_stream2.reshape(n_ofdm_symbols, n_data_sub)

    tx_time1 = ofdm_modulate(tx_grid1.flatten(), num_subcarriers, cp_length)
    tx_time2 = ofdm_modulate(tx_grid2.flatten(), num_subcarriers, cp_length)

    symbol_len = num_subcarriers + cp_length
    rx_time1 = np.zeros_like(tx_time1)
    rx_time2 = np.zeros_like(tx_time2)

    signal_power = 1.0
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear

    H_true_list = []
    for i in range(n_ofdm_symbols):
        s, e = i * symbol_len, (i + 1) * symbol_len
        x1b, x2b = tx_time1[s:e], tx_time2[s:e]
        H = generate_mimo_channel(num_rx=2, num_tx=2)
        H_true_list.append(H)
        noise1 = np.sqrt(noise_power / 2) * (np.random.randn(symbol_len) + 1j * np.random.randn(symbol_len))
        noise2 = np.sqrt(noise_power / 2) * (np.random.randn(symbol_len) + 1j * np.random.randn(symbol_len))
        rx_time1[s:e] = H[0, 0] * x1b + H[0, 1] * x2b + noise1
        rx_time2[s:e] = H[1, 0] * x1b + H[1, 1] * x2b + noise2

    rx_freq1 = ofdm_demodulate(rx_time1, num_subcarriers, cp_length).reshape(n_ofdm_symbols, num_subcarriers)
    rx_freq2 = ofdm_demodulate(rx_time2, num_subcarriers, cp_length).reshape(n_ofdm_symbols, num_subcarriers)

    det1 = np.zeros((n_ofdm_symbols, n_data_sub), dtype=complex)
    det2 = np.zeros((n_ofdm_symbols, n_data_sub), dtype=complex)

    for i in range(n_ofdm_symbols):
        if channel_knowledge == "perfect":
            H_use = H_true_list[i]
        else:
            y_p0 = np.array([rx_freq1[i, 0], rx_freq2[i, 0]])
            y_p1 = np.array([rx_freq1[i, 1], rx_freq2[i, 1]])
            H_ls = estimate_channel_ls(y_p0, y_p1, pilot_amp)
            H_use = H_ls if channel_knowledge == "ls" else estimate_channel_mmse(H_ls, noise_power, pilot_amp)

        H_inv = np.linalg.inv(H_use)
        Y = np.vstack([rx_freq1[i, 2:], rx_freq2[i, 2:]])
        X_hat = H_inv @ Y
        det1[i], det2[i] = X_hat[0], X_hat[1]

    return det1.flatten(), det2.flatten()


def test_phase3_channel_estimation():
    """Compare BER: Perfect CSI vs LS-estimated vs MMSE-estimated channel."""
    print("=" * 60)
    print(" PHASE 3 TEST: PERFECT CSI vs LS vs MMSE CHANNEL ESTIMATION")
    print("=" * 60)

    constellation = qam_constellation(QAM_ORDER)
    bits_per_symbol = int(np.log2(QAM_ORDER))
    n_data_sub = NUM_SUBCARRIERS - 2
    n_ofdm_symbols = NUM_OFDM_SYMBOLS
    n_bits = n_ofdm_symbols * n_data_sub * bits_per_symbol

    snr_range = [0, 5, 10, 15, 20, 25]
    results = {"perfect": [], "ls": [], "mmse": []}

    for snr_db in snr_range:
        row = []
        for mode in ["perfect", "ls", "mmse"]:
            bits1 = np.random.randint(0, 2, n_bits)
            bits2 = np.random.randint(0, 2, n_bits)
            sym1 = bits_to_symbols(bits1, constellation, bits_per_symbol)
            sym2 = bits_to_symbols(bits2, constellation, bits_per_symbol)

            det1, det2 = mimo_ofdm_transmit_receive_v2(
                sym1, sym2, NUM_SUBCARRIERS, CP_LENGTH, snr_db, channel_knowledge=mode)

            rx_bits1 = symbols_to_bits(det1, constellation, bits_per_symbol)
            rx_bits2 = symbols_to_bits(det2, constellation, bits_per_symbol)
            ber = (np.sum(bits1 != rx_bits1) + np.sum(bits2 != rx_bits2)) / (2 * n_bits)
            results[mode].append(ber)
            row.append(ber)

        print(f"SNR = {snr_db:2d} dB  |  Perfect = {row[0]:.6f}  |  LS = {row[1]:.6f}  |  MMSE = {row[2]:.6f}")

    return snr_range, results


def plot_mimo_results(snr_range, ber_mimo_list, ber_siso_list, results_phase3):
    """Generate two comparison plots: MIMO vs SISO, and Perfect vs LS vs MMSE CSI."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Plot 1: MIMO-OFDM vs SISO-OFDM
    axes[0].semilogy(snr_range, ber_mimo_list, 'o-', label='MIMO-OFDM (2x2, ZF)', linewidth=2)
    axes[0].semilogy(snr_range, ber_siso_list, 's-', label='SISO-OFDM (Rayleigh)', linewidth=2)
    axes[0].set_xlabel('SNR (dB)')
    axes[0].set_ylabel('Bit Error Rate (BER)')
    axes[0].set_title('MIMO-OFDM vs SISO-OFDM')
    axes[0].grid(True, which='both', alpha=0.3)
    axes[0].legend()

    # Plot 2: Perfect vs LS vs MMSE channel estimation
    axes[1].semilogy(snr_range, results_phase3['perfect'], 'o-', label='Perfect CSI', linewidth=2)
    axes[1].semilogy(snr_range, results_phase3['ls'], '^-', label='LS Estimation', linewidth=2)
    axes[1].semilogy(snr_range, results_phase3['mmse'], 'd-', label='MMSE Estimation', linewidth=2)
    axes[1].set_xlabel('SNR (dB)')
    axes[1].set_ylabel('Bit Error Rate (BER)')
    axes[1].set_title('Channel Estimation: Perfect vs LS vs MMSE')
    axes[1].grid(True, which='both', alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig('mimo_ofdm_results.png', dpi=150)
    print("\nSaved plot: mimo_ofdm_results.png")


def test_phase1_mimo():
    """Quick sanity test: 2x2 MIMO + ZF detector BER, QPSK, no OFDM yet."""
    print("=" * 55)
    print(" PHASE 1 TEST: 2x2 MIMO SPATIAL MULTIPLEXING + ZF DETECTOR")
    print("=" * 55)

    constellation = qam_constellation(4)  # QPSK for simplicity
    bits_per_symbol = 2
    n_symbols = 20000

    for snr_db in [0, 5, 10, 15, 20]:
        bits1 = np.random.randint(0, 2, n_symbols * bits_per_symbol)
        bits2 = np.random.randint(0, 2, n_symbols * bits_per_symbol)
        stream1 = bits_to_symbols(bits1, constellation, bits_per_symbol)
        stream2 = bits_to_symbols(bits2, constellation, bits_per_symbol)

        det1, det2 = mimo_transmit_receive(stream1, stream2, snr_db)

        rx_bits1 = symbols_to_bits(det1, constellation, bits_per_symbol)
        rx_bits2 = symbols_to_bits(det2, constellation, bits_per_symbol)

        errors = np.sum(bits1 != rx_bits1) + np.sum(bits2 != rx_bits2)
        total = len(bits1) + len(bits2)
        ber = errors / total

        print(f"SNR = {snr_db:2d} dB  ->  MIMO BER = {ber:.6f}")


if __name__ == "__main__":
    test_phase1_mimo()
    print("\nPhase 1 done. Uncomment below to also run original SISO simulation.\n")

    print("=" * 55)
    print(" OFDM COMMUNICATION SYSTEM SIMULATION")
    print(f" Subcarriers: {NUM_SUBCARRIERS} | CP Length: {CP_LENGTH} | Modulation: {QAM_ORDER}-QAM")
    print("=" * 55)

    print("\nRunning AWGN channel simulation...")
    ber_awgn = run_ber_simulation(channel_type="awgn")

    print("\nRunning Rayleigh fading channel simulation...")
    ber_rayleigh = run_ber_simulation(channel_type="rayleigh")

    plot_results(ber_awgn, ber_rayleigh)
    plot_constellation()

    print("\nSimulation complete! Check the generated PNG files for results.")
