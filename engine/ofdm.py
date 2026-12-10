
import torch
import numpy as np
import time

from sionna.phy import config
from engine.sionna_backend import _get_phy_components


@torch.no_grad()
def simulate_ofdm(
    modulation="QPSK",
    fft_size=64,
    cp_length=16,
    num_symbols=100,
    snr_db=20,
    channel_type="AWGN",
    seed=42
):

    start = time.perf_counter()

    torch.set_num_threads(2)
    config.seed = seed

    modulation_map = {
        "BPSK": 1,
        "QPSK": 2,
        "16-QAM": 4,
        "64-QAM": 6
    }

    k = modulation_map[modulation]

    if not 0 <= cp_length <= fft_size:
        raise ValueError("Invalid cyclic prefix length")

    constellation = (
        "pam" if modulation == "BPSK" else "qam"
    )

    total_bits = num_symbols * fft_size * k

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    bits = torch.randint(
        0, 2,
        (num_symbols, fft_size * k),
        generator=generator,
        device="cpu"
    ).float()

    # NVIDIA Sionna modulation
    mapper, awgn, demapper = _get_phy_components(
        constellation,
        k
    )

    tx_symbols = mapper(bits)

    # OFDM modulation: IFFT
    tx_time = torch.fft.ifft(
        tx_symbols,
        dim=-1,
        norm="ortho"
    )

    # Add cyclic prefix
    if cp_length > 0:
        cyclic_prefix = tx_time[:, -cp_length:]

        tx_cp = torch.cat(
            [cyclic_prefix, tx_time],
            dim=-1
        )
    else:
        tx_cp = tx_time

    # Channel impulse response
    if channel_type == "Multipath":
        taps = torch.tensor(
            [1.0 + 0j, 0j, 0.45 + 0.2j,
             0j, 0.2 - 0.1j],
            dtype=torch.complex64
        )

        taps = taps / torch.sqrt(
            torch.sum(torch.abs(taps) ** 2)
        )

    else:
        taps = torch.tensor(
            [1.0 + 0j],
            dtype=torch.complex64
        )

    # Linear convolution across OFDM symbols
    tx_stream = tx_cp.flatten()

    channel_output = torch.zeros_like(
        tx_stream
    )

    for delay, tap in enumerate(taps):

        if delay == 0:
            channel_output += tap * tx_stream

        else:
            channel_output[delay:] += (
                tap * tx_stream[:-delay]
            )

    # Add NVIDIA Sionna AWGN
    noise_power = 10 ** (-snr_db / 10)

    noise = torch.tensor(
        noise_power,
        dtype=torch.float32
    )

    rx_stream = awgn(
        channel_output,
        noise
    )

    rx_cp = rx_stream.reshape(
        num_symbols,
        fft_size + cp_length
    )

    # Remove cyclic prefix
    rx_time = rx_cp[:, cp_length:]

    # OFDM demodulation: FFT
    rx_symbols = torch.fft.fft(
        rx_time,
        dim=-1,
        norm="ortho"
    )

    # Frequency-domain channel response
    channel_response = torch.fft.fft(
        taps,
        n=fft_size
    )

    # Zero-forcing equalization
    safe_response = torch.where(
        torch.abs(channel_response) > 1e-8,
        channel_response,
        torch.ones_like(channel_response) * 1e-8
    )

    equalized = rx_symbols / safe_response

    effective_noise = noise / (
        torch.abs(safe_response) ** 2
    )

    # NVIDIA Sionna demodulation
    recovered_bits = demapper(
        equalized,
        effective_noise
    )

    bit_errors = int(
        (bits != recovered_bits).sum().item()
    )

    ber = bit_errors / total_bits

    # Error Vector Magnitude
    error_power = torch.mean(
        torch.abs(equalized - tx_symbols) ** 2
    ).item()

    signal_power = torch.mean(
        torch.abs(tx_symbols) ** 2
    ).item()

    evm = 100 * np.sqrt(
        error_power / signal_power
    )

    # Peak-to-Average Power Ratio
    power = torch.abs(tx_time) ** 2

    papr_per_symbol = 10 * torch.log10(
        power.max(dim=-1).values /
        power.mean(dim=-1)
    )

    average_papr = papr_per_symbol.mean().item()

    # Nominal efficiency including CP overhead
    efficiency = (
        k * fft_size /
        (fft_size + cp_length)
    )

    return {
        "modulation": modulation,
        "fft_size": fft_size,
        "cp_length": cp_length,
        "num_symbols": num_symbols,
        "channel": channel_type,
        "snr_db": snr_db,
        "total_bits": total_bits,
        "bit_errors": bit_errors,
        "ber": ber,
        "evm_percent": float(evm),
        "papr_db": average_papr,
        "spectral_efficiency": efficiency,
        "execution_time": time.perf_counter() - start,
        "tx_symbols": tx_symbols.cpu().numpy().flatten(),
        "rx_symbols": rx_symbols.cpu().numpy().flatten(),
        "equalized": equalized.cpu().numpy().flatten(),
        "tx_time": tx_cp[0].cpu().numpy(),
        "rx_time": rx_cp[0].cpu().numpy(),
        "channel_response":
            channel_response.cpu().numpy(),
        "papr_values": papr_per_symbol.cpu().numpy()
    }


if __name__ == "__main__":

    result = simulate_ofdm()

    for key, value in result.items():

        if not isinstance(value, np.ndarray):
            print(f"{key}: {value}")
