
import torch
import numpy as np
import time
from functools import lru_cache

from sionna.phy.mapping import Mapper, Demapper
from sionna.phy.channel import AWGN
from sionna.phy import config

torch.set_num_threads(2)


@lru_cache(maxsize=16)
def _get_phy_components(constellation_type, bits_per_symbol):
    mapper = Mapper(constellation_type, bits_per_symbol, device="cpu")
    channel = AWGN(device="cpu")
    demapper = Demapper(
        "app",
        constellation_type,
        bits_per_symbol,
        hard_out=True,
        device="cpu"
    )
    return mapper, channel, demapper

MODULATIONS = {
    "BPSK": 1,
    "QPSK": 2,
    "16-QAM": 4,
    "64-QAM": 6
}


@torch.no_grad()
def simulate_link(
    modulation="QPSK",
    snr_db=10,
    num_bits=12000,
    seed=42
):
    start_time = time.perf_counter()

    config.seed = seed

    bits_per_symbol = MODULATIONS[modulation]

    constellation_type = (
        "pam" if modulation == "BPSK" else "qam"
    )

    num_bits = (
        num_bits // bits_per_symbol
    ) * bits_per_symbol

    # Generate binary data
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    bits = torch.randint(
        0, 2,
        (1, num_bits),
        generator=generator,
        device="cpu"
    ).float()

    # NVIDIA Sionna transmitter, channel, and receiver
    mapper, channel, demapper = _get_phy_components(
        constellation_type,
        bits_per_symbol
    )

    transmitted = mapper(bits)

    # Convert SNR to noise variance
    noise_power = 10 ** (-snr_db / 10)

    noise = torch.tensor(
        noise_power,
        dtype=torch.float32
    )

    received = channel(transmitted, noise)

    recovered_bits = demapper(received, noise)

    # Calculate actual bit errors
    errors = int(
        (bits != recovered_bits).sum().item()
    )

    ber = errors / num_bits

    # Calculate signal quality
    signal_power = torch.mean(
        torch.abs(transmitted) ** 2
    ).item()

    measured_noise = torch.mean(
        torch.abs(received - transmitted) ** 2
    ).item()

    measured_snr = 10 * np.log10(
        signal_power / max(measured_noise, 1e-12)
    )

    evm = np.sqrt(
        measured_noise / signal_power
    ) * 100

    execution_time = time.perf_counter() - start_time

    return {
        "modulation": modulation,
        "snr_db": snr_db,
        "measured_snr": float(measured_snr),
        "total_bits": num_bits,
        "bit_errors": errors,
        "ber": ber,
        "evm_percent": float(evm),
        "bits_per_symbol": bits_per_symbol,
        "execution_time": execution_time,
        "transmitted": transmitted.cpu().numpy().flatten(),
        "received": received.cpu().numpy().flatten(),
        "backend": "NVIDIA Sionna PHY",
        "device": "CPU"
    }


if __name__ == "__main__":
    result = simulate_link()

    for key, value in result.items():
        if key not in ["transmitted", "received"]:
            print(f"{key}: {value}")
