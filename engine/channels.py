
import torch
import numpy as np
import pandas as pd
import time

from sionna.phy import config
from engine.sionna_backend import _get_phy_components


MODULATIONS = {
    "BPSK": 1,
    "QPSK": 2,
    "16-QAM": 4,
    "64-QAM": 6
}


@torch.no_grad()
def simulate_channel(
    modulation="QPSK",
    channel_type="Rayleigh",
    snr_db=15,
    num_bits=12000,
    k_factor_db=6,
    seed=42
):

    start = time.perf_counter()

    torch.set_num_threads(2)
    config.seed = seed

    k = MODULATIONS[modulation]

    constellation = (
        "pam" if modulation == "BPSK"
        else "qam"
    )

    num_bits = (num_bits // k) * k

    generator = torch.Generator(
        device="cpu"
    )

    generator.manual_seed(seed)

    bits = torch.randint(
        0, 2,
        (1, num_bits),
        generator=generator
    ).float()

    mapper, awgn, demapper = _get_phy_components(
        constellation,
        k
    )

    tx = mapper(bits)

    real = torch.randn(
        tx.shape,
        generator=generator
    )

    imag = torch.randn(
        tx.shape,
        generator=generator
    )

    scatter = (real + 1j * imag) / np.sqrt(2)

    if channel_type == "AWGN":

        h = torch.ones_like(tx)

    elif channel_type == "Rayleigh":

        h = scatter

    elif channel_type == "Rician":

        K = 10 ** (k_factor_db / 10)

        h = (
            np.sqrt(K / (K + 1))
            + np.sqrt(1 / (K + 1)) * scatter
        )

    else:

        raise ValueError("Unknown channel")

    faded = tx * h

    noise_power = 10 ** (-snr_db / 10)

    noise = torch.tensor(
        noise_power,
        dtype=torch.float32
    )

    rx = awgn(faded, noise)

    # Perfect channel knowledge
    safe_h = torch.where(
        torch.abs(h) > 1e-8,
        h,
        torch.ones_like(h) * 1e-8
    )

    equalized = rx / safe_h

    effective_noise = (
        noise / torch.abs(safe_h)**2
    )

    recovered = demapper(
        equalized,
        effective_noise
    )

    errors = int(
        (bits != recovered).sum().item()
    )

    evm = 100 * np.sqrt(
        torch.mean(
            torch.abs(equalized - tx)**2
        ).item()
        / torch.mean(
            torch.abs(tx)**2
        ).item()
    )

    gain = torch.abs(h)**2

    instantaneous_snr = (
        gain / noise_power
    )

    return {
        "modulation": modulation,
        "channel": channel_type,
        "snr_db": snr_db,
        "k_factor_db": k_factor_db,
        "total_bits": num_bits,
        "bit_errors": errors,
        "ber": errors / num_bits,
        "evm_percent": float(evm),
        "mean_channel_gain": gain.mean().item(),
        "execution_time":
            time.perf_counter() - start,
        "tx": tx.cpu().numpy().flatten(),
        "rx": rx.cpu().numpy().flatten(),
        "equalized":
            equalized.cpu().numpy().flatten(),
        "channel_gain":
            gain.cpu().numpy().flatten(),
        "instantaneous_snr":
            instantaneous_snr.cpu().numpy().flatten()
    }


def calculate_coverage(
    frequency_ghz=3.5,
    tx_power_dbm=30,
    tx_gain_dbi=5,
    rx_gain_dbi=0,
    bandwidth_mhz=20,
    noise_figure_db=7,
    path_loss_exponent=3.0,
    max_distance_m=1000,
    minimum_snr_db=10
):

    distance = np.linspace(
        1, max_distance_m, 300
    )

    frequency_hz = frequency_ghz * 1e9

    speed_of_light = 299792458

    # Free-space reference loss at one meter
    reference_loss = 20 * np.log10(
        4 * np.pi * frequency_hz
        / speed_of_light
    )

    # Log-distance path loss model
    path_loss = (
        reference_loss
        + 10 * path_loss_exponent
        * np.log10(distance)
    )

    received_power = (
        tx_power_dbm
        + tx_gain_dbi
        + rx_gain_dbi
        - path_loss
    )

    noise_floor = (
        -174
        + 10 * np.log10(
            bandwidth_mhz * 1e6
        )
        + noise_figure_db
    )

    snr = received_power - noise_floor

    allowable_loss = (
        tx_power_dbm
        + tx_gain_dbi
        + rx_gain_dbi
        - noise_floor
        - minimum_snr_db
    )

    coverage_distance = 10 ** (
        (allowable_loss - reference_loss)
        / (10 * path_loss_exponent)
    )

    table = pd.DataFrame({
        "Distance (m)": distance,
        "Path Loss (dB)": path_loss,
        "Received Power (dBm)": received_power,
        "SNR (dB)": snr,
        "Coverage Available":
            snr >= minimum_snr_db
    })

    return {
        "table": table,
        "noise_floor_dbm": noise_floor,
        "coverage_distance_m": coverage_distance,
        "frequency_ghz": frequency_ghz,
        "minimum_snr_db": minimum_snr_db
    }


if __name__ == "__main__":

    for channel in [
        "AWGN", "Rayleigh", "Rician"
    ]:

        result = simulate_channel(
            channel_type=channel
        )

        print(
            channel,
            "| BER:", result["ber"],
            "| EVM:", result["evm_percent"]
        )

    coverage = calculate_coverage()

    print(
        "Estimated coverage distance:",
        coverage["coverage_distance_m"],
        "meters"
    )
