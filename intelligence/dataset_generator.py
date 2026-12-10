
import numpy as np
import pandas as pd

from engine.sionna_backend import simulate_link


FAULTS = [
    "Normal",
    "Low SNR",
    "Interference",
    "Deep Fading",
    "Frequency Offset",
    "Multipath"
]


FEATURES = [
    "signal_power",
    "power_variation",
    "evm",
    "phase_error",
    "frequency_drift",
    "spectral_peak",
    "lag_correlation",
    "channel_gain",
    "residual_power"
]


def generate_signal(condition, seed):

    rng = np.random.default_rng(seed)

    result = simulate_link(
        modulation="QPSK",
        snr_db=float(rng.uniform(18, 30)),
        num_bits=2048,
        seed=seed
    )

    tx = result["transmitted"]
    rx = result["received"].copy()

    n = np.arange(len(tx))

    def noise(power):

        return np.sqrt(power / 2) * (
            rng.standard_normal(len(tx))
            + 1j * rng.standard_normal(len(tx))
        )

    if condition == "Low SNR":

        rx = rx + noise(
            rng.uniform(0.4, 1.5)
        )

    elif condition == "Interference":

        amplitude = rng.uniform(0.4, 1.2)
        frequency = rng.uniform(0.03, 0.4)

        rx = rx + amplitude * np.exp(
            2j * np.pi * frequency * n
        )

    elif condition == "Deep Fading":

        rx = (
            rx * rng.uniform(0.08, 0.35)
            + noise(rng.uniform(0.01, 0.05))
        )

    elif condition == "Frequency Offset":

        offset = rng.uniform(0.002, 0.02)

        rx = rx * np.exp(
            2j * np.pi * offset * n
        )

    elif condition == "Multipath":

        delayed = np.zeros_like(tx)

        delay = int(rng.integers(1, 5))

        delayed[delay:] = tx[:-delay]

        coefficient = (
            rng.uniform(0.3, 0.8)
            * np.exp(1j * rng.uniform(0, 2*np.pi))
        )

        rx = rx + coefficient * delayed

    elif condition != "Normal":

        raise ValueError("Unknown condition")

    return tx, rx


def extract_features(tx, rx):

    eps = 1e-12

    power = np.abs(rx) ** 2

    residual = rx - tx

    phase = np.angle(
        rx * np.conj(tx)
    )

    phase_difference = np.angle(
        (rx[1:] * np.conj(tx[1:]))
        * np.conj(
            rx[:-1] * np.conj(tx[:-1])
        )
    )

    spectrum = np.abs(
        np.fft.fft(residual)
    ) ** 2

    correlation = np.abs(
        np.vdot(rx[:-1], rx[1:])
    ) / (
        np.linalg.norm(rx[:-1])
        * np.linalg.norm(rx[1:])
        + eps
    )

    gain = np.vdot(tx, rx) / (
        np.vdot(tx, tx).real + eps
    )

    return {
        "signal_power":
            float(np.mean(power)),

        "power_variation":
            float(np.std(power)),

        "evm":
            float(np.sqrt(
                np.mean(np.abs(residual)**2)
                / (
                    np.mean(np.abs(tx)**2)
                    + eps
                )
            )),

        "phase_error":
            float(np.std(phase)),

        "frequency_drift":
            float(np.abs(
                np.mean(phase_difference)
            )),

        "spectral_peak":
            float(
                np.max(spectrum)
                / (np.sum(spectrum) + eps)
            ),

        "lag_correlation":
            float(correlation),

        "channel_gain":
            float(np.abs(gain)),

        "residual_power":
            float(np.mean(
                np.abs(residual)**2
            ))
    }


def generate_dataset(
    samples_per_class=100,
    seed=1000,
    progress_callback=None
):

    rows = []

    total = len(FAULTS) * samples_per_class

    completed = 0

    for condition in FAULTS:

        for _ in range(samples_per_class):

            experiment_seed = seed + completed

            tx, rx = generate_signal(
                condition,
                experiment_seed
            )

            features = extract_features(tx, rx)

            features["condition"] = condition

            rows.append(features)

            completed += 1

            if progress_callback:

                progress_callback(
                    completed / total
                )

    return pd.DataFrame(rows)


if __name__ == "__main__":

    dataset = generate_dataset(10)

    print(dataset.head())

    print("\nDataset shape:", dataset.shape)

    print("\nClass distribution:")

    print(
        dataset["condition"].value_counts()
    )
