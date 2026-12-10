
import numpy as np
import pandas as pd

from engine.sionna_backend import simulate_link


MODULATION_ORDER = {
    "BPSK": 1,
    "QPSK": 2,
    "16-QAM": 4,
    "64-QAM": 6
}


def evaluate_modulations(
    snr_db,
    target_ber=0.001,
    num_bits=12000,
    seed=42
):

    results = []

    for modulation, bits_per_symbol in (
        MODULATION_ORDER.items()
    ):

        result = simulate_link(
            modulation=modulation,
            snr_db=snr_db,
            num_bits=num_bits,
            seed=seed
        )

        ber = result["ber"]

        # Estimated correctly received
        # information bits per symbol
        effective_rate = (
            bits_per_symbol * (1 - ber)
        )

        results.append({
            "Modulation": modulation,
            "SNR (dB)": snr_db,
            "BER": ber,
            "Bit Errors": result["bit_errors"],
            "Total Bits": result["total_bits"],
            "Bits per Symbol": bits_per_symbol,
            "Effective Rate": effective_rate,
            "EVM (%)": result["evm_percent"],
            "Target Met": ber <= target_ber
        })

    table = pd.DataFrame(results)

    eligible = table[
        table["Target Met"]
    ]

    if eligible.empty:

        selected = None
        status = "Outage"

    else:

        selected = eligible.sort_values(
            "Bits per Symbol",
            ascending=False
        ).iloc[0].to_dict()

        status = "Connected"

    return {
        "table": table,
        "selected": selected,
        "status": status,
        "target_ber": target_ber
    }


def simulate_adaptive_network(
    num_intervals=40,
    average_snr=15,
    variation=8,
    target_ber=0.001,
    num_bits=12000,
    fixed_modulation="QPSK",
    seed=42,
    progress_callback=None
):

    rng = np.random.default_rng(seed)

    t = np.arange(num_intervals)

    # Simulated changing channel conditions
    snr_values = np.clip(
        average_snr
        + variation * np.sin(
            2 * np.pi * t / 20
        )
        + rng.normal(0, 1.5, num_intervals),
        0,
        35
    )

    rows = []

    for i, snr in enumerate(snr_values):

        evaluation = evaluate_modulations(
            snr_db=float(snr),
            target_ber=target_ber,
            num_bits=num_bits,
            seed=seed + i
        )

        table = evaluation["table"]

        selected = evaluation["selected"]

        fixed = table[
            table["Modulation"]
            == fixed_modulation
        ].iloc[0]

        if selected is None:

            adaptive_modulation = "Outage"
            adaptive_ber = np.nan
            adaptive_rate = 0.0

        else:

            adaptive_modulation = (
                selected["Modulation"]
            )

            adaptive_ber = selected["BER"]

            adaptive_rate = (
                selected["Effective Rate"]
            )

        rows.append({
            "Interval": i + 1,
            "SNR (dB)": float(snr),

            "Adaptive Modulation":
                adaptive_modulation,

            "Adaptive BER":
                adaptive_ber,

            "Adaptive Rate":
                adaptive_rate,

            "Fixed Modulation":
                fixed_modulation,

            "Fixed BER":
                float(fixed["BER"]),

            "Fixed Rate":
                float(fixed["Effective Rate"]),

            "Fixed Target Met":
                bool(fixed["Target Met"]),

            "Adaptive Status":
                evaluation["status"]
        })

        if progress_callback:

            progress_callback(
                (i + 1) / num_intervals
            )

    return pd.DataFrame(rows)


if __name__ == "__main__":

    result = evaluate_modulations(
        snr_db=15,
        target_ber=0.001
    )

    print(result["table"].to_string(
        index=False
    ))

    print("\nStatus:", result["status"])

    if result["selected"] is not None:

        print(
            "Recommended modulation:",
            result["selected"]["Modulation"]
        )
