from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from engine.sionna_backend import MODULATIONS, simulate_link
from engine.ofdm import simulate_ofdm
from engine.adaptive_modulation import evaluate_modulations, simulate_adaptive_network
from engine.channels import simulate_channel, calculate_coverage
from engine.report_generator import generate_report
from intelligence.dataset_generator import FAULTS, FEATURES, generate_dataset, generate_signal, extract_features
from intelligence.fault_classifier import train_model, diagnose_signal


BASE = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("modulation,expected_bps", [
    ("BPSK", 1),
    ("QPSK", 2),
    ("16-QAM", 4),
    ("64-QAM", 6),
])
def test_sionna_modulations_and_reproducibility(modulation, expected_bps):
    r1 = simulate_link(modulation=modulation, snr_db=12, num_bits=6000, seed=42)
    r2 = simulate_link(modulation=modulation, snr_db=12, num_bits=6000, seed=42)

    assert r1["bits_per_symbol"] == expected_bps
    assert r1["backend"] == "NVIDIA Sionna PHY"
    assert r1["device"] == "CPU"
    assert r1["ber"] == r2["ber"]
    assert r1["bit_errors"] == r2["bit_errors"]
    assert np.allclose(r1["transmitted"], r2["transmitted"])
    assert np.allclose(r1["received"], r2["received"])


def test_low_and_high_snr_behavior():
    low = simulate_link(modulation="QPSK", snr_db=0, num_bits=12000, seed=42)
    high = simulate_link(modulation="QPSK", snr_db=24, num_bits=12000, seed=42)
    assert low["ber"] > high["ber"]
    assert high["ber"] == 0.0
    assert high["bit_errors"] == 0


def test_ber_lab_36_simulation_regression():
    snr_values = list(range(0, 25, 3))  # 9 points: 0, 3, 6, 9, 12, 15, 18, 21, 24
    assert len(snr_values) == 9
    rows = []
    completed = 0
    for mod in MODULATIONS:
        for snr in snr_values:
            res = simulate_link(modulation=mod, snr_db=snr, num_bits=12000, seed=42 + completed)
            rows.append(res)
            completed += 1

    assert len(rows) == 36
    assert sum(r["total_bits"] for r in rows) == 432000
    assert any(r["ber"] == 0.0 for r in rows)


def test_ofdm_awgn_and_multipath_equalization():
    awgn_res = simulate_ofdm(modulation="QPSK", fft_size=64, cp_length=16, num_symbols=40, snr_db=20, channel_type="AWGN", seed=42)
    mp_res = simulate_ofdm(modulation="QPSK", fft_size=64, cp_length=16, num_symbols=40, snr_db=25, channel_type="Multipath", seed=42)

    assert awgn_res["ber"] == 0.0
    assert mp_res["ber"] < 0.01
    assert mp_res["papr_db"] > 0
    assert mp_res["spectral_efficiency"] == pytest.approx(2 * 64 / 80)

    with pytest.raises(ValueError):
        simulate_ofdm(fft_size=64, cp_length=128)


def test_ml_dataset_training_and_diagnosis():
    dataset = generate_dataset(samples_per_class=5, seed=1000)
    assert len(dataset) == 5 * len(FAULTS)
    assert set(FEATURES).issubset(dataset.columns)

    training = train_model(samples_per_class=25)
    assert training["metrics"]["accuracy"] > 0.85
    assert training["matrix"].shape == (len(FAULTS), len(FAULTS))

    tx, rx = generate_signal("Interference", seed=200042)
    feats = extract_features(tx, rx)
    diag = diagnose_signal(training["model"], feats)
    assert diag["prediction"] in FAULTS
    assert 0.0 <= diag["confidence"] <= 1.0
    assert sum(diag["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)


def test_adaptive_modulation_and_outage():
    good = evaluate_modulations(snr_db=15, target_ber=0.001, num_bits=12000, seed=42)
    assert good["status"] == "Connected"
    assert good["selected"]["Modulation"] == "QPSK"

    outage = evaluate_modulations(snr_db=-5, target_ber=0.0001, num_bits=6000, seed=42)
    assert outage["status"] == "Outage"
    assert outage["selected"] is None

    dyn = simulate_adaptive_network(num_intervals=10, average_snr=15, variation=8, target_ber=0.001, num_bits=6000, seed=42)
    assert len(dyn) == 10
    assert "Adaptive Rate" in dyn.columns


def test_channels_and_coverage_regression():
    for ch in ("AWGN", "Rayleigh", "Rician"):
        res = simulate_channel(modulation="QPSK", channel_type=ch, snr_db=15, num_bits=6000, seed=42)
        assert 0.0 <= res["ber"] <= 1.0
        assert res["evm_percent"] > 0

    cov = calculate_coverage()
    assert cov["coverage_distance_m"] == pytest.approx(332.67, abs=0.5)


def test_html_report_generation():
    link = simulate_link(modulation="QPSK", snr_db=12, num_bits=6000, seed=42)
    ber_df = pd.DataFrame([
        {"Modulation": "BPSK", "SNR (dB)": 0, "BER": 0.08, "Bit Errors": 480, "Total Bits": 6000, "EVM (%)": 100.0, "Execution Time (s)": 0.01},
        {"Modulation": "BPSK", "SNR (dB)": 12, "BER": 0.0, "Bit Errors": 0, "Total Bits": 6000, "EVM (%)": 25.0, "Execution Time (s)": 0.01},
    ])
    html_out = generate_report(
        title="Radianics Test Report",
        author="Test Engineer",
        experiments={"link_result": link, "ber_results": ber_df},
        notes="Verification run",
    )
    assert "Radianics" in html_out
    assert "AerialScope" not in html_out
    assert "color: white;" not in html_out
    assert "Test Engineer" in html_out


def test_logo_and_favicon_valid():
    logo_path = BASE / "assets" / "logo.png"
    favicon_path = BASE / "assets" / "favicon.png"
    assert logo_path.exists()
    assert favicon_path.exists()
    with Image.open(logo_path) as img:
        assert img.size[0] > 0 and img.size[1] > 0
    with Image.open(favicon_path) as fav:
        assert fav.size == (128, 128)
