<div align="center">
  <img src="assets/logo.png" alt="Radianics" width="280">
  <h3>Wireless Research &amp; Engineering Platform</h3>
  <p>
    A scientific workspace for wireless communication simulation, signal analysis, and intelligent link optimization — powered by <strong>NVIDIA Sionna PHY</strong> and <strong>PyTorch</strong> on CPU.
  </p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.13.5-20272B?style=flat-square&logo=python&logoColor=white" alt="Python 3.13.5">
    <img src="https://img.shields.io/badge/NVIDIA%20Sionna-2.2.1-168A9D?style=flat-square" alt="NVIDIA Sionna 2.2.1">
    <img src="https://img.shields.io/badge/PyTorch-2.15.0%2Bcpu-20272B?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch CPU">
    <img src="https://img.shields.io/badge/Streamlit-1.68-168A9D?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit">
    <img src="https://img.shields.io/badge/Tests-12%20Passed-168A9D?style=flat-square" alt="12 Passed">
  </p>

  <p>
    <a href="#laboratories">Laboratories</a> •
    <a href="#quick-start">Quick Start</a> •
    <a href="#architecture">Architecture</a> •
    <a href="#verified-benchmarks">Benchmarks</a> •
    <a href="#known-limitations">Limitations</a>
  </p>
</div>

> **Disclaimer:** Radianics is an independent educational and research platform. It is **not** an official NVIDIA product.

---

## Overview

**Radianics** brings physical-layer wireless simulation, multicarrier OFDM analysis, fading channel modeling, machine-learning fault diagnosis, and link-budget planning into a single CPU-friendly Streamlit application. Every simulation runs live using **NVIDIA Sionna PHY** (`Mapper`, `AWGN`, `Demapper`), **PyTorch**, **SciPy**, and **Scikit-learn** with deterministic random seeds and zero hardcoded dashboard data.

---
## Quick Start

[Download Radianics](https://github.com/PrajwalK-2007/Radianics/archive/refs/heads/main.zip) | [Installation Guide](INSTALL.md)

- No dedicated NVIDIA GPU required.
- No CUDA installation required.
- Runs locally on compatible laptops.
- No paid APIs or subscriptions required.

Follow the installation guide to set up and launch Radianics.
---
## Laboratories

| # | Laboratory | Key Capabilities | Export |
|:-:|:---|:---|:---|
| 1 | **Overview** | Live session KPIs, BER activity chart, and experiment readiness tracker | — |
| 2 | **Wireless Link** | End-to-end BPSK, QPSK, 16-QAM, 64-QAM over AWGN; constellations, I/Q waveforms, EVM, measured SNR | `CSV` |
| 3 | **BER Analysis** | Multi-modulation SNR sweeps, log-BER curves (`1/N` display floor for 0 errors), analytical BPSK/QPSK reference, EVM | `CSV` |
| 4 | **OFDM Laboratory** | IFFT/FFT chain, configurable cyclic prefix, AWGN & 5-tap multipath, zero-forcing equalization, PAPR distribution | `CSV` |
| 5 | **Fault Diagnosis** | Random Forest classifier on 6 synthetic Sionna impairments (`Normal`, `Low SNR`, `Interference`, `Deep Fading`, `Frequency Offset`, `Multipath`) | `CSV` |
| 6 | **Link Adaptation** | Target-BER modulation optimizer with outage detection + dynamic time-varying SNR simulation vs. fixed modulation | `CSV` |
| 7 | **Channel Laboratory** | Flat fading (AWGN, Rayleigh, Rician K-factor) + analytical log-distance wireless coverage planner | `CSV` |
| 8 | **Research Reports** | Self-contained, print-friendly HTML research reports with embedded Plotly figures, tables, and researcher notes | `HTML` |

---

## Quick Start

### Hardware & Environment

Designed to run smoothly on standard CPU-only laptops without a discrete GPU or CUDA:

- **Tested Hardware:** Intel Core i5-6300U · 8 GB RAM · Windows (CPU-only)
- **Python:** 3.13.5
- **Core Stack:** `sionna==2.2.1`, `torch==2.15.0+cpu`, `streamlit==1.68.0`, `numpy`, `scipy`, `pandas`, `plotly`, `scikit-learn`, `pillow`, `pytest`

### 1. Clone & Set Up Environment

```powershell
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

```bash
# Linux / macOS
python3 -m venv venv
source venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

### 2. Launch the Application

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

Open **[http://127.0.0.1:8501](http://127.0.0.1:8501)** in your browser.

### 3. Run the Test Suite

```powershell
.\venv\Scripts\python.exe -m pytest -q
```

---

## Architecture

```text
AerialScope/
├── app.py                          # Main entrypoint, sidebar navigation & Overview
├── requirements.txt                # Pinned Python dependencies (CPU-only PyTorch)
├── .streamlit/config.toml          # Light scientific theme & localhost server settings
├── assets/
│   ├── logo.png                    # Radianics horizontal brand lockup
│   ├── favicon.png                 # Browser tab icon
│   └── styles.css                  # Linear / Vercel / Stripe-inspired UI stylesheet
├── engine/
│   ├── sionna_backend.py           # Cached Sionna PHY Mapper / AWGN / Demapper engine
│   ├── ofdm.py                     # Educational OFDM transmitter, channel & equalizer
│   ├── adaptive_modulation.py      # Target-BER optimizer & dynamic network simulator
│   ├── channels.py                 # Rayleigh/Rician fading & log-distance coverage model
│   └── report_generator.py         # Offline-ready HTML research report builder
├── intelligence/
│   ├── dataset_generator.py        # Synthetic Sionna impairment generator & 9 signal features
│   └── fault_classifier.py         # Random Forest training, evaluation & live diagnosis
├── views/                          # Modular Streamlit pages & shared Plotly styling
└── tests/
    └── test_radianics.py           # 12-test automated pytest regression suite
```

### NVIDIA Sionna CPU Optimization

- Executes `sionna.phy.mapping.Mapper`, `sionna.phy.mapping.Demapper`, and `sionna.phy.channel.AWGN` on CPU with `torch.set_num_threads(2)`.
- Caches stateless PHY module instances via `functools.lru_cache` in `engine/sionna_backend.py`, shared across `ofdm.py` and `channels.py` to keep multi-point sweeps and ML dataset generation fast.
- Enforces deterministic seeds (`config.seed` and `torch.Generator`) for reproducible experiments.

---

## Verified Benchmarks

All results below are produced directly by the live simulation engines and verified by `pytest`:

| Experiment / Module | Configuration | Verified Result |
|:---|:---|:---|
| **BER Comparison Sweep** | 4 modulations × 9 SNR points (0–24 dB, step 3 dB), 12,000 bits/pt | 36 simulations · 432,000 bits · clean waterfall curves |
| **OFDM Recovery** | QPSK, FFT=64, CP=16, 40 symbols | `0.0` BER (AWGN @ 20 dB) · `< 0.01` BER (Multipath @ 25 dB) |
| **AI Fault Diagnosis** | Random Forest (100 trees), independent train/test seeds | `~99.2%` accuracy across 6 impairment classes |
| **Coverage Planner** | 3.5 GHz, 30 dBm Tx, 5 dBi Tx gain, 20 MHz BW, NF 7 dB, n=3.0 | **332.7 m** estimated coverage radius |
| **Regression Suite** | `pytest -q` | **12 / 12 passed** |

---

## Known Limitations

- **Uncoded PHY Links:** Simulations do not include forward error correction (LDPC, Polar, or Turbo coding).
- **Finite-Sample BER:** Zero observed bit errors in a finite simulation do not imply zero theoretical BER; `1/N` is used solely as a logarithmic plotting floor.
- **Educational OFDM & Fading:** Equalizers assume perfect channel state information (CSI) and are not full 3GPP 5G NR stacks.
- **Synthetic ML Validation:** Fault diagnosis is trained and evaluated on synthetic QPSK signals with known reference symbols, not live cellular network captures.
- **Bit-Level Adaptation Proxy:** Effective bits/symbol (`k * (1 - BER)`) excludes protocol overhead, feedback delay, and scheduling.
- **Analytical Propagation:** Coverage planning uses a log-distance path-loss model without terrain, buildings, or Sionna RT ray tracing.
- **Session Storage:** Experiment results live in `st.session_state` and reset when the Streamlit server restarts.

---

## Roadmap

- Channel coding (`sionna.phy.fec` LDPC / Polar) integration
- Pilot-based channel estimation for OFDM and fading channels
- Time-correlated mobility fading models (TDL / CDL)
- Multi-modulation support for AI fault diagnosis

---

## License

`LICENSE` is currently empty — please add your preferred open-source license (e.g., MIT or Apache-2.0) before publishing the repository.

---

## References

- [NVIDIA Sionna GitHub Repository](https://github.com/NVlabs/sionna)
- [NVIDIA Sionna Documentation](https://nvlabs.github.io/sionna/)
- [PyTorch Documentation](https://pytorch.org/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)
