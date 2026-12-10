# Radianics — Installation & Quick Start

Run Radianics locally without a dedicated NVIDIA GPU or CUDA installation.

## Requirements

- Python 3.13 (64-bit recommended)
- 8 GB RAM recommended
- Internet access for initial dependency installation
- A modern web browser

## 1. Download

[Download Radianics ZIP](https://github.com/PrajwalK-2007/Radianics/archive/refs/heads/main.zip)

Extract the ZIP and open a terminal in the extracted project folder containing `app.py`.

## 2. Install and run

### Windows (PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m streamlit run app.py
```

### Linux and macOS

```bash
python3.13 -m venv venv
./venv/bin/python -m pip install --upgrade pip
./venv/bin/python -m pip install -r requirements.txt
./venv/bin/python -m streamlit run app.py
```

## 3. Open the application

Visit [http://localhost:8501](http://localhost:8501) in your browser, or use the local URL printed in the terminal. Keep the terminal running while using the application. Press `Ctrl+C` to stop it.

For subsequent launches, run only the final Streamlit command for your operating system.

## Troubleshooting

- If Python is not found, install Python 3.13 from [python.org](https://www.python.org/downloads/) and reopen the terminal.
- If dependency installation fails, check the error and platform-specific PyTorch CPU installation instructions at [pytorch.org](https://pytorch.org/get-started/locally/). Do not arbitrarily change package versions.
- Report reproducible errors through [GitHub Issues](https://github.com/PrajwalK-2007/Radianics/issues).

## Availability

Radianics is a locally hosted, independent wireless research application powered by NVIDIA Sionna. No public live application is currently available. The localhost URL works only on the computer running the application. Windows CPU execution has been demonstrated; Linux and macOS compatibility depends on dependency availability and has not been independently verified.

[Back to the Radianics repository](https://github.com/PrajwalK-2007/Radianics)
