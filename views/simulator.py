
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from engine.sionna_backend import simulate_link
from views import TEAL, SLATE, style_figure


def show_simulator():

    st.title("Wireless Link Simulator")

    st.caption(
        "CPU-powered wireless communication "
        "simulation using NVIDIA Sionna PHY"
    )

    st.divider()

    # Simulation settings
    with st.form("simulation_settings"):

        st.subheader("Simulation Configuration")

        c1, c2, c3 = st.columns(3)

        with c1:
            modulation = st.selectbox(
                "Modulation",
                ["BPSK", "QPSK", "16-QAM", "64-QAM"],
                index=1
            )

        with c2:
            snr = st.slider(
                "SNR (dB)", 0, 30, 10
            )

        with c3:
            num_bits = st.select_slider(
                "Number of bits",
                options=[
                    1200, 6000, 12000,
                    24000, 60000
                ],
                value=12000
            )

        seed = st.number_input(
            "Random seed",
            min_value=0,
            max_value=999999,
            value=42
        )

        run = st.form_submit_button(
            "Run NVIDIA Simulation",
            type="primary",
            use_container_width=True
        )

    if run:
        try:
            with st.spinner("Running Sionna simulation..."):
                st.session_state["link_result"] = simulate_link(
                    modulation=modulation,
                    snr_db=snr,
                    num_bits=num_bits,
                    seed=int(seed)
                )
        except Exception as error:
            st.error(f"Simulation failed: {error}")
            return

    result = st.session_state.get("link_result")

    if result is None:
        st.info(
            "Configure your wireless link and "
            "click Run NVIDIA Simulation."
        )
        return

    st.success("NVIDIA Sionna simulation completed")

    st.caption(
        f"Last experiment: {result['modulation']} | "
        f"SNR: {result['snr_db']} dB | "
        f"Channel: AWGN"
    )

    # Performance metrics
    st.subheader("Performance Analysis")

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Bit Error Rate",
        f"{result['ber']:.6f}"
    )

    m2.metric(
        "Measured SNR",
        f"{result['measured_snr']:.2f} dB"
    )

    m3.metric(
        "EVM",
        f"{result['evm_percent']:.2f}%"
    )

    m4.metric(
        "Bit Accuracy",
        f"{(1-result['ber'])*100:.2f}%"
    )

    m5, m6, m7, m8 = st.columns(4)

    m5.metric(
        "Total Bits",
        result["total_bits"]
    )

    m6.metric(
        "Bit Errors",
        result["bit_errors"]
    )

    m7.metric(
        "Bits / Symbol",
        result["bits_per_symbol"]
    )

    m8.metric(
        "Execution Time",
        f"{result['execution_time']:.3f} s"
    )

    # Limit plotted samples for performance
    tx = result["transmitted"]
    rx = result["received"]

    plot_tx = tx[:3000]
    plot_rx = rx[:3000]

    st.divider()

    st.subheader("Constellation Analysis")

    fig = go.Figure()

    fig.add_trace(
        go.Scattergl(
            x=plot_rx.real,
            y=plot_rx.imag,
            mode="markers",
            name="Received Symbols",
            marker=dict(
                color=SLATE,
                size=5,
                opacity=0.4
            )
        )
    )

    ideal = np.unique(tx)

    fig.add_trace(
        go.Scatter(
            x=ideal.real,
            y=ideal.imag,
            mode="markers",
            name="Ideal Symbols",
            marker=dict(
                color=TEAL,
                size=12,
                symbol="x"
            )
        )
    )

    style_figure(
        fig,
        height=440,
        equal_axes=True,
        xaxis_title="In-phase (I)",
        yaxis_title="Quadrature (Q)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )

    left_col, right_col = st.columns([1.05, 1.25])

    with left_col:
        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # Symbol comparison
    count = min(100, len(tx))

    waveform = go.Figure()

    waveform.add_trace(
        go.Scatter(
            x=np.arange(count),
            y=tx[:count].real,
            name="Transmitted I",
            line=dict(color=TEAL, width=2)
        )
    )

    waveform.add_trace(
        go.Scatter(
            x=np.arange(count),
            y=rx[:count].real,
            name="Received I",
            line=dict(color=SLATE, width=1.5)
        )
    )

    style_figure(
        waveform,
        height=440,
        xaxis_title="Symbol Index",
        yaxis_title="In-phase Amplitude",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )

    with right_col:
        st.plotly_chart(
            waveform,
            use_container_width=True
        )

    # Export simulation data
    st.subheader("Experiment Results")

    report = pd.DataFrame([{
        key: value
        for key, value in result.items()
        if key not in ["transmitted", "received"]
    }])

    st.dataframe(
        report.T.astype(str).rename(columns={0: "Value"}),
        use_container_width=True
    )

    st.download_button(
        label="Download Experiment CSV",
        data=report.to_csv(index=False),
        file_name="Radianics_experiment.csv",
        mime="text/csv"
    )

    st.caption(
        "Uncoded wireless link simulation using "
        "normalized symbol energy and an AWGN channel. "
        "Results are simulated, not live network measurements."
    )
