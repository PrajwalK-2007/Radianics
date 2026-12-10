
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from engine.ofdm import simulate_ofdm
from views import TEAL, SLATE, style_figure


def show_ofdm_lab():

    st.title("OFDM Research Laboratory")

    st.caption(
        "Orthogonal Frequency Division Multiplexing | "
        "NVIDIA Sionna PHY + PyTorch"
    )

    st.divider()

    with st.form("ofdm_settings"):

        st.subheader("OFDM Configuration")

        c1, c2, c3 = st.columns(3)

        with c1:

            modulation = st.selectbox(
                "Modulation",
                ["BPSK", "QPSK", "16-QAM", "64-QAM"],
                index=1
            )

            fft_size = st.selectbox(
                "FFT Size",
                [64, 128, 256, 512],
                index=0
            )

        with c2:

            cp_length = st.selectbox(
                "Cyclic Prefix Length",
                [0, 4, 8, 16, 32],
                index=3
            )

            num_symbols = st.selectbox(
                "OFDM Symbols",
                [20, 50, 100, 200],
                index=2
            )

        with c3:

            channel = st.selectbox(
                "Channel Model",
                ["AWGN", "Multipath"]
            )

            snr = st.slider(
                "SNR (dB)",
                0, 40, 20
            )

        seed = st.number_input(
            "Random Seed",
            0, 999999, 42
        )

        run = st.form_submit_button(
            "Run OFDM Simulation",
            type="primary",
            use_container_width=True
        )

    if run:

        try:

            with st.spinner(
                "Running OFDM transmitter and receiver..."
            ):

                st.session_state["ofdm_result"] = (
                    simulate_ofdm(
                        modulation=modulation,
                        fft_size=fft_size,
                        cp_length=cp_length,
                        num_symbols=num_symbols,
                        snr_db=snr,
                        channel_type=channel,
                        seed=int(seed)
                    )
                )

        except Exception as error:

            st.error(str(error))
            return

    result = st.session_state.get("ofdm_result")

    if result is None:

        st.info(
            "Configure your OFDM system "
            "and run the simulation."
        )

        return

    st.success("OFDM simulation completed")

    st.caption(
        f"{result['modulation']} | "
        f"FFT: {result['fft_size']} | "
        f"CP: {result['cp_length']} | "
        f"{result['channel']} | "
        f"SNR: {result['snr_db']} dB"
    )

    if (
        result["channel"] == "Multipath"
        and result["cp_length"] < 4
    ):

        st.warning(
            "Cyclic prefix is shorter than "
            "the channel delay spread. "
            "Inter-symbol interference may occur."
        )

    # Performance metrics
    st.subheader("Performance Analysis")

    a, b, c, d = st.columns(4)

    a.metric(
        "Bit Error Rate",
        f"{result['ber']:.6f}"
    )

    b.metric(
        "EVM",
        f"{result['evm_percent']:.2f}%"
    )

    c.metric(
        "Mean PAPR",
        f"{result['papr_db']:.2f} dB"
    )

    d.metric(
        "Nominal Efficiency",
        f"{result['spectral_efficiency']:.2f} b/s/Hz"
    )

    e, f, g, h = st.columns(4)

    e.metric(
        "Total Bits",
        f"{result['total_bits']:,}"
    )

    f.metric(
        "Bit Errors",
        result["bit_errors"]
    )

    g.metric(
        "Subcarriers",
        result["fft_size"]
    )

    h.metric(
        "Execution Time",
        f"{result['execution_time']:.3f} s"
    )

    st.divider()

    # OFDM time-domain waveform
    st.subheader("OFDM Time-Domain Signal")

    tx = result["tx_time"]
    rx = result["rx_time"]

    waveform = go.Figure()

    waveform.add_trace(
        go.Scatter(
            x=np.arange(len(tx)),
            y=tx.real,
            name="Transmitted Signal",
            line=dict(color=TEAL)
        )
    )

    waveform.add_trace(
        go.Scatter(
            x=np.arange(len(rx)),
            y=rx.real,
            name="Received Signal",
            line=dict(color=SLATE)
        )
    )

    cp = result["cp_length"]

    if cp > 0:

        waveform.add_vrect(
            x0=0,
            x1=cp,
            fillcolor=TEAL,
            opacity=0.12,
            line_width=0,
            annotation_text="Cyclic Prefix"
        )

    style_figure(
        waveform,
        height=350,
        xaxis_title="Sample Index",
        yaxis_title="Real Amplitude",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )

    st.plotly_chart(
        waveform,
        use_container_width=True
    )

    # Constellation before and after equalization
    st.subheader("Constellation Analysis")

    left, right = st.columns(2)

    plots = [
        (
            left,
            result["rx_symbols"],
            "Before Equalization"
        ),
        (
            right,
            result["equalized"],
            "After Equalization"
        )
    ]

    for column, symbols, title in plots:

        with column:

            points = symbols[:2000]

            ideal = np.unique(
                result["tx_symbols"]
            )

            fig = go.Figure()

            fig.add_trace(
                go.Scattergl(
                    x=points.real,
                    y=points.imag,
                    mode="markers",
                    name="Received",
                    marker=dict(
                        color=SLATE,
                        opacity=0.4,
                        size=5
                    )
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=ideal.real,
                    y=ideal.imag,
                    mode="markers",
                    name="Ideal",
                    marker=dict(
                        color=TEAL,
                        size=11,
                        symbol="x"
                    )
                )
            )

            style_figure(
                fig,
                height=390,
                equal_axes=True,
                title=title,
                xaxis_title="In-phase",
                yaxis_title="Quadrature",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    # Channel frequency response & PAPR distribution
    c_left, c_right = st.columns(2)

    with c_left:
        st.subheader("Channel Frequency Response")

        response = result["channel_response"]

        magnitude = 20 * np.log10(
            np.maximum(np.abs(response), 1e-10)
        )

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=np.arange(len(response)),
                y=magnitude,
                line=dict(color=TEAL),
                name="Channel Gain"
            )
        )

        style_figure(
            fig,
            height=340,
            xaxis_title="Subcarrier Index",
            yaxis_title="Channel Gain (dB)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with c_right:
        st.subheader("PAPR Distribution")

        papr_fig = go.Figure(
            go.Histogram(
                x=result["papr_values"],
                marker_color=TEAL,
                nbinsx=20
            )
        )

        style_figure(
            papr_fig,
            height=340,
            xaxis_title="PAPR (dB)",
            yaxis_title="OFDM Symbol Count"
        )

        st.plotly_chart(
            papr_fig,
            use_container_width=True
        )

    # Downloadable experiment data
    st.subheader("Research Results")

    report = pd.DataFrame([{
        key: value
        for key, value in result.items()
        if not isinstance(value, np.ndarray)
    }])

    st.dataframe(
        report.T.astype(str).rename(columns={0: "Value"}),
        use_container_width=True
    )

    st.download_button(
        "Download OFDM Experiment",
        data=report.to_csv(index=False),
        file_name="Radianics_ofdm.csv",
        mime="text/csv"
    )

    st.caption(
        "Educational uncoded OFDM simulation. "
        "Uses perfect channel knowledge for equalization. "
        "All subcarriers carry data. "
        "Not a complete 3GPP-compliant 5G NR system."
    )
