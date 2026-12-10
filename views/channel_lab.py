
import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from engine.channels import (
    simulate_channel,
    calculate_coverage
)
from views import TEAL, CHARCOAL, TERRACOTTA, SLATE, style_figure


def show_channel_lab():

    st.title("Wireless Channel Laboratory")

    st.caption(
        "NVIDIA Sionna PHY | Fading Models | "
        "Wireless Propagation and Coverage"
    )

    st.divider()

    fading_tab, coverage_tab = st.tabs([
        "Channel and Fading Analysis",
        "Wireless Coverage Planner"
    ])

    with fading_tab:

        st.subheader("Channel Configuration")

        with st.form("channel_config"):

            a, b = st.columns(2)

            with a:

                modulation = st.selectbox(
                    "Modulation",
                    [
                        "BPSK", "QPSK",
                        "16-QAM", "64-QAM"
                    ],
                    index=1
                )

                channel = st.selectbox(
                    "Channel Model",
                    ["AWGN", "Rayleigh", "Rician"],
                    index=1
                )

            with b:

                snr = st.slider(
                    "Average SNR (dB)",
                    0, 35, 15
                )

                k_factor = st.slider(
                    "Rician K-factor (dB)",
                    -10, 20, 6
                )

            st.caption(
                "K-factor applies only "
                "to the Rician channel."
            )

            run = st.form_submit_button(
                "Run Channel Simulation",
                type="primary",
                use_container_width=True
            )

        if run:

            with st.spinner(
                "Simulating wireless channel..."
            ):

                st.session_state[
                    "channel_result"
                ] = simulate_channel(
                    modulation=modulation,
                    channel_type=channel,
                    snr_db=snr,
                    k_factor_db=k_factor
                )

        result = st.session_state.get(
            "channel_result"
        )

        if result is not None:

            st.success(
                "Wireless channel simulation completed"
            )

            st.caption(
                f"{result['channel']} | "
                f"{result['modulation']} | "
                f"SNR: {result['snr_db']} dB"
            )

            a, b, c, d = st.columns(4)

            a.metric(
                "BER",
                f"{result['ber']:.6f}"
            )

            b.metric(
                "EVM",
                f"{result['evm_percent']:.2f}%"
            )

            c.metric(
                "Bit Errors",
                result["bit_errors"]
            )

            d.metric(
                "Mean Channel Gain",
                f"{result['mean_channel_gain']:.3f}"
            )

            st.subheader(
                "Channel Equalization"
            )

            left, right = st.columns(2)

            ideal = np.unique(result["tx"])

            plots = [
                (
                    left,
                    result["rx"],
                    "Before Equalization"
                ),
                (
                    right,
                    result["equalized"],
                    "After Equalization"
                )
            ]

            for col, data, title in plots:

                with col:

                    points = data[:2000]

                    fig = go.Figure()

                    fig.add_trace(
                        go.Scattergl(
                            x=points.real,
                            y=points.imag,
                            mode="markers",
                            name="Received",
                            marker=dict(
                                color=SLATE,
                                size=5,
                                opacity=0.4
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
                                size=12,
                                symbol="x"
                            )
                        )
                    )

                    style_figure(
                        fig,
                        height=400,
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

            g_left, g_right = st.columns(2)

            with g_left:
                st.subheader("Channel Gain Variation")

                gain = result["channel_gain"]

                gain_db = 10 * np.log10(
                    np.maximum(gain, 1e-12)
                )

                fig = go.Figure(
                    go.Scatter(
                        y=gain_db[:300],
                        line_color=TEAL
                    )
                )

                style_figure(
                    fig,
                    height=340,
                    xaxis_title="Symbol Index",
                    yaxis_title="Channel Gain (dB)"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            with g_right:
                st.subheader("Instantaneous SNR Distribution")

                snr_values = 10 * np.log10(
                    np.maximum(
                        result["instantaneous_snr"],
                        1e-12
                    )
                )

                fig = go.Figure(
                    go.Histogram(
                        x=snr_values,
                        nbinsx=40,
                        marker_color=TEAL
                    )
                )

                style_figure(
                    fig,
                    height=340,
                    xaxis_title="Instantaneous SNR (dB)",
                    yaxis_title="Count"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.caption(
                "Independent flat fading per symbol, "
                "with perfect channel knowledge. "
                "Not a time-correlated mobility model."
            )

    with coverage_tab:

        st.subheader(
            "Wireless Link Budget Calculator"
        )

        with st.form("coverage_settings"):

            a, b, c = st.columns(3)

            with a:

                frequency = st.selectbox(
                    "Carrier Frequency (GHz)",
                    [0.7, 2.4, 3.5, 6, 28, 39, 100],
                    index=2
                )

                tx_power = st.slider(
                    "Transmit Power (dBm)",
                    0, 46, 30
                )

                tx_gain = st.slider(
                    "Transmit Antenna Gain (dBi)",
                    0, 30, 5
                )

            with b:

                bandwidth = st.selectbox(
                    "Bandwidth (MHz)",
                    [5, 10, 20, 50, 100, 200],
                    index=2
                )

                noise_figure = st.slider(
                    "Noise Figure (dB)",
                    0, 15, 7
                )

                rx_gain = st.slider(
                    "Receive Antenna Gain (dBi)",
                    0, 20, 0
                )

            with c:

                exponent = st.slider(
                    "Path Loss Exponent",
                    2.0, 5.0, 3.0, 0.1
                )

                distance = st.slider(
                    "Maximum Distance (m)",
                    100, 5000, 1000, 100
                )

                target_snr = st.slider(
                    "Minimum Required SNR (dB)",
                    0, 30, 10
                )

            run_coverage = st.form_submit_button(
                "Calculate Wireless Coverage",
                type="primary",
                use_container_width=True
            )

        if run_coverage:

            st.session_state[
                "coverage_result"
            ] = calculate_coverage(
                frequency_ghz=frequency,
                tx_power_dbm=tx_power,
                tx_gain_dbi=tx_gain,
                rx_gain_dbi=rx_gain,
                bandwidth_mhz=bandwidth,
                noise_figure_db=noise_figure,
                path_loss_exponent=exponent,
                max_distance_m=distance,
                minimum_snr_db=target_snr
            )

        result = st.session_state.get(
            "coverage_result"
        )

        if result is None:

            st.info(
                "Configure the wireless link "
                "and calculate coverage."
            )

            return

        df = result["table"]

        st.subheader("Coverage Estimation")

        a, b, c = st.columns(3)

        a.metric(
            "Estimated Coverage Radius",
            f"{result['coverage_distance_m']:.1f} m"
        )

        b.metric(
            "Receiver Noise Floor",
            f"{result['noise_floor_dbm']:.2f} dBm"
        )

        c.metric(
            "Carrier Frequency",
            f"{result['frequency_ghz']} GHz"
        )

        if result["coverage_distance_m"] > (
            df["Distance (m)"].max()
        ):

            st.info(
                "Estimated coverage extends "
                "beyond the plotted distance."
            )

        p_left, p_right = st.columns(2)

        with p_left:
            st.subheader("Received Signal Power vs Distance")

            fig = px.line(
                df,
                x="Distance (m)",
                y="Received Power (dBm)"
            )

            fig.update_traces(
                line_color=TEAL
            )

            style_figure(fig, height=360)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with p_right:
            st.subheader("SNR vs Distance")

            fig = px.line(
                df,
                x="Distance (m)",
                y="SNR (dB)"
            )

            fig.update_traces(
                line_color=CHARCOAL
            )

            fig.add_hline(
                y=result["minimum_snr_db"],
                line_dash="dash",
                line_color=TERRACOTTA,
                annotation_text="Required SNR"
            )

            style_figure(fig, height=360)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # Idealized circular coverage visualization
        st.subheader("Coverage Footprint")

        radius = result["coverage_distance_m"]

        angle = np.linspace(
            0, 2*np.pi, 200
        )

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=radius * np.cos(angle),
                y=radius * np.sin(angle),
                fill="toself",
                fillcolor="rgba(22, 138, 157, 0.14)",
                line_color=TEAL,
                name="Estimated Coverage"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=[0],
                y=[0],
                mode="markers+text",
                text=["Base Station"],
                textposition="top center",
                marker=dict(
                    color=CHARCOAL,
                    size=12
                ),
                name="Transmitter"
            )
        )

        style_figure(
            fig,
            height=440,
            equal_axes=True,
            xaxis_title="East-West Distance (m)",
            yaxis_title="North-South Distance (m)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Coverage Dataset")

        st.dataframe(
            df,
            hide_index=True,
            use_container_width=True
        )

        st.download_button(
            "Download Coverage Analysis",
            data=df.to_csv(index=False),
            file_name="Radianics_coverage.csv",
            mime="text/csv"
        )

        st.caption(
            "Analytical log-distance propagation model "
            "using NumPy. Assumes uniform surroundings "
            "and a thermal noise density of -174 dBm/Hz. "
            "Excludes buildings, terrain, interference, "
            "weather and atmospheric absorption. "
            "Not an actual geographic coverage prediction."
        )
