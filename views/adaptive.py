
import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from engine.adaptive_modulation import (
    evaluate_modulations,
    simulate_adaptive_network
)
from views import TEAL, CHARCOAL, AMBER, TERRACOTTA, SLATE, MODULATION_COLORS, style_figure


def show_adaptive():

    st.title("Adaptive Modulation Intelligence")

    st.caption(
        "NVIDIA Sionna PHY | "
        "Intelligent Link Adaptation"
    )

    st.divider()

    single_tab, network_tab = st.tabs([
        "Modulation Optimizer",
        "Dynamic Network Simulation"
    ])

    with single_tab:

        st.subheader("Channel Configuration")

        with st.form("adaptive_settings"):

            a, b = st.columns(2)

            with a:

                snr = st.slider(
                    "Channel SNR (dB)",
                    0, 35, 15
                )

            with b:

                target = st.selectbox(
                    "Target BER",
                    [0.01, 0.001, 0.0001],
                    index=1
                )

            bits = st.select_slider(
                "Bits per simulation",
                options=[
                    12000, 24000, 60000
                ],
                value=12000
            )

            run = st.form_submit_button(
                "Optimize Modulation",
                type="primary",
                use_container_width=True
            )

        if run:

            with st.spinner(
                "Evaluating modulation schemes..."
            ):

                st.session_state[
                    "adaptive_result"
                ] = evaluate_modulations(
                    snr_db=snr,
                    target_ber=target,
                    num_bits=bits
                )

        result = st.session_state.get(
            "adaptive_result"
        )

        if result is not None:

            selected = result["selected"]

            st.caption(
                f"Experiment SNR: "
                f"{result['table']['SNR (dB)'].iloc[0]} dB"
                f" | Target BER: {result['target_ber']}"
            )

            if selected is None:

                st.error(
                    "No modulation meets "
                    "the target BER. Link outage."
                )

            else:

                st.success(
                    "Optimal modulation identified"
                )

                a, b, c = st.columns(3)

                a.metric(
                    "Recommended Modulation",
                    selected["Modulation"]
                )

                b.metric(
                    "Measured BER",
                    f"{selected['BER']:.6f}"
                )

                c.metric(
                    "Effective Rate",
                    f"{selected['Effective Rate']:.3f}"
                    " bits/symbol"
                )

            df = result["table"]

            st.subheader(
                "Modulation Performance"
            )

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

            fig = px.bar(
                df,
                x="Modulation",
                y="Effective Rate",
                color="Target Met",
                color_discrete_map={
                    True: TEAL,
                    False: TERRACOTTA
                },
                text_auto=".2f"
            )

            style_figure(
                fig,
                height=380,
                yaxis_title="Effective bits/symbol",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.info(
                "The optimizer selects the highest "
                "modulation order that meets "
                "the measured BER target."
            )

            st.download_button(
                "Download Optimization Results",
                data=df.to_csv(index=False),
                file_name="Radianics_adaptive_optimizer.csv",
                mime="text/csv"
            )

    with network_tab:

        st.subheader(
            "Changing Wireless Channel"
        )

        st.write(
            "Compare adaptive modulation with "
            "a fixed modulation technique."
        )

        with st.form("dynamic_settings"):

            a, b = st.columns(2)

            with a:

                average_snr = st.slider(
                    "Average SNR (dB)",
                    0, 30, 15
                )

                variation = st.slider(
                    "Channel Variation (dB)",
                    0, 15, 8
                )

                intervals = st.selectbox(
                    "Simulation Intervals",
                    [20, 40, 60],
                    index=1
                )

            with b:

                fixed = st.selectbox(
                    "Fixed Modulation",
                    [
                        "BPSK",
                        "QPSK",
                        "16-QAM",
                        "64-QAM"
                    ],
                    index=1
                )

                target = st.selectbox(
                    "Network Target BER",
                    [0.01, 0.001, 0.0001],
                    index=1
                )

            run_network = st.form_submit_button(
                "Run Dynamic Network Simulation",
                type="primary",
                use_container_width=True
            )

        if run_network:

            progress = st.progress(0)

            with st.spinner(
                "Running adaptive link simulations..."
            ):

                st.session_state[
                    "dynamic_result"
                ] = simulate_adaptive_network(
                    num_intervals=intervals,
                    average_snr=average_snr,
                    variation=variation,
                    target_ber=target,
                    fixed_modulation=fixed,
                    progress_callback=progress.progress
                )

            st.session_state[
                "dynamic_target"
            ] = target

            st.success(
                "Dynamic simulation completed"
            )

        df = st.session_state.get(
            "dynamic_result"
        )

        if df is None:

            return

        adaptive_rate = df[
            "Adaptive Rate"
        ].mean()

        fixed_rate = df[
            "Fixed Rate"
        ].mean()

        gain = (
            (adaptive_rate - fixed_rate)
            / max(fixed_rate, 1e-12)
        ) * 100

        availability = (
            df["Adaptive Status"]
            == "Connected"
        ).mean() * 100

        fixed_compliance = df[
            "Fixed Target Met"
        ].mean() * 100

        st.subheader("Network Performance")

        a, b, c, d = st.columns(4)

        a.metric(
            "Adaptive Rate",
            f"{adaptive_rate:.2f} b/sym"
        )

        b.metric(
            "Fixed Rate",
            f"{fixed_rate:.2f} b/sym"
        )

        c.metric(
            "Relative Rate Change",
            f"{gain:+.1f}%"
        )

        d.metric(
            "Adaptive Availability",
            f"{availability:.1f}%"
        )

        st.metric(
            "Fixed Link Target Compliance",
            f"{fixed_compliance:.1f}%"
        )

        # Changing SNR
        st.subheader("Channel SNR Over Time")

        fig = px.line(
            df,
            x="Interval",
            y="SNR (dB)",
            markers=True
        )

        fig.update_traces(
            line_color=SLATE
        )

        style_figure(fig, height=330)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # Selected modulation
        st.subheader("Modulation Switching")

        modulation_levels = {
            "Outage": 0,
            "BPSK": 1,
            "QPSK": 2,
            "16-QAM": 4,
            "64-QAM": 6
        }

        levels = df[
            "Adaptive Modulation"
        ].map(modulation_levels)

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=df["Interval"],
                y=levels,
                mode="lines+markers",
                line=dict(
                    color=TEAL,
                    shape="hv"
                ),
                name="Selected Modulation"
            )
        )

        style_figure(
            fig,
            height=350,
            xaxis_title="Interval"
        )
        fig.update_yaxes(
            tickvals=[0, 1, 2, 4, 6],
            ticktext=[
                "Outage", "BPSK",
                "QPSK", "16-QAM",
                "64-QAM"
            ]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # Rate comparison
        st.subheader(
            "Adaptive vs Fixed Modulation"
        )

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=df["Interval"],
                y=df["Adaptive Rate"],
                name="Adaptive",
                line_color=TEAL
            )
        )

        fig.add_trace(
            go.Scatter(
                x=df["Interval"],
                y=df["Fixed Rate"],
                name="Fixed",
                line_color=SLATE
            )
        )

        style_figure(
            fig,
            height=380,
            xaxis_title="Interval",
            yaxis_title="Effective bits/symbol",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # Modulation distribution
        st.subheader(
            "Modulation Utilization"
        )

        distribution = df[
            "Adaptive Modulation"
        ].value_counts().reset_index()

        distribution.columns = [
            "Modulation", "Intervals"
        ]

        util_colors = {
            **MODULATION_COLORS,
            "Outage": SLATE,
        }

        fig = px.pie(
            distribution,
            names="Modulation",
            values="Intervals",
            hole=0.55,
            color="Modulation",
            color_discrete_map=util_colors
        )

        style_figure(fig, height=350)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader(
            "Complete Simulation Data"
        )

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Adaptive Network Dataset",
            data=df.to_csv(index=False),
            file_name="Radianics_adaptive_network.csv",
            mime="text/csv"
        )

        st.caption(
            "Simulation-based link adaptation "
            "with perfect knowledge of candidate "
            "modulation performance. "
            "Effective rate is a bit-level proxy, "
            "not actual network throughput. "
            "Coding, signaling overhead and "
            "feedback delays are excluded."
        )
