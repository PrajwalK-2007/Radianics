
import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px

from scipy.special import erfc
from engine.sionna_backend import simulate_link
from views import MODULATION_COLORS, TEAL, CHARCOAL, style_figure


def show_ber_lab():

    st.title("BER Comparison Laboratory")

    st.caption(
        "Modulation performance analysis using "
        "NVIDIA Sionna PHY"
    )

    st.divider()

    with st.form("ber_configuration"):

        st.subheader("Experiment Configuration")

        modulations = st.multiselect(
            "Select modulation techniques",
            ["BPSK", "QPSK", "16-QAM", "64-QAM"],
            default=[
                "BPSK", "QPSK",
                "16-QAM", "64-QAM"
            ]
        )

        c1, c2 = st.columns(2)

        with c1:
            snr_range = st.slider(
                "SNR range (dB)",
                0, 30, (0, 24)
            )

        with c2:
            snr_step = st.selectbox(
                "SNR step size",
                [1, 2, 3, 5],
                index=2
            )

        num_bits = st.select_slider(
            "Bits per simulation",
            options=[6000, 12000, 24000, 60000],
            value=12000
        )

        run = st.form_submit_button(
            "Run BER Comparison",
            type="primary",
            use_container_width=True
        )

    if run:

        if not modulations:
            st.warning(
                "Select at least one modulation."
            )
            return

        snr_values = list(range(
            snr_range[0],
            snr_range[1] + 1,
            snr_step
        ))

        results = []

        total = len(modulations) * len(snr_values)

        progress = st.progress(0)
        status = st.empty()

        completed = 0

        for modulation in modulations:

            for snr in snr_values:

                status.write(
                    f"Testing {modulation} "
                    f"at {snr} dB..."
                )

                result = simulate_link(
                    modulation=modulation,
                    snr_db=snr,
                    num_bits=num_bits,
                    seed=42 + completed
                )

                results.append({
                    "Modulation": modulation,
                    "SNR (dB)": snr,
                    "BER": result["ber"],
                    "Bit Errors": result["bit_errors"],
                    "Total Bits": result["total_bits"],
                    "EVM (%)": result["evm_percent"],
                    "Execution Time (s)":
                        result["execution_time"]
                })

                completed += 1

                progress.progress(
                    completed / total
                )

        st.session_state["ber_results"] = (
            pd.DataFrame(results)
        )

        status.success(
            f"Completed {total} NVIDIA simulations"
        )

    df = st.session_state.get("ber_results")

    if df is None:
        st.info(
            "Configure and run an experiment "
            "to compare modulation techniques."
        )
        return

    st.subheader("Experiment Summary")

    a, b, c = st.columns(3)

    a.metric(
        "Simulations",
        len(df)
    )

    b.metric(
        "Total Tested Bits",
        f"{df['Total Bits'].sum():,}"
    )

    c.metric(
        "Simulation Time",
        f"{df['Execution Time (s)'].sum():.2f} s"
    )

    # Zero BER cannot be plotted directly
    # on a logarithmic axis.
    plot_df = df.copy()

    plot_df["Plot BER"] = np.where(
        plot_df["BER"] > 0,
        plot_df["BER"],
        1 / plot_df["Total Bits"]
    )

    plot_df["Observation"] = np.where(
        plot_df["BER"] == 0,
        "Zero observed errors (display floor)",
        "Measured BER"
    )

    st.subheader("BER Performance Curves")

    fig = px.line(
        plot_df,
        x="SNR (dB)",
        y="Plot BER",
        color="Modulation",
        markers=True,
        log_y=True,
        hover_data=[
            "BER", "Bit Errors",
            "Total Bits", "Observation"
        ],
        color_discrete_map=MODULATION_COLORS
    )

    style_figure(
        fig,
        height=460,
        yaxis_title="Bit Error Rate (BER)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Zero-error observations are displayed "
        "at 1/N for logarithmic visualization. "
        "This is a plotting convention, not "
        "the measured BER or a confidence bound."
    )

    # Theoretical reference curves
    st.subheader("Theoretical Reference")

    theory = []

    theoretical_snr = np.linspace(
        df["SNR (dB)"].min(),
        df["SNR (dB)"].max(),
        150
    )

    linear_snr = 10 ** (
        theoretical_snr / 10
    )

    for modulation in ["BPSK", "QPSK"]:

        if modulation == "BPSK":
            theoretical_ber = (
                0.5 * erfc(
                    np.sqrt(linear_snr)
                )
            )
        else:
            theoretical_ber = (
                0.5 * erfc(
                    np.sqrt(linear_snr / 2)
                )
            )

        for snr, ber in zip(
            theoretical_snr,
            theoretical_ber
        ):
            theory.append({
                "Modulation": modulation,
                "SNR (dB)": snr,
                "Theoretical BER": ber
            })

    theory_df = pd.DataFrame(theory)

    theory_df = theory_df[
        theory_df["Theoretical BER"] > 1e-12
    ]

    theory_fig = px.line(
        theory_df,
        x="SNR (dB)",
        y="Theoretical BER",
        color="Modulation",
        log_y=True,
        color_discrete_map={
            "BPSK": TEAL,
            "QPSK": CHARCOAL
        }
    )

    style_figure(
        theory_fig,
        height=350,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )

    st.plotly_chart(
        theory_fig,
        use_container_width=True
    )

    st.caption(
        "Analytical uncoded BPSK and QPSK "
        "performance in an AWGN channel. "
        "SNR represents Es/N0."
    )

    # EVM analysis
    st.subheader("Error Vector Magnitude")

    evm_fig = px.line(
        df,
        x="SNR (dB)",
        y="EVM (%)",
        color="Modulation",
        markers=True,
        color_discrete_map=MODULATION_COLORS
    )

    style_figure(
        evm_fig,
        height=350,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )

    st.plotly_chart(
        evm_fig,
        use_container_width=True
    )

    st.subheader("Complete Experiment Data")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download BER Research Dataset",
        data=df.to_csv(index=False),
        file_name="Radianics_ber_results.csv",
        mime="text/csv"
    )

    st.info(
        "Higher modulation orders carry more "
        "bits per symbol but generally require "
        "better signal quality."
    )
