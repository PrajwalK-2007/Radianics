
import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from intelligence.dataset_generator import (
    FAULTS,
    generate_signal,
    extract_features
)

from intelligence.fault_classifier import (
    train_model,
    diagnose_signal
)
from views import TEAL, SLATE, style_figure


RECOMMENDATIONS = {
    "Normal":
        "No simulated impairment detected. "
        "Continue monitoring signal quality.",

    "Low SNR":
        "Investigate noise levels and link budget. "
        "Consider more robust modulation.",

    "Interference":
        "Investigate interfering frequencies "
        "and channel allocation.",

    "Deep Fading":
        "Consider antenna diversity, "
        "beamforming or improved coverage.",

    "Frequency Offset":
        "Investigate frequency synchronization "
        "and oscillator correction.",

    "Multipath":
        "Consider channel equalization "
        "and suitable cyclic prefix length."
}


def show_diagnosis():

    st.title("AI Wireless Fault Diagnosis")

    st.caption(
        "NVIDIA Sionna PHY | Machine Learning | "
        "Intelligent Wireless Analysis"
    )

    st.divider()

    st.subheader("Model Training")

    st.write(
        "Train a Random Forest model using "
        "locally generated wireless signals."
    )

    samples = st.select_slider(
        "Training samples per condition",
        options=[50, 100, 200],
        value=100
    )

    a, b = st.columns(2)

    a.metric(
        "Training Samples",
        samples * len(FAULTS)
    )

    b.metric(
        "Fault Categories",
        len(FAULTS)
    )

    if st.button(
        "Generate Dataset and Train AI",
        type="primary",
        use_container_width=True
    ):

        progress = st.progress(0)

        try:

            with st.spinner(
                "Generating signals and training model..."
            ):

                result = train_model(
                    samples_per_class=samples,
                    progress_callback=progress.progress
                )

                st.session_state[
                    "ai_training"
                ] = result

            st.session_state.pop(
                "diagnosis_result", None
            )

            st.success(
                "AI model trained and evaluated"
            )

        except Exception as error:

            st.error(str(error))
            return

    result = st.session_state.get(
        "ai_training"
    )

    if result is None:

        st.info(
            "Train the AI model to unlock "
            "network diagnosis."
        )

        return

    metrics = result["metrics"]

    st.subheader("Model Performance")

    a, b, c, d = st.columns(4)

    a.metric(
        "Accuracy",
        f"{metrics['accuracy']*100:.2f}%"
    )

    b.metric(
        "Precision",
        f"{metrics['precision']*100:.2f}%"
    )

    c.metric(
        "Recall",
        f"{metrics['recall']*100:.2f}%"
    )

    d.metric(
        "F1 Score",
        f"{metrics['f1']:.4f}"
    )

    st.caption(
        f"Training: {metrics['training_samples']} "
        f"| Testing: {metrics['testing_samples']} "
        f"| Time: {metrics['execution_time']:.2f}s"
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Confusion Matrix")

        fig = px.imshow(
            result["matrix"],
            x=FAULTS,
            y=FAULTS,
            text_auto=True,
            color_continuous_scale=[[0, "#F5F6F7"], [1, TEAL]],
            labels={
                "x": "Predicted condition",
                "y": "Actual condition"
            }
        )

        style_figure(fig, height=430)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.subheader("Feature Importance")

        fig = px.bar(
            result["importance"],
            x="Importance",
            y="Feature",
            orientation="h"
        )

        fig.update_traces(
            marker_color=TEAL
        )

        style_figure(fig, height=430)
        fig.update_yaxes(autorange="reversed")

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    st.header("Intelligent Fault Detection")

    st.write(
        "Generate a new wireless signal and "
        "let the trained AI identify its condition."
    )

    with st.form("fault_test"):

        condition = st.selectbox(
            "Simulated test condition",
            FAULTS
        )

        seed = st.number_input(
            "Independent test seed",
            min_value=200000,
            max_value=999999,
            value=200042
        )

        diagnose = st.form_submit_button(
            "Analyze Wireless Signal",
            type="primary",
            use_container_width=True
        )

    if diagnose:

        tx, rx = generate_signal(
            condition,
            int(seed)
        )

        features = extract_features(
            tx, rx
        )

        prediction = diagnose_signal(
            result["model"],
            features
        )

        st.session_state[
            "diagnosis_result"
        ] = {
            "actual": condition,
            "prediction": prediction,
            "features": features,
            "tx": tx,
            "rx": rx
        }

    diagnosis = st.session_state.get(
        "diagnosis_result"
    )

    if diagnosis:

        prediction = diagnosis["prediction"]

        detected = prediction["prediction"]

        a, b, c = st.columns(3)

        a.metric(
            "Actual Condition",
            diagnosis["actual"]
        )

        b.metric(
            "AI Prediction",
            detected
        )

        c.metric(
            "Model Confidence",
            f"{prediction['confidence']*100:.1f}%"
        )

        if detected == diagnosis["actual"]:

            st.success(
                "AI correctly identified "
                "the simulated condition."
            )

        else:

            st.warning(
                "The model misclassified "
                "this experiment."
            )

        st.info(
            RECOMMENDATIONS[detected]
        )

        st.subheader(
            "Received Signal Constellation"
        )

        tx = diagnosis["tx"]
        rx = diagnosis["rx"]

        ideal = np.unique(tx)

        fig = go.Figure()

        fig.add_trace(
            go.Scattergl(
                x=rx.real,
                y=rx.imag,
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
                    size=12,
                    symbol="x"
                )
            )
        )

        style_figure(
            fig,
            height=420,
            equal_axes=True,
            xaxis_title="In-phase",
            yaxis_title="Quadrature",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Class Probabilities")

        probabilities = pd.DataFrame({
            "Condition": list(
                prediction["probabilities"].keys()
            ),

            "Probability": list(
                prediction["probabilities"].values()
            )
        })

        fig = px.bar(
            probabilities,
            x="Condition",
            y="Probability"
        )

        fig.update_traces(
            marker_color=TEAL
        )

        style_figure(
            fig,
            height=350,
            yaxis_tickformat=".0%"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        with st.expander(
            "Extracted Signal Features"
        ):

            st.json(diagnosis["features"])

    st.divider()

    st.subheader("Research Dataset")

    with st.expander(
        "View Classification Report"
    ):

        st.dataframe(
            result["report"],
            use_container_width=True
        )

    st.download_button(
        "Download Training Dataset",
        data=result["train_data"].to_csv(
            index=False
        ),
        file_name="Radianics_ai_training.csv",
        mime="text/csv"
    )

    st.download_button(
        "Download Independent Test Dataset",
        data=result["test_data"].to_csv(
            index=False
        ),
        file_name="Radianics_ai_testing.csv",
        mime="text/csv"
    )

    st.caption(
        "Research prototype trained on synthetic "
        "QPSK wireless signals. Feature extraction "
        "requires known transmitted reference symbols. "
        "Confidence is an uncalibrated model estimate. "
        "Not validated on live cellular networks."
    )
