
import streamlit as st

from engine.report_generator import generate_report


EXPERIMENTS = {
    "Wireless Link Simulation": "link_result",

    "BER Comparison": "ber_results",

    "OFDM Research": "ofdm_result",

    "AI Fault Diagnosis": "ai_training",

    "Adaptive Modulation": "adaptive_result",

    "Dynamic Network Simulation": "dynamic_result",

    "Wireless Channel Analysis": "channel_result",

    "Coverage Estimation": "coverage_result"
}


def show_reports():

    st.title("Research Report Studio")

    st.caption(
        "Generate professional wireless "
        "engineering experiment reports"
    )

    st.divider()

    available = {
        name: key
        for name, key in EXPERIMENTS.items()
        if key in st.session_state
    }

    a, b = st.columns(2)

    a.metric(
        "Available Experiments",
        len(available)
    )

    b.metric(
        "Supported Report Sections",
        len(EXPERIMENTS)
    )

    st.subheader("Experiment Availability")

    for name, key in EXPERIMENTS.items():

        left, right = st.columns([3, 1])

        left.write(name)

        if key in st.session_state:

            right.success("Available")

        else:

            right.caption("Not executed")

    if not available:

        st.warning(
            "Run at least one simulation "
            "before generating a report."
        )

        return

    st.divider()

    with st.form("report_settings"):

        st.subheader("Report Configuration")

        title = st.text_input(
            "Report Title",
            value=(
                "Radianics - Wireless "
                "Communication Research Report"
            )
        )

        author = st.text_input(
            "Researcher Name",
            placeholder="Enter your full name"
        )

        selected = st.multiselect(
            "Include Experiment Sections",
            options=list(available.keys()),
            default=list(available.keys())
        )

        notes = st.text_area(
            "Research Observations",
            placeholder=(
                "Describe your findings, "
                "comparisons and conclusions."
            ),
            height=160
        )

        generate = st.form_submit_button(
            "Generate Research Report",
            type="primary",
            use_container_width=True
        )

    if generate:

        if not author.strip():

            st.warning(
                "Enter your researcher name."
            )

            return

        if not selected:

            st.warning(
                "Select at least one experiment."
            )

            return

        experiments = {
            available[name]:
                st.session_state[available[name]]
            for name in selected
        }

        report = generate_report(
            title=title,
            author=author,
            experiments=experiments,
            notes=notes
        )

        st.session_state[
            "generated_report"
        ] = report

    report = st.session_state.get(
        "generated_report"
    )

    if report:

        st.success(
            "Research report generated successfully"
        )

        st.download_button(
            "Download HTML Research Report",
            data=report.encode("utf-8"),
            file_name="Radianics_Research_Report.html",
            mime="text/html",
            type="primary",
            use_container_width=True
        )

        st.info(
            "Open the downloaded HTML file "
            "in your browser. To save it as a PDF, "
            "press Ctrl + P and select Save as PDF."
        )

        st.caption(
            "The report contains results from "
            "the selected experiments, not "
            "predefined sample values."
        )

    st.divider()

    st.caption(
        "Experiment results are stored in the "
        "current Streamlit session. Restarting "
        "the application or resetting the session "
        "may clear these results."
    )
