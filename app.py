import streamlit as st
from pathlib import Path
from importlib import import_module
from importlib.metadata import version
import platform

BASE = Path(__file__).parent
FAVICON = BASE / "assets" / "favicon.png"

st.set_page_config(
    page_title="Radianics | Wireless Research & Engineering",
    page_icon=str(FAVICON) if FAVICON.exists() else None,
    layout="wide",
    initial_sidebar_state="expanded"
)

css = BASE / "assets" / "styles.css"

if css.exists():
    st.markdown(
        f"<style>{css.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True
    )


@st.cache_data
def get_version(package):
    try:
        return version(package)
    except Exception:
        return "Unavailable"


PAGES = {
    "Overview": None,

    "Wireless Link": (
        "views.simulator", "show_simulator"
    ),

    "BER Analysis": (
        "views.ber_lab", "show_ber_lab"
    ),

    "OFDM Laboratory": (
        "views.ofdm_lab", "show_ofdm_lab"
    ),

    "Fault Diagnosis": (
        "views.diagnosis", "show_diagnosis"
    ),

    "Link Adaptation": (
        "views.adaptive", "show_adaptive"
    ),

    "Channel Laboratory": (
        "views.channel_lab", "show_channel_lab"
    ),

    "Research Reports": (
        "views.reports", "show_reports"
    )
}


with st.sidebar:

    logo = BASE / "assets" / "logo.png"

    try:
        from PIL import Image

        with Image.open(logo) as img:
            st.image(img.copy(), width=190)

    except (OSError, ValueError):
        st.markdown("## Radianics")

    st.caption("Wireless Research & Engineering")

    st.divider()

    page = st.radio(
        "Workspace",
        list(PAGES.keys()),
        key="navigation"
    )

    st.divider()

    st.caption("COMPUTING ENVIRONMENT")

    st.markdown("**NVIDIA Sionna PHY**")

    st.caption(
        f"Version {get_version('sionna')} · CPU"
    )

    st.caption("Independent research project")


st.markdown(
    f'<div class="rad-breadcrumb">Workspace &nbsp;/&nbsp; <span>{page}</span></div>',
    unsafe_allow_html=True
)


def show_overview():

    session_items = [
        ("Wireless Link", "link_result"),
        ("BER Analysis", "ber_results"),
        ("OFDM Laboratory", "ofdm_result"),
        ("Fault Diagnosis", "ai_training"),
        ("Link Adaptation", "adaptive_result"),
        ("Channel Laboratory", "channel_result"),
        ("Coverage Planner", "coverage_result"),
    ]
    completed_count = sum(1 for _, k in session_items if k in st.session_state)
    pct = int((completed_count / len(session_items)) * 100)

    h_left, h_right = st.columns([3, 1.2])
    with h_left:
        st.title("Research Overview")
        st.caption(
            "Wireless simulation, signal analysis, and intelligent link optimization powered by NVIDIA Sionna."
        )
    with h_right:
        st.markdown(
            f"""
            <div style="display:flex; justify-content:flex-end; padding-top:0.6rem;">
                <span class="rad-status-pill">
                    <span class="rad-status-dot"></span>
                    Sionna {get_version('sionna')} · CPU · {completed_count}/{len(session_items)} Active
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    link = st.session_state.get("link_result")
    ber = st.session_state.get("ber_results")
    ai = st.session_state.get("ai_training")
    coverage = st.session_state.get("coverage_result")

    a, b, c, d = st.columns(4)

    a.metric(
        "Tested Bits · BER Lab",
        f"{ber['Total Bits'].sum():,}"
        if ber is not None else "—"
    )

    b.metric(
        "Observed Link BER",
        f"{link['ber']:.6f}"
        if link else "—"
    )

    c.metric(
        "AI Model Accuracy",
        f"{ai['metrics']['accuracy'] * 100:.2f}%"
        if ai else "—"
    )

    d.metric(
        "Coverage Radius",
        f"{coverage['coverage_distance_m']:.1f} m"
        if coverage else "—"
    )

    st.divider()

    main_col, side_col = st.columns([2.1, 1])

    with main_col:
        st.subheader("Research Activity")

        if ber is not None:

            import plotly.express as px
            import numpy as np

            data = ber.copy()

            data["Display BER"] = np.where(
                data["BER"] > 0,
                data["BER"],
                1 / data["Total Bits"]
            )

            fig = px.line(
                data,
                x="SNR (dB)",
                y="Display BER",
                color="Modulation",
                log_y=True,
                markers=True,
                color_discrete_map={
                    "BPSK": "#168A9D",
                    "QPSK": "#20272B",
                    "16-QAM": "#C58B2B",
                    "64-QAM": "#B76E55"
                }
            )

            fig.update_layout(
                template="plotly_white",
                height=320,
                margin=dict(l=48, r=20, t=32, b=40),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                font=dict(color="#20272B", size=12),
                xaxis=dict(showgrid=False, zerolinecolor="#DFE4E7"),
                yaxis=dict(gridcolor="#EEF1F3", zerolinecolor="#DFE4E7"),
                yaxis_title="Bit Error Rate (BER)"
            )

            st.plotly_chart(fig, use_container_width=True)

            st.caption(
                "Zero observed BER is displayed at 1/N on the logarithmic axis."
            )

        else:

            with st.container(border=True):

                st.markdown("**No active session experiments yet**")

                st.caption(
                    "Select a laboratory in the sidebar to run a wireless link, BER sweep, OFDM, "
                    "AI fault diagnosis, adaptive modulation, or channel coverage experiment. "
                    "Results are stored for the current Streamlit session."
                )

    with side_col:
        st.subheader("Session Readiness")
        rows_html = ""
        for label, key in session_items:
            is_done = key in st.session_state
            badge = '<span class="rad-badge-done">● Ready</span>' if is_done else '<span class="rad-badge-idle">○ Pending</span>'
            rows_html += f'<div class="rad-session-row"><span class="rad-session-name">{label}</span>{badge}</div>'

        st.markdown(
            f"""
            <div class="rad-panel">
                <div class="rad-panel-title">
                    <span>Experiment Coverage</span>
                    <span style="color:#687078; font-weight:500;">{pct}%</span>
                </div>
                <div class="rad-progress-track">
                    <div class="rad-progress-fill" style="width:{pct}%;"></div>
                </div>
                {rows_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Available Laboratories")

    modules = [
        ("Wireless Link", "PHY", "End-to-end BPSK, QPSK, 16-QAM, and 64-QAM simulation over AWGN."),
        ("BER Analysis", "SWEEP", "Multi-modulation SNR sweeps with theoretical BPSK/QPSK reference curves."),
        ("OFDM Laboratory", "OFDM", "IFFT/FFT multicarrier chain with cyclic prefix, multipath, and equalization."),
        ("Fault Diagnosis", "ML", "Random Forest classifier trained on synthetic Sionna signal impairments."),
        ("Link Adaptation", "ADAPT", "Target-BER modulation optimizer and dynamic fading network simulation."),
        ("Channel Laboratory", "CHANNEL", "AWGN/Rayleigh/Rician fading analysis and analytical link-budget coverage."),
        ("Research Reports", "EXPORT", "Self-contained, print-friendly HTML research report generation.")
    ]

    left_col, right_col = st.columns(2)

    for idx, (name, badge, description) in enumerate(modules):
        target_col = left_col if idx % 2 == 0 else right_col
        with target_col:
            st.markdown(
                f"""
                <div class="rad-lab-card">
                    <div class="rad-lab-header">
                        <span class="rad-lab-title">{name}</span>
                        <span class="rad-lab-badge">{badge}</span>
                    </div>
                    <div class="rad-lab-desc">{description}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    with st.expander("Computing Environment"):

        st.json({
            "Operating system": platform.system(),
            "Python": platform.python_version(),
            "Sionna": get_version("sionna"),
            "PyTorch": get_version("torch"),
            "Execution mode": "CPU"
        })


if page == "Overview":

    show_overview()

else:

    module_name, function_name = PAGES[page]

    try:

        module = import_module(module_name)

        render = getattr(module, function_name)

        render()

    except Exception as error:

        st.error(f"Unable to load module: {error}")
        st.exception(error)
