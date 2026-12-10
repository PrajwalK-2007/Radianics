
import html
import platform
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import sionna
import plotly.express as px


def scalar_table(result):

    return pd.DataFrame([
        {
            "Parameter": key,
            "Value": value
        }
        for key, value in result.items()
        if isinstance(
            value,
            (str, int, float, bool, np.number)
        )
    ])


def generate_report(
    title,
    author,
    experiments,
    notes=""
):

    sections = []

    def add_section(name, content):

        sections.append(
            f"<section>"
            f"<h2>{html.escape(name)}</h2>"
            f"{content}"
            f"</section>"
        )

    def table_html(df):

        return df.to_html(
            index=False,
            escape=True,
            border=0,
            float_format=lambda x: f"{x:.6g}"
        )

    # Wireless link simulation
    if "link_result" in experiments:

        result = experiments["link_result"]

        add_section(
            "Wireless Link Simulation",
            table_html(scalar_table(result))
        )

    # BER performance comparison
    if "ber_results" in experiments:

        df = experiments["ber_results"].copy()

        df["Display BER"] = np.where(
            df["BER"] > 0,
            df["BER"],
            1 / df["Total Bits"]
        )

        fig = px.line(
            df,
            x="SNR (dB)",
            y="Display BER",
            color="Modulation",
            markers=True,
            log_y=True,
            title="BER Performance Comparison",
            color_discrete_map={
                "BPSK": "#168A9D",
                "QPSK": "#20272B",
                "16-QAM": "#C58B2B",
                "64-QAM": "#B76E55"
            }
        )

        fig.update_layout(
            template="plotly_white",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(color="#20272B", size=12),
            yaxis_title="Bit Error Rate (BER)"
        )

        content = fig.to_html(
            full_html=False,
            include_plotlyjs=True
        )

        content += (
            "<p>Zero observed errors are "
            "displayed at 1/N on the logarithmic "
            "axis. This is a display convention.</p>"
        )

        content += table_html(
            experiments["ber_results"]
        )

        add_section(
            "BER Comparison Laboratory",
            content
        )

    # OFDM experiments
    if "ofdm_result" in experiments:

        result = experiments["ofdm_result"]

        add_section(
            "OFDM Research Laboratory",
            table_html(scalar_table(result))
        )

    # Machine learning performance
    if "ai_training" in experiments:

        result = experiments["ai_training"]

        content = table_html(
            scalar_table(result["metrics"])
        )

        content += "<h3>Feature Importance</h3>"

        content += table_html(
            result["importance"]
        )

        content += "<h3>Classification Report</h3>"

        report = result["report"].reset_index()

        report = report.rename(
            columns={"index": "Condition"}
        )

        content += table_html(report)

        content += (
            "<p>Model evaluated on independent "
            "synthetic wireless experiments. "
            "Not validated on live networks.</p>"
        )

        add_section(
            "AI Wireless Fault Diagnosis",
            content
        )

    # Adaptive modulation
    if "adaptive_result" in experiments:

        result = experiments["adaptive_result"]

        content = table_html(result["table"])

        selected = result["selected"]

        recommendation = (
            selected["Modulation"]
            if selected is not None
            else "Outage"
        )

        content += (
            "<p>Recommended modulation: "
            f"{html.escape(recommendation)}</p>"
        )

        add_section(
            "Adaptive Modulation Optimizer",
            content
        )

    # Dynamic network simulation
    if "dynamic_result" in experiments:

        df = experiments["dynamic_result"]

        adaptive_rate = df[
            "Adaptive Rate"
        ].mean()

        fixed_rate = df[
            "Fixed Rate"
        ].mean()

        improvement = 100 * (
            adaptive_rate - fixed_rate
        ) / max(fixed_rate, 1e-12)

        availability = 100 * (
            df["Adaptive Status"] == "Connected"
        ).mean()

        summary = pd.DataFrame([{
            "Adaptive Rate (bits/symbol)":
                adaptive_rate,
            "Fixed Rate (bits/symbol)":
                fixed_rate,
            "Relative Rate Change (%)":
                improvement,
            "Availability (%)":
                availability
        }])

        content = table_html(summary)

        content += table_html(df)

        add_section(
            "Dynamic Network Simulation",
            content
        )

    # Channel fading
    if "channel_result" in experiments:

        add_section(
            "Wireless Channel Analysis",
            table_html(
                scalar_table(
                    experiments["channel_result"]
                )
            )
        )

    # Coverage estimation
    if "coverage_result" in experiments:

        result = experiments["coverage_result"]

        content = table_html(
            scalar_table(result)
        )

        content += table_html(
            result["table"]
        )

        add_section(
            "Wireless Coverage Estimation",
            content
        )

    # System information
    environment = {
        "Operating System": platform.system(),
        "Python": platform.python_version(),
        "PyTorch": torch.__version__,
        "NVIDIA Sionna": sionna.__version__,
        "Simulation Device": "CPU"
    }

    add_section(
        "Computing Environment",
        table_html(
            scalar_table(environment)
        )
    )

    if notes.strip():

        safe_notes = html.escape(notes)

        safe_notes = safe_notes.replace(
            "\n", "<br>"
        )

        add_section(
            "Researcher Observations",
            f"<p>{safe_notes}</p>"
        )

    add_section(
        "Research Limitations",
        """
        <ul>
          <li>All network data is simulated.</li>
          <li>Wireless links are uncoded.</li>
          <li>Zero observed errors do not prove zero BER.</li>
          <li>AI results are based on synthetic datasets.</li>
          <li>Adaptive rates are bit-level proxies.</li>
          <li>Coverage uses an analytical propagation model.</li>
          <li>This is not a complete 3GPP network stack.</li>
          <li>NVIDIA Aerial RAN is not directly integrated.</li>
        </ul>
        """
    )

    add_section(
        "Technical References",
        """
        <ul>
          <li>
            <a href="https://github.com/NVlabs/sionna">
            NVIDIA Sionna GitHub Repository</a>
          </li>
          <li>
            <a href="https://nvlabs.github.io/sionna/">
            NVIDIA Sionna Documentation</a>
          </li>
          <li>
            <a href="https://pytorch.org/">
            PyTorch Documentation</a>
          </li>
          <li>
            <a href="https://scikit-learn.org/">
            Scikit-learn Documentation</a>
          </li>
        </ul>
        """
    )

    generated = datetime.now().strftime(
        "%d %B %Y, %H:%M"
    )

    body = "\n".join(sections)

    return f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport"
      content="width=device-width, initial-scale=1.0">

<title>{html.escape(title)}</title>

<style>

* {{
    box-sizing: border-box;
}}

body {{
    margin: 0;
    background: #F7F8FA;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: #20272B;
    line-height: 1.6;
}}

header {{
    background: #FFFFFF;
    color: #20272B;
    padding: 48px 8%;
    border-bottom: 4px solid #168A9D;
}}

.brand {{
    font-size: 28px;
    font-weight: 700;
    color: #168A9D;
    letter-spacing: 0.5px;
}}

header h1 {{
    font-size: 32px;
    line-height: 1.25;
    color: #20272B;
    margin: 12px 0;
}}

header p {{
    color: #687078;
    margin: 4px 0;
}}

main {{
    max-width: 1200px;
    margin: 28px auto;
    padding: 20px;
}}

section {{
    background: #FFFFFF;
    padding: 28px;
    margin-bottom: 24px;
    border-radius: 6px;
    overflow-x: auto;
    border: 1px solid #DFE4E7;
}}

h2 {{
    border-left: 4px solid #168A9D;
    padding-left: 14px;
    margin-top: 0;
    color: #20272B;
}}

table {{
    width: 100%;
    border-collapse: collapse;
    margin: 15px 0;
    font-size: 13px;
}}

th {{
    background: #F5F6F7;
    color: #20272B;
    font-weight: 600;
    text-align: left;
}}

td, th {{
    padding: 10px 12px;
    border: 1px solid #DFE4E7;
}}

tr:nth-child(even) {{
    background: #F7F8FA;
}}

a {{
    color: #168A9D;
}}

footer {{
    padding: 32px;
    text-align: center;
    background: #F7F8FA;
    color: #687078;
    border-top: 1px solid #DFE4E7;
    font-size: 13px;
}}

@media print {{

    body {{
        background: white;
    }}

    section {{
        box-shadow: none;
    }}

    tr {{
        break-inside: avoid;
    }}

    header {{
        padding: 30px;
    }}

}}

</style>
</head>

<body>

<header>

<div class="brand">Radianics</div>

<p>WIRELESS RESEARCH &amp; ENGINEERING PLATFORM</p>

<h1>{html.escape(title)}</h1>

<p>Researcher: {html.escape(author)}</p>

<p>Generated: {generated}</p>

<p>Powered by NVIDIA Sionna PHY and PyTorch</p>

</header>

<main>

{body}

</main>

<footer>

Radianics | Independent Educational Research Project

<br>

Not an official NVIDIA product.

</footer>

</body>
</html>
"""
