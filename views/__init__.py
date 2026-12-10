"""Shared scientific chart styling for Radianics views."""

TEAL = "#168A9D"
CHARCOAL = "#20272B"
AMBER = "#C58B2B"
TERRACOTTA = "#B76E55"
SLATE = "#64748B"

MODULATION_COLORS = {
    "BPSK": TEAL,
    "QPSK": CHARCOAL,
    "16-QAM": AMBER,
    "64-QAM": TERRACOTTA,
}


def style_figure(fig, height=380, equal_axes=False, **layout_kwargs):
    """Apply consistent Radianics scientific styling to a Plotly figure."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#20272B", size=12),
        margin=dict(l=48, r=20, t=40, b=44),
        xaxis=dict(gridcolor="#EEF1F3", zerolinecolor="#DFE4E7"),
        yaxis=dict(gridcolor="#EEF1F3", zerolinecolor="#DFE4E7"),
        **layout_kwargs,
    )
    if equal_axes:
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig
