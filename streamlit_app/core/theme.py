from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio

APP_DIR = Path(__file__).resolve().parents[1]
ROOT = APP_DIR.parent

# Token màu
PRIMARY = "#1E40AF"
BACKGROUND = "#F8FAFC"
SURFACE = "#FFFFFF"
TEXT = "#0F172A"
TEXT_MUTED = "#475569"
BORDER = "#E2E8F0"
GRID = "#E2E8F0"

# Token nhãn
LABELS = ["Tiêu cực", "Trung tính", "Tích cực"]
LABEL_KEYS = {"Tiêu cực": "neg", "Trung tính": "neu", "Tích cực": "pos"}
LABEL_COLORS = {"Tiêu cực": "#B91C1C", "Trung tính": "#B45309", "Tích cực": "#15803D"}
LABEL_TINTS = {"Tiêu cực": "#FEF2F2", "Trung tính": "#FFFBEB", "Tích cực": "#F0FDF4"}

# Token mô hình
MODEL_COLORS = {"BiLSTM": "#64748B", "PhoBERT": PRIMARY}

# Token chữ
FONT_BODY = "Noto Sans, sans-serif"
FONT_HEADING = "Be Vietnam Pro, Noto Sans, sans-serif"


def canon_label(name):
    s = str(name).strip().lower()
    for lab in LABELS:
        if lab.lower() == s:
            return lab
    return str(name).strip().capitalize()


# Template Plotly
def register_plotly_template():
    if "vsfc" in pio.templates:
        return
    axis = dict(
        showgrid=True, gridcolor=GRID, gridwidth=1, zeroline=False,
        showline=False, ticks="", linecolor=BORDER,
        tickfont=dict(color=TEXT_MUTED, size=12),
        title=dict(font=dict(color=TEXT_MUTED, size=12)),
        automargin=True,
    )
    pio.templates["vsfc"] = go.layout.Template(
        layout=go.Layout(
            font=dict(family=FONT_BODY, color=TEXT, size=13),
            title=dict(font=dict(family=FONT_HEADING, size=15, color=TEXT), x=0, xanchor="left", xref="paper",
                       y=1, yref="container", yanchor="top", pad=dict(t=16)),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            colorway=[LABEL_COLORS[l] for l in LABELS],
            xaxis={**axis, "showgrid": False},
            yaxis=axis,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                        font=dict(color=TEXT_MUTED, size=12), bgcolor="rgba(0,0,0,0)", title_text=""),
            margin=dict(l=16, r=24, t=64, b=16),
            hoverlabel=dict(bgcolor=SURFACE, bordercolor=BORDER, font=dict(family=FONT_BODY, color=TEXT, size=12)),
            bargap=0.32,
            bargroupgap=0.08,
        )
    )
    pio.templates.default = "vsfc"


PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}
