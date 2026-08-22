"""Stage 6: Streamlit dashboard.

Glucose trend per held-out patient, with points flagged by each of the
three Stage 2/3/4 methods marked distinctly, plus the Stage 5 comparison
table. Reads straight from results/*.csv (run `python -m eval.compare`
first, or use the in-app "Run evaluation" button).

Run: streamlit run dashboard/app.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import config
from eval.compare import run as run_eval

# Colors: validated categorical slots 1/2/3 (blue/orange/aqua) for the three
# detection methods -- the reference palette's documented all-pairs-safe
# triple for overlaid scatter markers. The trend line itself uses neutral
# ink, not a categorical hue, since it's the underlying measurement the
# markers annotate, not a fourth series competing with them.
COLOR_LINE = "#52514e"       # secondary ink
COLOR_RULE = "#2a78d6"       # slot 1 blue
COLOR_STAT = "#eb6834"       # slot 2 orange
COLOR_ML = "#1baf7a"         # slot 3 aqua
COLOR_TRUTH = "#0b0b0b"      # primary ink, annotation ring not a series
COLOR_SURFACE = "#fcfcfb"
COLOR_GRID = "#e1e0d9"
COLOR_MUTED = "#898781"

RESULTS_PATH = os.path.join(config.RESULTS_DIR, "full_holdout_results.csv")
METRICS_PATH = os.path.join(config.RESULTS_DIR, "metrics_table.csv")
BREAKDOWN_PATH = os.path.join(config.RESULTS_DIR, "anomaly_type_breakdown.csv")

st.set_page_config(page_title="GlucoSense", layout="wide")


@st.cache_data
def _load(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


def _style_ax(ax):
    ax.set_facecolor(COLOR_SURFACE)
    ax.grid(True, color=COLOR_GRID, linewidth=0.8, zorder=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(COLOR_MUTED)
    ax.tick_params(colors=COLOR_MUTED, labelsize=9)


st.title("GlucoSense")
st.caption(
    "Rule-based (Stage 2), statistical (Stage 3), and ML (Stage 4) anomaly flags "
    "on the same held-out BrisT1D readings — see README.md for the full write-up."
)

if not os.path.exists(RESULTS_PATH):
    st.warning("No evaluation results yet.")
    if st.button("Run Stage 5 evaluation now", type="primary"):
        with st.spinner("Running eval.compare (loads data, injects anomalies, trains the Isolation Forest)..."):
            run_eval()
        st.rerun()
    st.stop()

with st.sidebar:
    st.header("Controls")
    if st.button("Re-run evaluation"):
        with st.spinner("Running eval.compare..."):
            run_eval()
        st.cache_data.clear()
        st.rerun()
    st.divider()

df = _load(RESULTS_PATH, os.path.getmtime(RESULTS_PATH))

total = len(df)
n_true = int(df["is_anomaly"].sum())
n_any = int((df["n_methods_flagged"] > 0).sum())
n_all3 = int((df["n_methods_flagged"] == 3).sum())

m1, m2, m3, m4 = st.columns(4)
m1.metric("Held-out readings", f"{total:,}")
m2.metric("Injected anomalies (ground truth)", f"{n_true}")
m3.metric("Flagged by ≥1 method", f"{n_any:,}")
m4.metric("Flagged by all 3", f"{n_all3:,}")

st.divider()

patients = sorted(df["p_num"].unique())
with st.sidebar:
    patient = st.selectbox("Patient", patients)
    st.caption("Which flags to show on the trend chart:")
    show_rule = st.checkbox("Rule-based (Stage 2)", True)
    show_stat = st.checkbox("Statistical (Stage 3)", True)
    show_ml = st.checkbox("ML / Isolation Forest (Stage 4)", True)
    show_truth = st.checkbox("Injected ground truth", True)
    only_flagged = st.checkbox("Table: only flagged readings", True)

pdf = df[df["p_num"] == patient].reset_index(drop=True)
# The numeric suffix of "id" (e.g. p01_1982 -> 1982) is that patient's
# original row order in train.csv, i.e. their real ~15-min-cadence CGM
# sequence. Rows dropped by loader.py's per-patient subsampling show up
# as a gap > 1 here; the plot breaks the line at those gaps below rather
# than drawing a false straight-line connection across the skipped span.
pdf["orig_idx"] = pdf["id"].str.rsplit("_", n=1).str[-1].astype(int)
pdf["seq"] = range(len(pdf))

with st.sidebar:
    st.divider()
    st.caption(f"Trend view window ({len(pdf)} held-out readings for this patient)")
    window = st.select_slider("Points per view", options=[p for p in [100, 200, 300, 500, 1000] if p <= len(pdf)] or [len(pdf)],
                               value=min(300, len(pdf)))
    max_start = max(0, len(pdf) - window)
    start = st.slider("Start at reading #", 0, max_start, 0, step=max(1, window // 4)) if max_start > 0 else 0

view = pdf.iloc[start:start + window].reset_index(drop=True)
gap = view["orig_idx"].diff().fillna(1)
line_y = view["current_mmol"].where(gap <= 1, np.nan)

st.subheader(f"Patient {patient} — glucose trend (readings {start}-{start + len(view)} of {len(pdf)})")

fig, ax = plt.subplots(figsize=(12, 4.5), dpi=130)
fig.patch.set_facecolor(COLOR_SURFACE)
_style_ax(ax)

ax.plot(view["seq"], line_y, color=COLOR_LINE, linewidth=1.3, marker=".", markersize=3,
        label="glucose reading", zorder=1)
ax.axhspan(config.PHYSIO_ABS_MIN_MMOL, config.PHYSIO_ABS_MAX_MMOL, color=COLOR_GRID, alpha=0.35, zorder=0)

if show_rule:
    m = view["flag_rule"]
    ax.scatter(view["seq"][m], view["current_mmol"][m], marker="x", color=COLOR_RULE, s=80,
               linewidths=2, label="rule flag", zorder=3)
if show_stat:
    m = view["flag_statistical"]
    ax.scatter(view["seq"][m], view["current_mmol"][m], marker="^", facecolors="none", edgecolors=COLOR_STAT,
               s=100, linewidths=1.8, label="statistical flag", zorder=3)
if show_ml:
    m = view["flag_ml"]
    ax.scatter(view["seq"][m], view["current_mmol"][m], marker="s", facecolors="none", edgecolors=COLOR_ML,
               s=110, linewidths=1.8, label="ML flag", zorder=3)
if show_truth:
    m = view["is_anomaly"]
    ax.scatter(view["seq"][m], view["current_mmol"][m], marker="o", facecolors="none", edgecolors=COLOR_TRUTH,
               s=170, linewidths=1.4, label="injected (ground truth)", zorder=4)

ax.set_xlabel("reading sequence (chronological within patient; gaps = subsampled-out readings)",
              color=COLOR_MUTED, fontsize=9)
ax.set_ylabel("glucose (mmol/L)", color=COLOR_MUTED, fontsize=9)
legend = ax.legend(loc="upper right", ncol=3, fontsize=8, frameon=False)
for text in legend.get_texts():
    text.set_color("#0b0b0b")
st.pyplot(fig, use_container_width=True)
plt.close(fig)

st.divider()
st.subheader("Flagged readings")
table = pdf[pdf["n_methods_flagged"] > 0] if only_flagged else pdf
display_cols = [
    "id", "time", "current_mmol", "prev_mmol", "flag_rule", "flag_statistical", "flag_ml",
    "n_methods_flagged", "is_anomaly", "anomaly_type", "z_score", "implied_rate_mmol_per_min", "ml_anomaly_score",
]
st.dataframe(table[display_cols].sort_values("id"), use_container_width=True, height=320)

st.divider()
st.subheader("Stage 5 — overall comparison (all held-out patients)")

metrics_df = pd.read_csv(METRICS_PATH, index_col="method")
breakdown_df = pd.read_csv(BREAKDOWN_PATH, index_col="anomaly_type")
method_colors = {"rule": COLOR_RULE, "statistical": COLOR_STAT, "ml": COLOR_ML}

col_bar, col_table = st.columns([2, 3])

with col_bar:
    fig2, ax2 = plt.subplots(figsize=(5.5, 4), dpi=130)
    fig2.patch.set_facecolor(COLOR_SURFACE)
    _style_ax(ax2)
    metric_names = ["precision", "recall", "f1"]
    x = range(len(metric_names))
    width = 0.25
    for i, method in enumerate(["rule", "statistical", "ml"]):
        offsets = [xi + (i - 1) * width for xi in x]
        ax2.bar(offsets, metrics_df.loc[method, metric_names], width=width,
                color=method_colors[method], label=method, zorder=2)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(metric_names, color=COLOR_MUTED, fontsize=9)
    ax2.set_ylim(0, 1)
    ax2.legend(frameon=False, fontsize=8)
    ax2.set_title("Precision / recall / F1 vs. injected anomalies", fontsize=10, color="#0b0b0b")
    st.pyplot(fig2, use_container_width=True)
    plt.close(fig2)

with col_table:
    st.caption("Catch rate by injected fault type")
    st.dataframe(
        breakdown_df[[c for c in breakdown_df.columns if c.startswith("catch_rate_")]].round(3),
        use_container_width=True,
    )
    st.caption("Full metrics")
    st.dataframe(metrics_df.round(3), use_container_width=True)

st.divider()
st.caption(
    "GlucoSense is the anomaly-filtering layer meant to sit in front of the "
    "forecasting model (Physiology-Guided Residual Learning) -- catching "
    "implausible or unusual readings before they corrupt a forecast."
)
