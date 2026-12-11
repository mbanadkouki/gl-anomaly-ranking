"""Figures for the feature-engineering checks (notebook 02, Ch. 3 of the thesis).

Every figure supports one decision in the Decisions sheet of Thesis_Execution_Plan.xlsx.
Figures that use labels (anomaly rates) are drawn on FY1 only, so that no label of the
reporting year (FY2) enters a feature decision (D6). Figures without labels (redundancy
check, duplicates) may use the whole ledger.

Style: one sequential blue for magnitude, grey for context, thin bars, recessive grid,
one y-axis per panel. Files are written as PNG (300 dpi) and PDF to results/figures/.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency, norm, skew

from .load import entry_amount

BLUE = "#257de0"        # main series
GREY = "#b4b4b4"        # context / comparison
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"

matplotlib.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def save(fig, name: str, out_dir: Path | str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png")
    fig.savefig(out / f"{name}.pdf")
    return out / f"{name}.png"


def _pct_axis(ax):
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=None))


def _base_line(ax, base: float, where: str = "left"):
    ax.axhline(base, color=INK2, lw=0.8, ls="--")
    x, ha, dx = (0, "left", 2) if where == "left" else (1, "right", -2)
    ax.annotate(f"base rate {base:.2%}", xy=(x, base), xycoords=("axes fraction", "data"),
                xytext=(dx, 3), textcoords="offset points", ha=ha, va="bottom",
                fontsize=8, color=INK2)


# ------------------------------------------------------------------ tables behind the figures
def entry_frame(lines: pd.DataFrame, meta: pd.DataFrame, ent: pd.DataFrame,
                sorted_lines: pd.DataFrame) -> pd.DataFrame:
    """One row per entry (meta order) with the raw (unscaled) fields the checks need.

    `pattern` is the booking pattern (account + side of every line in D9 order); `amount` is the
    entry amount (sum of debit lines)."""
    pat = (sorted_lines.assign(tok=sorted_lines["cd_flag"] + sorted_lines["gl_account"].astype(str))
           .groupby("posting_id", sort=False)["tok"].agg(" ".join))
    g = lines.groupby("posting_id", sort=False)
    out = pd.DataFrame({
        "posting_id": meta["posting_id"].to_numpy(),
        "fy": meta["fy"].to_numpy(),
        "label": meta["label"].to_numpy(),
        "marking": meta["marking"].to_numpy() if "marking" in meta else np.nan,
        "pattern": pat.reindex(meta["posting_id"]).to_numpy(),
        "n_lines": meta["n_lines"].to_numpy(),
        "user": ent["user"].to_numpy(),
        "tax_rate": ent["tax_rate"].to_numpy(),
        "promptly": ent["promptly"].to_numpy(),
        "weekend": ent["weekend"].to_numpy(),
        "nwh": ent["nwh"].to_numpy(),
        "lag_days": ent["lag_days_raw"].to_numpy(),
        "hour": np.floor(ent["hour_t"].to_numpy()).astype(int),
        "weekday": ent["wday"].to_numpy(),
        "nwh_dist": ent["nwh_dist_raw"].to_numpy(),
        # entry amount = sum of debit lines (C13, 26 Nov); equals the largest line in this ledger
        "amount": entry_amount(lines).reindex(meta["posting_id"]).to_numpy(),
        "text": g["text"].first().reindex(meta["posting_id"]).to_numpy(),
    })
    return out


def wilson_interval(k, n, conf: float = 0.95):
    """Wilson score interval for a share k / n (works for k = 0 and small n)."""
    k = np.asarray(k, dtype=float); n = np.asarray(n, dtype=float)
    z = norm.ppf(0.5 + conf / 2)
    p = np.divide(k, n, out=np.zeros_like(k), where=n > 0)
    den = 1 + z**2 / n
    mid = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    lo = np.minimum(np.clip(mid - half, 0, 1), p)      # clip rounding noise (e.g. k = 0)
    hi = np.maximum(np.clip(mid + half, 0, 1), p)
    return lo, hi


def rate_table(df: pd.DataFrame, by) -> pd.DataFrame:
    """Entries, anomalies and anomaly rate per group, with a 95 % Wilson interval."""
    t = df.groupby(by, observed=True)["label"].agg(entries="size", anomalies="sum")
    t["rate"] = t["anomalies"] / t["entries"]
    t["ci_low"], t["ci_high"] = wilson_interval(t["anomalies"], t["entries"])
    return t


def _rate_bars(ax, x, t, color):
    """Bars of the anomaly rate with 95 % Wilson intervals as thin error bars."""
    err = np.vstack([t["rate"] - t["ci_low"], t["ci_high"] - t["rate"]])
    ax.bar(x, t["rate"], color=color, width=0.6)
    ax.errorbar(x, t["rate"], yerr=err, fmt="none", ecolor=INK2, elinewidth=0.8, capsize=2)


def item_amount_check(df: pd.DataFrame, items: list[str]) -> pd.DataFrame:
    """D1: per item text, the amount range of normal entries and how many anomalies fall outside it.

    If an anomaly had an amount that is normal for the ledger but not for its item (e.g. a cheap
    item booked at an expensive item's price), only the text could reveal it."""
    rows = []
    for item in items:
        d = df[df["text"] == item]
        normal, anom = d[d["label"] == 0], d[d["label"] == 1]
        lo, hi = normal["amount"].min(), normal["amount"].max()
        rows.append({"item": item, "normal_min": lo, "normal_max": hi, "anomalies": len(anom),
                     "anomalies_outside_range": int(((anom["amount"] < lo) | (anom["amount"] > hi)).sum())})
    return pd.DataFrame(rows).set_index("item")


def numeric_summary(values: pd.Series, fy: pd.Series) -> pd.DataFrame:
    """N2: distribution numbers per fiscal year that motivate the transformation of a numeric field."""
    rows = {}
    for year, v in values.groupby(fy):
        v = v.astype(float)
        rows[year] = {"n": len(v), "zeros": float((v == 0).mean()), "min": v.min(), "median": v.median(),
                      "p99": v.quantile(0.99), "max": v.max(), "skew_raw": skew(v),
                      "skew_log1p": skew(np.log1p(v))}
    return pd.DataFrame(rows)


def fig_numeric_distribution(values: pd.Series, name: str, unit: str):
    """N1: histogram of a numeric field, raw and after log1p (no labels)."""
    v = values.astype(float).to_numpy()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    a1.hist(v, bins=60, color=BLUE)
    a1.set_yscale("log")
    a1.set_xlabel(f"{name} ({unit})"); a1.set_ylabel("count (log)")
    a1.set_title(f"raw: skewness {skew(v):.1f}", loc="left")
    a2.hist(np.log1p(v), bins=60, color=BLUE)
    a2.set_xlabel(f"log1p({name})"); a2.set_ylabel("count")
    a2.set_title(f"after log1p: skewness {skew(np.log1p(v)):.2f}", loc="left")
    fig.suptitle(f"{name}: a long right tail that log1p removes", x=0.0, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    return fig


def functional_dependencies(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Pairs A -> B where every value of A has exactly one value of B (B not constant)."""
    rows = []
    for a in cols:
        for b in cols:
            if a != b and df[b].nunique() > 1 and df.groupby(a)[b].nunique().max() == 1:
                rows.append({"determines": a, "determined": b,
                             "values of A": df[a].nunique(), "values of B": df[b].nunique()})
    return pd.DataFrame(rows)


def cramers_v(x, y) -> float:
    t = pd.crosstab(x, y)
    if min(t.shape) < 2:
        return np.nan
    chi2 = chi2_contingency(t, correction=False)[0]
    return float(np.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1))))


def association_matrix(df: pd.DataFrame, cols: list[str], numeric_bins: dict[str, int]) -> pd.DataFrame:
    """Cramér's V for every pair; numeric columns are cut into quantile bins first."""
    d = df[cols].copy()
    for c, q in numeric_bins.items():
        d[c] = pd.qcut(d[c], q=q, duplicates="drop")
    m = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            m.loc[a, b] = m.loc[b, a] = cramers_v(d[a], d[b])
    return m


# ------------------------------------------------------------------ figures
def fig_text_vs_price(df: pd.DataFrame, items: list[str]):
    """D1: anomaly rate per item text next to the item's median entry amount (two panels, one axis each)."""
    d = df[df["text"].isin(items)]
    t = rate_table(d, "text")
    t["median_amount"] = d.groupby("text")["amount"].median()
    t = t.sort_values("median_amount")
    base = df["label"].mean()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    y = np.arange(len(t))
    a1.barh(y, t["median_amount"], color=GREY, height=0.6)
    a1.set_yticks(y, t.index)
    a1.set_xlabel("median entry amount (EUR, sum of debit lines)")
    a1.set_title("Price of the item", loc="left")
    a1.grid(axis="x"); a1.grid(axis="y", visible=False)
    a2.barh(y, t["rate"], color=BLUE, height=0.6)
    a2.errorbar(t["rate"], y, xerr=np.vstack([t["rate"] - t["ci_low"], t["ci_high"] - t["rate"]]),
                fmt="none", ecolor=INK2, elinewidth=0.8, capsize=2)
    a2.axvline(base, color=INK2, lw=0.8, ls="--")
    a2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))
    a2.set_xlabel("anomaly rate")
    a2.set_title("Anomaly rate", loc="left")
    a2.grid(axis="x"); a2.grid(axis="y", visible=False)
    a2.annotate("base rate", xy=(base, -0.75), xytext=(3, 0), textcoords="offset points",
                fontsize=8, color=INK2, va="center")
    a2.set_ylim(-1.1, len(t) - 0.4)
    fig.suptitle("The expensive items carry the higher anomaly rates",
                 x=0.0, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    return fig, t


def fig_rate_by_lag(df: pd.DataFrame):
    """D4: anomaly rate by delay between document and entry date."""
    edges = [-1, 4, 9, 14, 19, 29, 44, 59, 89, 10_000]
    labels = ["0–4", "5–9", "10–14", "15–19", "20–29", "30–44", "45–59", "60–89", "90+"]
    t = rate_table(df.assign(lag_bin=pd.cut(df["lag_days"], edges, labels=labels)), "lag_bin")
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    x = np.arange(len(t))
    _rate_bars(ax, x, t, BLUE)
    ax.set_xticks(x, t.index)
    ax.set_xlabel("delay between document date and entry date (days)")
    ax.set_ylabel("anomaly rate")
    _pct_axis(ax)
    top = t["ci_high"].max() * 1.08
    ax.set_ylim(0, top)
    for xi, txt in ((1.5, "10 days"), (4.5, "30 days")):     # bin edges at 10 and 30 days
        ax.axvline(xi, color=INK2, lw=0.8, ls=":")
        ax.annotate(txt, xy=(xi, top), xytext=(-3, -10), textcoords="offset points",
                    ha="right", fontsize=8, color=INK2)
    _base_line(ax, df["label"].mean(), "left")
    ax.set_title("Steps at 10 and 30 days: the delay classes the generator used for M3 / M4", loc="left")
    fig.tight_layout()
    return fig, t


def fig_rate_by_hour(df: pd.DataFrame, work_start: int = 8, work_end: int = 18):
    """D11: anomaly rate per entry hour; inside vs outside the working window."""
    t = rate_table(df, "hour")
    inside = (t.index >= work_start) & (t.index < work_end)
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.bar(t.index[inside], t["rate"][inside], color=GREY, width=0.7, label="working hours (08:00–17:59)")
    ax.bar(t.index[~inside], t["rate"][~inside], color=BLUE, width=0.7, label="outside working hours (nwh = 1)")
    err = np.vstack([t["rate"] - t["ci_low"], t["ci_high"] - t["rate"]])
    ax.errorbar(t.index, t["rate"], yerr=err, fmt="none", ecolor=INK2, elinewidth=0.8, capsize=2)
    ax.set_xticks(t.index, [f"{h:02d}" for h in t.index])
    ax.set_xlabel("hour of entry")
    ax.set_ylabel("anomaly rate")
    _pct_axis(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper center")
    ax.set_title("Flat inside working hours, high outside", loc="left")
    fig.tight_layout()
    return fig, t


def fig_rate_by_distance(df: pd.DataFrame):
    """D11: inside nwh = 1, the anomaly rate does not grow with the distance from working hours."""
    d = df[df["nwh"] == 1]
    edges = [-0.01, 0.5, 1, 2, 3, 4, 6]
    labels = ["0–0.5", "0.5–1", "1–2", "2–3", "3–4", "4–6"]
    t = rate_table(d.assign(dist=pd.cut(d["nwh_dist"], edges, labels=labels)), "dist")
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    x = np.arange(len(t))
    _rate_bars(ax, x, t, BLUE)
    ax.set_xticks(x, t.index)
    ax.set_xlabel("hours outside the working window (entries with nwh = 1)")
    ax.set_ylabel("anomaly rate")
    _pct_axis(ax)
    ax.set_title("No gradient with the distance from working hours", loc="left")
    fig.tight_layout()
    return fig, t


def fig_rate_by_weekday(df: pd.DataFrame):
    """D11: anomaly rate per weekday (weekend flag in blue)."""
    t = rate_table(df, "weekday")
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    cols = [GREY if d < 5 else BLUE for d in t.index]
    ax.bar(t.index, t["rate"], color=cols, width=0.6)
    err = np.vstack([t["rate"] - t["ci_low"], t["ci_high"] - t["rate"]])
    ax.errorbar(t.index, t["rate"], yerr=err, fmt="none", ecolor=INK2, elinewidth=0.8, capsize=2)
    ax.set_xticks(t.index, [names[d] for d in t.index])
    ax.set_ylabel("anomaly rate")
    _pct_axis(ax)
    _base_line(ax, df["label"].mean())
    ax.set_title("Weekdays alike; the weekend is what matters", loc="left")
    fig.tight_layout()
    return fig, t


def fig_association_heatmap(m: pd.DataFrame, title: str):
    """Redundancy check: Cramér's V between entry-level fields (no labels)."""
    n = len(m)
    fig, ax = plt.subplots(figsize=(0.62 * n + 1.6, 0.55 * n + 1.0))
    vals = m.values.astype(float).copy()
    np.fill_diagonal(vals, np.nan)                      # the diagonal is 1 by definition: leave it blank
    cmap = matplotlib.colormaps["Blues"].copy(); cmap.set_bad("#f2f2f2")
    im = ax.imshow(vals, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(n), m.columns, rotation=45, ha="right")
    ax.set_yticks(range(n), m.index)
    ax.grid(False)
    for i in range(n):
        for j in range(n):
            if i != j:
                v = m.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.6 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Cramér's V", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title(title, loc="left")
    fig.tight_layout()
    return fig


def fig_duplicate_groups(X_dense: np.ndarray, k_marks=(40, 50, 100, 200), title: str = ""):
    """D15: size of the groups of identical encoded vectors (log scale); dotted lines = LOF grid
    (50, 100, 200) and the edge step k = 40 tested in notebook 04 (detectors.edge_extension)."""
    _, counts = np.unique(X_dense, axis=0, return_counts=True)
    sizes, freq = np.unique(counts, return_counts=True)
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    ax.bar(sizes, freq, color=BLUE, width=0.7)
    ax.set_yscale("log")
    ax.set_xlabel("size of a group of identical vectors")
    ax.set_ylabel("number of groups (log)")
    for k in k_marks:
        ax.axvline(k, color=INK2, lw=0.8, ls=":")
        ax.annotate(f"k = {k}", xy=(k, ax.get_ylim()[1]), xytext=(3, -10), textcoords="offset points",
                    fontsize=8, color=INK2)
    ax.set_title(title or f"Largest group = {counts.max()}: LOF needs k above it", loc="left")
    fig.tight_layout()
    return fig, pd.Series(freq, index=sizes, name="groups")


# ------------------------------------------------------------------ dataset description (notebook 01)
def fig_marking_by_jet(per_marking: pd.DataFrame, jets=("J1", "J2", "J3", "J4")):
    """Share of the entries of each anomaly marking that each JET flags (whole ledger, dataset description)."""
    share = per_marking[list(jets) + ["jet_any"]].div(per_marking["n"], axis=0)
    cols = list(jets) + ["JET union"]
    rows = [f"M{m} (n = {n})" for m, n in zip(per_marking.index, per_marking["n"])]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    im = ax.imshow(share.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.grid(False)
    ax.axvline(len(jets) - 0.5, color="white", lw=3)        # separate the union column
    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            v = share.values[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7.5,
                    color="white" if v > 0.6 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03,
                      format=matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    cb.set_label("share of the marking flagged", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title("M1–M6 lie inside the rules; M7 and M8 mostly outside", loc="left")
    fig.tight_layout()
    return fig, share


def fig_precision_by_h(by_h: pd.DataFrame, base: float):
    """Precision of the JET population by number of rules hit (h); bar width carries no meaning."""
    fig, ax = plt.subplots(figsize=(5.0, 2.9))
    x = np.arange(len(by_h))
    prec = by_h["anomalies"] / by_h["entries"]
    ax.bar(x, prec, color=BLUE, width=0.6)
    ax.set_xticks(x, [f"h = {h}\n{n:,} entries" for h, n in zip(by_h.index, by_h["entries"])])
    ax.set_ylabel("share of anomalies")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=None))
    for xi, v in zip(x, prec):
        ax.annotate(f"{v:.1%}", xy=(xi, v), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8, color=INK)
    ax.set_ylim(0, prec.max() * 1.15)
    ax.set_title(f"Rule count orders only the top: most JET entries have h = 1 (ledger base rate {base:.2%})",
                 loc="left", fontsize=9)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- baselines (notebook 04, Ch. 4)
METHOD_STYLE = {
    "random_ledger":    dict(color=GREY, ls=":", label="random, whole ledger"),
    "random_jet_union": dict(color=GREY, ls="--", label="random inside JET union"),
    "jet_only":         dict(color=INK, ls="-", label="JET-only (rule hits)"),
    "iforest":          dict(color="#8fb8ee", ls="-", label="Isolation Forest"),
    "lof":              dict(color=BLUE, ls="-", label="LOF"),
}


def fig_budget_curves(summary: pd.DataFrame, title: str = ""):
    """Precision@k and recall@k against the review budget k (log axis), one line per method.

    `summary`: one row per method and budget with columns method, k, precision_mean, recall_mean."""
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
    for method, t in summary.groupby("method", sort=False):
        st = METHOD_STYLE.get(method, dict(color=INK2, ls="-", label=method))
        for ax, col in zip(axes, ["precision_mean", "recall_mean"]):
            ax.plot(t["k"], t[col], marker="o", ms=3, lw=1.4, **st)
    for ax, name in zip(axes, ["precision@k", "recall@k (all anomalies of the year)"]):
        ax.set_xscale("log")
        ks = sorted(summary["k"].unique())
        ax.set_xticks(ks)
        ax.set_xticklabels([f"{k:,}" for k in ks])
        ax.minorticks_off()
        ax.set_xlabel("review budget k (entries)")
        ax.set_title(name)
        _pct_axis(ax)
    axes[0].legend(frameon=False, fontsize=8)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ notebook 08: result figures (Ch. 4)
# Colour carries one job: the two proposed methods are coloured (blue, orange; checked with the
# dataviz palette validator), every baseline is grey or black and told apart by its line style.
ORANGE = "#f47230"
RESULT_STYLE = {
    "jet_only":    dict(color=INK, ls="--", marker="o", label="JET-only"),
    "model_only":  dict(color=INK2, ls="-", marker="o", label="model-only"),
    "h1":          dict(color=GREY, ls=":", marker="s", label="H1 (= prefilter B)"),
    "h2":          dict(color=GREY, ls="-.", marker="^", label="H2"),
    "prefilter_a": dict(color=ORANGE, ls="-", marker="D", label="prefilter A"),
    "combined":    dict(color=BLUE, ls="-", marker="o", label="combined score"),
}
DETECTOR_NAME = {"iforest": "Isolation Forest", "lof": "LOF", "ae": "Autoencoder"}
ENCODING_NAME = {"onehot": "one-hot", "embedding": "embedding"}


def _budget_axis(ax, ks):
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([f"{k:,}" for k in ks], fontsize=7)
    ax.minorticks_off()


def fig_rq1_budget_curves(curves: pd.DataFrame, value: str = "precision", ylabel: str = "precision@k"):
    """Grid of panels (rows = encoding, columns = detector): `value` against the budget k, one line per method.

    `curves`: one row per method, detector, encoding and k with the column `value`; JET-only has
    detector and encoding '-' and is drawn in every panel. NaN values (list shorter than k) are not drawn."""
    ks = sorted(curves["k"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.6), sharex=True, sharey=True)
    jet = curves[curves["method"] == "jet_only"]
    for r, enc in enumerate(ENCODING_NAME):
        for c, detector in enumerate(DETECTOR_NAME):
            ax = axes[r, c]
            part = pd.concat([jet, curves[(curves["encoding"] == enc) & (curves["detector"] == detector)]])
            for method, st in RESULT_STYLE.items():
                t = part[part["method"] == method].sort_values("k")
                if len(t):
                    ax.plot(t["k"], t[value], lw=1.6 if method in ("combined", "prefilter_a") else 1.2,
                            ms=3.5, **st)
            _budget_axis(ax, ks)
            ax.set_title(f"{DETECTOR_NAME[detector]} · {ENCODING_NAME[enc]}")
            _pct_axis(ax)
            if c == 0:
                ax.set_ylabel(ylabel)
            if r == 1:
                ax.set_xlabel("review budget k (entries)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def fig_forest(rows: pd.DataFrame, panels: list, xlabel: str, title: str = ""):
    """Forest plot of paired bootstrap differences: one panel per value of `panels`
    (column 'panel'), one line per row label (column 'label'), point = difference on the real
    ledger, bar = 95 % interval. Column 'series' (at most two values) is drawn as filled black /
    open grey markers, slightly offset. A vertical line marks 0."""
    labels = list(dict.fromkeys(rows["label"]))
    series = list(dict.fromkeys(rows["series"]))
    marks = [dict(color=INK, mfc=INK), dict(color=INK2, mfc="white")]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels) + 1.6, 0.28 * len(labels) + 1.2),
                             sharey=True, squeeze=False)
    for ax, panel in zip(axes[0], panels):
        part = rows[rows["panel"] == panel]
        for j, s in enumerate(series):
            t = part[part["series"] == s].set_index("label").reindex(labels)
            y = np.arange(len(labels)) + (j - (len(series) - 1) / 2) * 0.25
            ax.errorbar(t["difference"], y, xerr=[t["difference"] - t["ci_low"], t["ci_high"] - t["difference"]],
                        fmt="o", ms=4, lw=1.2, capsize=0, label=s, **marks[j])
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_title(panel)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(xlabel)
    axes[0][0].set_yticks(np.arange(len(labels)))
    axes[0][0].set_yticklabels(labels, fontsize=8)
    axes[0][0].invert_yaxis()
    if len(series) > 1:
        axes[0][-1].legend(frameon=False, fontsize=8, loc="lower right")
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def fig_type_heatmap(recall: pd.DataFrame, hits: pd.DataFrame, title: str = "", split: int | None = None):
    """Heatmap of recall per marking (columns) for every list (rows), one sequential blue;
    each cell shows the mean number of hits. `recall` and `hits` have the same index and columns.
    `split`: column position of a vertical separator (e.g. between two budgets)."""
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#6aabf1", "#1757ac"])
    fig, ax = plt.subplots(figsize=(0.55 * recall.shape[1] + 3.2, 0.3 * recall.shape[0] + 1.4))
    ax.imshow(recall.to_numpy(dtype=float), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(recall.shape[0]):
        for j in range(recall.shape[1]):
            v, h = recall.iat[i, j], hits.iat[i, j]
            ax.text(j, i, f"{h:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 0.6 else INK)
    ax.set_xticks(range(recall.shape[1]))
    ax.set_xticklabels(recall.columns, fontsize=7.5)
    ax.set_yticks(range(recall.shape[0]))
    ax.set_yticklabels(recall.index, fontsize=7.5)
    ax.tick_params(length=0)
    ax.grid(False)
    if split:
        ax.axvline(split - 0.5, color=INK, lw=1.2)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig
