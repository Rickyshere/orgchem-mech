#!/usr/bin/env python
"""Nature-format main figures (fig1-fig4) for the QEM-Flow Dual-Track manuscript.

Supersedes scripts/generate_paper_figures.py (legacy, untouched).

Numbers
-------
Everything is read from out/paper_figures/paper_data.json, which is produced by
scripts/consolidate_paper_data.py from the committed evaluation logs in
data/rsi_logs/.  Two documented exceptions:

1. fig1 R10 / fig2 R10 : mean and s.d. over the three seeds, from
   paper_data.json -> mean_std[suite][metric].
2. fig2a R0 and R8 bars : paper_data.json stores only the OVERALL row of the
   ablation table, so the per-suite baselines are read from the very logs that
   the consolidation used (data/rsi_logs/eval_round0_baseline.json and
   eval_round8_l4c_pathway_reranker.json, key results.pure).  Their OVERALL
   values are asserted equal to the ablation rows in paper_data.json so the
   two sources cannot drift apart silently.
3. fig4 hard-codes four audit percentages from a manual audit of
   data/splits/blind_suite_c_fukuyama_120.jsonl (all 120 items inspected).
   These are not in paper_data.json; source is noted inline.

Usage
-----
    .venv/Scripts/python.exe scripts/generate_nature_figures.py

Output: out/paper_figures/nature/fig{1,2,3,4}.png at 300 dpi.
The script ends with a self-check that asserts the physical width of every
figure (183 mm double column, 89 mm single column) and dpi == 300.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib as mpl

matplotlib.use("Agg")  # headless: the default TkAgg canvas wastes memory on this box

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA_P = ROOT / "out" / "paper_figures" / "paper_data.json"
LOGS = ROOT / "data" / "rsi_logs"
OUTDIR = ROOT / "out" / "paper_figures" / "nature"

DPI = 300
MM = 1.0 / 25.4
W_DOUBLE = 183.0  # mm
W_SINGLE = 89.0  # mm
H_MIN, H_MAX = 60.0, 110.0  # mm, Nature main-figure height window

# Okabe-Ito colour-blind safe palette
BLUE = "#0072B2"
VERM = "#D55E00"
GREEN = "#009E73"
ORANGE = "#E69F00"
PURPLE = "#CC79A7"
GREY = "#999999"
INK = "#333333"


# --------------------------------------------------------------------------- #
# house style
# --------------------------------------------------------------------------- #
def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],  # Arial present on this box
            "font.size": 7,
            "axes.labelsize": 8,
            "axes.labelpad": 2.5,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.6,
            "axes.edgecolor": "#000000",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.pad": 2.0,
            "ytick.major.pad": 2.0,
            "xtick.minor.size": 1.4,
            "xtick.minor.width": 0.5,
            "lines.linewidth": 0.9,
            "lines.markersize": 3.5,
            "lines.markeredgewidth": 0.5,
            "patch.linewidth": 0.0,
            "legend.frameon": False,
            "legend.handlelength": 1.5,
            "legend.handletextpad": 0.5,
            "legend.columnspacing": 1.6,
            "legend.borderaxespad": 0.2,
            "axes.grid": False,
            "errorbar.capsize": 2.0,
            "savefig.dpi": DPI,
            "figure.dpi": 150,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "axes.unicode_minus": False,
        }
    )


def clean_spines(ax, keep=("left", "bottom")) -> None:
    for side, sp in ax.spines.items():
        sp.set_visible(side in keep)
        sp.set_linewidth(0.6)


def open_right_axis(ax) -> None:
    """Dual-axis panels need a visible right spine (Nature convention)."""
    ax.spines["right"].set_visible(True)
    ax.spines["right"].set_linewidth(0.6)


def panel_label(ax, letter: str, x: float | None = None) -> None:
    """Lower-case bold 8 pt panel letter, outside the top-left corner of the axes.

    The Nature offset is -0.13 axes fractions; that is right for a narrow panel
    but on a 180 mm double-column axes it would throw the letter 20 mm away from
    the plot, so the physical offset is capped at 8 mm.
    """
    if x is None:
        ax_w_mm = ax.get_position().width * ax.figure.get_size_inches()[0] * 25.4
        x = max(-0.13, -8.0 / ax_w_mm)
    ax.text(
        x,
        1.03,
        letter,
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="bottom",
        color="black",
        clip_on=False,
    )


def legend_above(ax, ncol: int = 3, loc: str = "lower left", **kw):
    return ax.legend(
        loc=loc,
        bbox_to_anchor=(0.0, 1.01),
        ncol=ncol,
        frameon=False,
        borderaxespad=0.0,
        fontsize=6.5,
        **kw,
    )


def _png_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        w, h = im.size
    return w, h


def save_exact(fig, path: Path, target_w_mm: float, target_h_mm: float,
               tol_mm: float = 0.12, max_iter: int = 12) -> tuple[int, int]:
    """Save at 300 dpi with a tight bbox, then iterate the canvas size until the
    *rasterised* width and height hit the Nature column widths.

    bbox_inches='tight' trims/extends the canvas, so a nominal figsize does not
    survive to the PNG.  Scaling figsize by target/actual converges in 2-4
    rounds because the tight bbox is close to linear in the canvas size.
    """
    fig.set_size_inches(target_w_mm * MM, target_h_mm * MM)
    for _ in range(max_iter):
        fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.02)
        wpx, hpx = _png_size(path)
        wmm, hmm = wpx / DPI * 25.4, hpx / DPI * 25.4
        if abs(wmm - target_w_mm) <= tol_mm and abs(hmm - target_h_mm) <= tol_mm:
            break
        cw, ch = fig.get_size_inches()
        fig.set_size_inches(cw * target_w_mm / wmm, ch * target_h_mm / hmm)
    else:
        print(f"  [warn] {path.name} did not converge exactly; last = {wmm:.2f} x {hmm:.2f} mm")
    return _png_size(path)


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_data() -> dict:
    return json.loads(DATA_P.read_text(encoding="utf-8"))


def suite_overall_from_log(fname: str, suite: str = "OVERALL") -> dict:
    d = json.loads((LOGS / fname).read_text(encoding="utf-8"))
    return d["results"]["pure"][suite]


def suite_baseline_top1(fname: str, suites: list[str]) -> dict[str, float]:
    d = json.loads((LOGS / fname).read_text(encoding="utf-8"))
    pure = d["results"]["pure"]
    return {k: pure[k]["top1_pct"] for k in suites}


SUITES = [
    "Suite_A_Blind300",
    "Suite_B_Human150",
    "Suite_C_Fukuyama120",
    "Suite_D_oMe200",
    "Suite_E_SynEPD150",
    "OVERALL",
]
SUITE_TICKLABELS = [
    "Suite A\nn = 298",
    "Suite B\nn = 150",
    "Suite C\nn = 120",
    "Suite D\nn = 200",
    "Suite E\nn = 150",
    "Overall\nn = 918",
]


# --------------------------------------------------------------------------- #
# fig1 - progressive ablation, two-column 183 x 85 mm
# --------------------------------------------------------------------------- #
def fig1(ax_data: dict, out: Path) -> Path:
    abl = {r["tag"]: r for r in ax_data["ablation"]}
    ov = ax_data["mean_std"]["OVERALL"]

    tags = ["R0", "R3", "R4", "R5", "R8", "R9b", "R10"]
    xlabels = [
        "R0\nrules",
        "R3\n+L4b v3",
        "R4\n+L4b v4",
        "R5\n+warm start",
        "R8\n+L4c",
        "R9b\n+L4c bal.",
        "R10\n+L5 149M",
    ]

    top1 = np.array([abl[t]["top1"] if t != "R10" else ov["top1"]["mean"] for t in tags])
    top4 = np.array([abl[t]["top4"] if t != "R10" else ov["top4"]["mean"] for t in tags])
    mg = np.array([abl[t]["mech_gate"] if t != "R10" else ov["mech_gate"]["mean"] for t in tags])
    t1_sd = ov["top1"]["std"]
    t4_sd = ov["top4"]["std"]
    mg_sd = ov["mech_gate"]["std"]

    fig = plt.figure()
    ax = fig.add_axes((0.105, 0.215, 0.775, 0.665))
    ax2 = ax.twinx()
    x = np.arange(len(tags))

    l1, = ax.plot(x, top1, "-o", color=BLUE, ms=3.8, lw=1.0, mec="white", mew=0.5,
                  label="Top-1", zorder=4, clip_on=False)
    l2, = ax.plot(x, top4, "-s", color=GREEN, ms=3.6, lw=1.0, mec="white", mew=0.5,
                  label="Top-4", zorder=3, clip_on=False)
    l3, = ax2.plot(x, mg, "--^", color=VERM, ms=4.0, lw=0.9, mfc="white", mew=0.7,
                   label="MechGate", zorder=5)

    # error bars only on R10 (single deterministic runs for the earlier rounds)
    ax.errorbar(6, top1[-1], yerr=t1_sd, fmt="none", ecolor=INK, elinewidth=0.7,
                capsize=2, capthick=0.7, zorder=6)
    ax.errorbar(6, top4[-1], yerr=t4_sd, fmt="none", ecolor=INK, elinewidth=0.7,
                capsize=2, capthick=0.7, zorder=6)
    ax2.errorbar(6, mg[-1], yerr=mg_sd, fmt="none", ecolor=VERM, elinewidth=0.7,
                 capsize=2, capthick=0.7, zorder=6)

    ax.set_xlim(-0.42, 6.55)
    ax.set_ylim(0, 90)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax2.set_ylim(50, 105)
    ax2.set_yticks([50, 60, 70, 80, 90, 100])

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=7, linespacing=1.15)
    ax.tick_params(axis="x", length=2.5)
    ax.set_ylabel("Accuracy (%)")
    ax2.set_ylabel("MechGate pass rate (%)")

    clean_spines(ax)
    open_right_axis(ax2)
    ax2.spines["left"].set_visible(False)
    ax2.tick_params(axis="y", direction="out")

    # paired-colour legend (Top-1/Top-4 on the left axis, MechGate on the right)
    legend_above(ax, ncol=3, handles=[l1, l2, l3], labels=["Top-1", "Top-4", "MechGate"])

    # gain vs the previous plotted configuration
    g_r8 = abl["R8"]["top1"] - abl["R5"]["top1"]
    g_r10 = ov["top1"]["mean"] - abl["R9b"]["top1"]
    g_cum = ov["top1"]["mean"] - abl["R0"]["top1"]
    ax.annotate(
        f"+{g_r8:.2f} pp",
        xy=(4, abl["R8"]["top4"]),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=6.5,
        color=INK,
    )
    ax.annotate(
        f"+{g_r10:.2f} vs R9b\ncum. +{g_cum:.2f} vs R0",
        xy=(6, top4[-1] + t4_sd),
        xytext=(0, 7),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=6.5,
        color=INK,
        linespacing=1.25,
    )

    panel_label(ax, "a")
    path = out / "fig1.png"
    save_exact(fig, path, W_DOUBLE, 85.0)
    plt.close(fig)
    print(f"fig1  R10 = {ov['top1']['mean']:.2f}+-{t1_sd:.2f} / {ov['top4']['mean']:.2f}"
          f" / mech {ov['mech_gate']['mean']:.2f}; dTop1 R8 vs R5 = {g_r8:+.2f},"
          f" R10 vs R9b = {g_r10:+.2f}, R10 vs R0 = {g_cum:+.2f}")
    return path


# --------------------------------------------------------------------------- #
# fig2 - per-suite bars + seed spread, two-column 183 x 90 mm
# --------------------------------------------------------------------------- #
def fig2(data: dict, out: Path) -> Path:
    abl = {r["tag"]: r for r in data["ablation"]}
    mean_std = data["mean_std"]

    r0 = suite_baseline_top1("eval_round0_baseline.json", SUITES)
    r8 = suite_baseline_top1("eval_round8_l4c_pathway_reranker.json", SUITES)
    # sanity: the same numbers the consolidated ablation table reports
    assert abs(r0["OVERALL"] - abl["R0"]["top1"]) < 5e-3, (r0["OVERALL"], abl["R0"]["top1"])
    assert abs(r8["OVERALL"] - abl["R8"]["top1"]) < 5e-3, (r8["OVERALL"], abl["R8"]["top1"])

    v0 = np.array([r0[k] for k in SUITES])
    v8 = np.array([r8[k] for k in SUITES])
    v10 = np.array([mean_std[k]["top1"]["mean"] for k in SUITES])
    v10_sd = np.array([mean_std[k]["top1"]["std"] for k in SUITES])
    seeds = np.array([[r[k]["top1"] for k in SUITES] for r in data["replicates"]])  # (3, 6)

    fig, (axa, axb) = plt.subplots(2, 1, figsize=(W_DOUBLE * MM, 90 * MM))
    fig.subplots_adjust(left=0.098, right=0.988, top=0.925, bottom=0.128, hspace=0.50)

    # ---- panel a: grouped bars ------------------------------------------- #
    x = np.arange(len(SUITES))
    w = 0.26
    b0 = axa.bar(x - w, v0, w, color=GREY, label="R0 rules", zorder=2)
    b8 = axa.bar(x, v8, w, color=ORANGE, label="R8 +L4c", zorder=2)
    b10 = axa.bar(x + w, v10, w, color=BLUE, label="R10 +L5 149M", zorder=2)
    axa.errorbar(x + w, v10, yerr=v10_sd, fmt="none", ecolor=INK, elinewidth=0.7,
                 capsize=2, capthick=0.7, zorder=3)
    for xi, vi, si in zip(x + w, v10, v10_sd):
        axa.text(xi, vi + max(2.4, si + 1.8), f"{vi:.1f}", ha="center", va="bottom",
                 fontsize=6.5, color=INK)

    axa.set_ylim(0, 90)
    axa.set_yticks([0, 20, 40, 60, 80])
    axa.set_ylabel("Top-1 accuracy (%)")
    axa.set_xticks(x)
    axa.set_xticklabels([])
    axa.tick_params(axis="x", length=2.5)
    axa.set_xlim(-0.6, len(SUITES) - 0.4)
    clean_spines(axa)
    legend_above(axa, ncol=3, handles=[b0, b8, b10],
                 labels=["R0 rules", "R8 +L4c", "R10 +L5 149M"])
    panel_label(axa, "a")

    # ---- panel b: seed spread -------------------------------------------- #
    jit = np.array([-0.05, 0.0, 0.05])
    for j, xo in enumerate(jit):
        axb.plot(x + xo, seeds[j], "o", ms=3.2, mfc=BLUE, mec="white", mew=0.4,
                 alpha=0.95, zorder=3, clip_on=False)
    for xi, m, s in zip(x, v10, v10_sd):
        axb.hlines(m, xi - 0.11, xi + 0.11, color=INK, lw=0.9, zorder=4)
    axb.errorbar(x, v10, yerr=v10_sd, fmt="none", ecolor=INK, elinewidth=0.7,
                 capsize=2, capthick=0.7, zorder=4)

    axb.set_ylim(0, 90)
    axb.set_yticks([0, 20, 40, 60, 80])
    axb.set_ylabel("Top-1 accuracy (%)")
    axb.set_xticks(x)
    axb.set_xticklabels(SUITE_TICKLABELS, fontsize=7, linespacing=1.15)
    axb.tick_params(axis="x", length=2.5)
    axb.set_xlim(-0.6, len(SUITES) - 0.4)
    clean_spines(axb)
    seed_handle = Line2D([], [], marker="o", ls="none", ms=3.2, mfc=BLUE, mec="white", mew=0.4)
    mean_handle = Line2D([], [], color=INK, lw=0.9)
    legend_above(axb, ncol=2, handles=[seed_handle, mean_handle],
                 labels=["Individual seeds (n = 3)", "Mean \u00b1 s.d."])
    panel_label(axb, "b")

    path = out / "fig2.png"
    save_exact(fig, path, W_DOUBLE, 90.0)
    plt.close(fig)
    print("fig2  R10 per suite: "
          + ", ".join(f"{k.replace('Suite_', '').replace('_', ' ')}={v:.2f}+-{s:.2f}"
                      for k, v, s in zip(SUITES, v10, v10_sd)))
    print("      R0 per suite: " + ", ".join(f"{v:.2f}" for v in v0))
    print("      R8 per suite: " + ", ".join(f"{v:.2f}" for v in v8))
    return path


# --------------------------------------------------------------------------- #
# fig3 - L5 training budget, two-column 183 x 80 mm
# --------------------------------------------------------------------------- #
def fig3(data: dict, out: Path) -> Path:
    # dedupe: one record per cum_step, keeping the LAST occurrence of that step
    per_step: dict[int, dict] = {}
    for r in data["l5_curve"]:
        if r["event"] in ("val", "epoch_end", "max_steps", "init_val"):
            per_step[int(r["cum_step"])] = r
    steps = sorted(per_step)
    loss = np.array([per_step[s]["val_loss"] for s in steps])
    tok = np.array([per_step[s]["tok_acc"] for s in steps])
    exact = np.array([per_step[s]["tf_exact"] for s in steps])
    s_arr = np.array(steps, dtype=float)
    # snapshots compared in panel b: 2k vs 16.5k (controlled A/B); the curve itself
    # now extends to the final checkpoint at 37,354 steps (see the right marker)
    step_2k, step_used = 2000, 16646
    step_final = int(max(steps))

    ab = data["l5_ab_controlled"]
    early, late = ab["step2000"], ab["step16500"]
    t1 = [early["suite_120"]["top1_pct"], late["suite_120"]["top1_pct"]]
    t4 = [early["suite_120"]["top4_pct"], late["suite_120"]["top4_pct"]]
    d1 = t1[1] - t1[0]
    d4 = t4[1] - t4[0]

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(W_DOUBLE * MM, 80 * MM),
                                   gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.subplots_adjust(left=0.072, right=0.945, top=0.80, bottom=0.185, wspace=0.54)

    # ---- panel a: validation trajectory ---------------------------------- #
    axr = axa.twinx()
    c_loss, = axa.plot(s_arr, loss, "-o", color=BLUE, ms=2.6, lw=1.0, mec="white",
                       mew=0.35, zorder=4, label="Validation loss")
    c_tok, = axr.plot(s_arr, tok, "-o", color=VERM, ms=2.4, lw=0.9, mec="white",
                      mew=0.35, zorder=3, label="Token accuracy")
    c_ex, = axr.plot(s_arr, exact, "-o", color=GREEN, ms=2.4, lw=0.9, mec="white",
                     mew=0.35, zorder=3, label="Exact-step rate")

    # linear step axis: a log axis would visually flatten 2k-4k and exaggerate the
    # early drop, which is exactly the shape the text argues about (monotone decay,
    # no knee before the final point)
    axa.set_xlim(1950, 16850)
    axa.set_ylim(0.06, 0.30)
    axa.set_yticks([0.10, 0.15, 0.20, 0.25])
    axr.set_ylim(20, 110)
    axr.set_yticks([20, 40, 60, 80, 100])
    axa.set_xticks([2000, 10000, 20000, 30000, step_final])
    axa.set_xticklabels(["2,000", "10,000", "20,000", "30,000", f"{step_final:,}"])
    axa.xaxis.set_minor_locator(NullLocator())
    axa.set_xlabel("Cumulative training step")
    axa.set_ylabel("Validation loss (cross-entropy)")
    axr.set_ylabel("Token and exact-step accuracy (%)")
    clean_spines(axa)
    open_right_axis(axr)
    axr.spines["left"].set_visible(False)

    # three vertical markers: 2k snapshot, 16.5k (paper's earlier version), and
    # the final 37,354-step checkpoint evaluated in the current manuscript
    span_full = step_final - step_2k
    for xv, txt, ha, dx in (
        (step_2k, "2,000 (earlier snapshot)", "left", step_2k + 0.020 * span_full),
        (step_used, "16,500 (previous version)", "right", step_used - 0.020 * span_full),
        (step_final, f"{step_final:,} (used here)", "right", step_final - 0.020 * span_full),
    ):
        axa.axvline(xv, color=GREY, lw=0.6, ls=(0, (3.0, 2.0)), zorder=1)
        axa.text(dx, 0.985, txt, transform=axa.get_xaxis_transform(),
                 ha=ha, va="top", fontsize=6.5, color=INK)

    legend_above(axa, ncol=3, handles=[c_loss, c_tok, c_ex],
                 labels=["Validation loss", "Token accuracy", "Exact-step rate"])
    panel_label(axa, "a")

    # ---- panel b: controlled A/B ----------------------------------------- #
    xb = np.arange(2)
    wb = 0.34
    b1 = axb.bar(xb - wb / 2, t1, wb, color=BLUE, label="Top-1", zorder=2)
    b4 = axb.bar(xb + wb / 2, t4, wb, color=GREEN, label="Top-4", zorder=2)
    for xi, vi in zip(xb - wb / 2, t1):
        axb.text(xi, vi + 1.6, f"{vi:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    for xi, vi in zip(xb + wb / 2, t4):
        axb.text(xi, vi + 1.6, f"{vi:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK)

    def bracket(x0, x1, y, text, color):
        axb.plot([x0, x0, x1, x1], [y - 2.2, y, y, y - 2.2], color=color, lw=0.6,
                 solid_capstyle="butt", clip_on=False)
        axb.text((x0 + x1) / 2, y + 1.4, text, ha="center", va="bottom",
                 fontsize=6.5, color=color)

    bracket(xb[0] - wb / 2, xb[1] - wb / 2, 80, f"+{d1:.1f} pp", BLUE)
    bracket(xb[0] + wb / 2, xb[1] + wb / 2, 92, f"+{d4:.1f} pp", GREEN)

    axb.set_ylim(0, 100)
    axb.set_yticks([0, 20, 40, 60, 80, 100])
    axb.set_ylabel("Accuracy (%)")
    axb.set_xticks(xb)
    axb.set_xticklabels(["L5\n2,000 steps", "L5\n16,500 steps"], fontsize=7, linespacing=1.15)
    axb.set_xlim(-0.62, 1.62)
    axb.tick_params(axis="x", length=2.5)
    clean_spines(axb)
    legend_above(axb, ncol=2, handles=[b1, b4], labels=["Top-1", "Top-4"])
    panel_label(axb, "b")

    path = out / "fig3.png"
    save_exact(fig, path, W_DOUBLE, 80.0)
    plt.close(fig)
    print(f"fig3  curve points = {len(steps)} ({steps[0]}..{steps[-1]}); "
          f"loss {loss[0]:.4f}->{loss[-1]:.4f}, exact {exact[0]:.2f}->{exact[-1]:.2f}")
    print(f"      A/B suite_120 top1 {t1[0]:.2f}->{t1[1]:.2f} (d={d1:+.2f}), "
          f"top4 {t4[0]:.2f}->{t4[1]:.2f} (d={d4:+.2f})")
    return path


# --------------------------------------------------------------------------- #
# fig4 - physical-boundary audit, single column 89 x 70 mm
# --------------------------------------------------------------------------- #
def fig4(out: Path) -> Path:
    # Manual audit of data/splits/blind_suite_c_fukuyama_120.jsonl (all 120 items
    # inspected by hand).  Not stored in paper_data.json; hard-coded on purpose.
    audit = [
        ("Empty reagent fields", 78.3),
        ("Product heavy atoms\nabsent from input", 41.7),
        ("Substrate > 35\nheavy atoms", 7.5),
        ("Contains a\ntransition metal", 2.5),
    ]
    labels = [a[0] for a in audit]
    vals = [a[1] for a in audit]
    y = np.arange(len(audit))[::-1]

    fig = plt.figure()
    ax = fig.add_axes((0.44, 0.145, 0.545, 0.80))
    ax.barh(y, vals, height=0.50, color=BLUE, zorder=2)
    for yi, vi in zip(y, vals):
        ax.text(vi + 1.6, yi, f"{vi:.1f}%", va="center", ha="left",
                fontsize=6.5, color=INK)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7, linespacing=1.15)
    ax.set_xlim(0, 95)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xlabel("Share of audited reactions (%)")
    ax.set_ylim(-0.58, 3.48)
    ax.tick_params(axis="y", length=0, pad=2.5)
    ax.tick_params(axis="x", length=2.5)
    clean_spines(ax)

    panel_label(ax, "a", x=-0.70)  # left of the long bar labels = panel block corner
    path = out / "fig4.png"
    save_exact(fig, path, W_SINGLE, 70.0)
    plt.close(fig)
    print("fig4  " + "; ".join(f"{lab.splitlines()[0]} {v:.1f}%" for lab, v in audit))
    return path


# --------------------------------------------------------------------------- #
# self-check
# --------------------------------------------------------------------------- #
def self_check(paths: dict[str, Path]) -> None:
    targets = {"fig1": W_DOUBLE, "fig2": W_DOUBLE, "fig3": W_DOUBLE, "fig4": W_SINGLE}
    print("\nself-check")
    print(f"  {'file':6s} {'px':>12s} {'mm (w x h)':>20s} {'dpi':>6s}  width target")
    rows = []
    for name, p in paths.items():
        wpx, hpx = _png_size(p)
        with Image.open(p) as im:
            dpi = im.info.get("dpi", (0, 0))[0]
        wmm, hmm = wpx / DPI * 25.4, hpx / DPI * 25.4
        rows.append((name, p, wpx, hpx, wmm, hmm, dpi))
        print(f"  {name:6s} {wpx:5d} x {hpx:4d}  {wmm:7.2f} x {hmm:6.2f}   {dpi:5.1f}"
              f"   {targets[name]:.1f} mm")

    assert set(paths) == {"fig1", "fig2", "fig3", "fig4"}, "missing figure(s)"
    for name, p, wpx, hpx, wmm, hmm, dpi in rows:
        assert abs(float(dpi) - DPI) < 0.5, f"{name}: dpi={dpi}, expected {DPI}"
        tol = 1.0
        assert abs(wmm - targets[name]) <= tol, (
            f"{name}: width {wmm:.2f} mm outside {targets[name]:.0f}+-{tol:.0f} mm")
        assert H_MIN <= hmm <= H_MAX, f"{name}: height {hmm:.2f} mm outside {H_MIN}-{H_MAX} mm"
        assert p.stat().st_size > 20_000, f"{name}: file looks empty ({p.stat().st_size} B)"
    print("  all widths within +-1 mm of the Nature column width; all dpi == 300; "
          f"heights within {H_MIN:.0f}-{H_MAX:.0f} mm -> OK")


def main() -> None:
    apply_style()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    data = load_data()

    print(f"data: {DATA_P}  (ablation rows = {len(data['ablation'])}, "
          f"replicates = {len(data['replicates'])}, l5_curve points = {len(data['l5_curve'])})")
    resolved = matplotlib.font_manager.findfont(
        matplotlib.font_manager.FontProperties(family=["sans-serif"])
    )
    print(f"style: font stack = {mpl.rcParams['font.sans-serif']} -> resolved {resolved}")

    paths = {
        "fig1": fig1(data, OUTDIR),
        "fig2": fig2(data, OUTDIR),
        "fig3": fig3(data, OUTDIR),
        "fig4": fig4(OUTDIR),
    }
    self_check(paths)
    print("\nwrote:")
    for name, p in paths.items():
        print(f"  {name}: {p}")


if __name__ == "__main__":
    main()