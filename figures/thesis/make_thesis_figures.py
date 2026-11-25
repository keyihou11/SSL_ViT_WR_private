"""
Figures for the thesis (Chapters 3-4). Every number plotted here is copied from the
corresponding thesis table or results.log; the source is named next to each block so a
reader can check it. Run:

    python figures/thesis/make_thesis_figures.py [fig_name ...]

Writes <name>.pdf (vector, for \\includegraphics) and <name>.png (preview) next to this file.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.dirname(HERE)
ICDAR_TEST = "/home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/test_binary/ScriptNet-HistoricalWI-2017-binarized"
ICDAR_TRAIN = "/home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/train_binary/icdar2017-training-binary"
BULLINGER = "/home/atuin/b292dc/b292dc24/SSL_ViT_WR_data/bullingerdb/bullingerdb-wr"

TEXTWIDTH = 5.9  # inches, ~15 cm single-column body

# Reference categorical order (dataviz palette, light mode), fixed per entity across figures.
C = {
    "fg_vlad": "#2a78d6",    # blue
    "softtopk": "#eb6834",   # orange
    "fg_sum": "#1baf7a",     # aqua
    "cls_sum": "#eda100",    # yellow
    "cls_vlad": "#6250d6",   # violet
    "cls_soft": "#e87ba4",   # magenta
    "paper": "#52514e",      # reference, neutral ink
}
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8985"
GRID = "#e4e3df"
HW = "#2a78d6"
BG = "#b9b8b2"
GOOD = "#1baf7a"
BAD = "#e34948"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.unicode_minus": False,
    "axes.formatter.use_mathtext": True,
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "lines.linewidth": 1.6,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


def panel_label(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=INK)


def repel(ys, gap):
    """Spread label y-positions apart by at least `gap`, keeping their order and mean."""
    order = np.argsort(ys)
    out = np.array(ys, float)[order]
    for _ in range(200):
        moved = False
        for i in range(1, len(out)):
            d = out[i] - out[i - 1]
            if d < gap:
                shift = (gap - d) / 2
                out[i - 1] -= shift; out[i] += shift; moved = True
        if not moved:
            break
    res = np.empty_like(out); res[order] = out
    return res


def load_binary(path):
    """Binarized pages store ink as white on black; return ink-black-on-white uint8."""
    img = Image.open(path).convert("L")
    if np.asarray(img).mean() < 128:
        img = ImageOps.invert(img)
    return np.asarray(img)


# ---------------------------------------------------------------------------------------------
def fig_datasets():
    """Sec. 4.2: one page per dataset (same height) and a 2x zoom of the boxed region."""
    src = os.path.join(FIG, "slide_datasets")
    sets = [  # key, title, subtitle, zoom box (x0, y0, w, h) in page-image pixels
        ("historicalwi", "Historical-WI", "1,182 train / 3,600 test pages\n394 / 720 writers, dense manuscripts",
         (90, 640, 560, 280)),
        ("bullingerdb", "BullingerDB", "4,396 train / 16,502 test pages\n164 / 632 writers, 16th-c. letters",
         (200, 420, 560, 280)),
        ("formwr", "FormWR", "88,286 train / 291,891 test pages\nsparse handwriting on printed forms",
         (30, 130, 560, 280)),
    ]
    pages = [Image.open(os.path.join(src, f"{k}_page.png")) for k, *_ in sets]
    widths = [p.width for p in pages]
    fig = plt.figure(figsize=(TEXTWIDTH, 4.9))
    gs = fig.add_gridspec(2, 3, height_ratios=[2.9, 1.0], hspace=0.24, wspace=0.06, width_ratios=widths)
    for j, ((key, title, sub, (x0, y0, w, h)), page) in enumerate(zip(sets, pages)):
        cm = "gray" if page.mode == "L" else None
        a = fig.add_subplot(gs[0, j])
        a.imshow(page, cmap=cm, vmin=0, vmax=255)
        a.add_patch(Rectangle((x0, y0), w, h, fill=False, ec=BAD, lw=1.0))
        a.set_title(title, fontsize=9.5, pad=3)
        a.text(0.5, -0.015, sub, transform=a.transAxes, ha="center", va="top", fontsize=7, color=INK2)
        b = fig.add_subplot(gs[1, j])
        b.imshow(page.crop((x0, y0, x0 + w, y0 + h)), cmap=cm, vmin=0, vmax=255)
        for ax, col in ((a, MUTED), (b, BAD)):
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_color(col); sp.set_linewidth(0.8)
    save(fig, "fig_datasets")


# ---------------------------------------------------------------------------------------------
def fig_pipeline():
    """Sec. 3.1: page -> windows -> FG tokens -> ViT -> VLAD -> PCA-whitening -> retrieval."""
    page_file = "366-IMG_MAX_1032144.jpg"
    page = load_binary(os.path.join(ICDAR_TEST, page_file))
    H, W = page.shape
    ink = page < 128
    # pick the inkiest 224 window on the stride-224 grid
    best, pos = -1, (0, 0)
    for y in range(0, H - 224, 224):
        for x in range(0, W - 224, 224):
            n = ink[y:y + 224, x:x + 224].sum()
            if n > best:
                best, pos = n, (y, x)
    wy, wx = pos
    win = page[wy:wy + 224, wx:wx + 224]
    tok = ink[wy:wy + 224, wx:wx + 224].reshape(14, 16, 14, 16).sum(axis=(1, 3)) >= 10

    fig = plt.figure(figsize=(TEXTWIDTH, 2.25))
    # axes in figure coords: [x0, y0, w, h]
    ax_page = fig.add_axes([0.00, 0.10, 0.15, 0.78])
    ax_win = fig.add_axes([0.185, 0.24, 0.15, 0.50])
    ax_vit = fig.add_axes([0.37, 0.24, 0.10, 0.50])
    ax_desc = fig.add_axes([0.505, 0.20, 0.17, 0.58])
    ax_vlad = fig.add_axes([0.705, 0.20, 0.11, 0.58])
    ax_ret = fig.add_axes([0.845, 0.06, 0.155, 0.86])
    for ax in fig.axes:
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)

    # (1) page + stride grid
    ax_page.imshow(page, cmap="gray", vmin=0, vmax=255)
    for y in range(0, H, 224):
        ax_page.axhline(y, color=C["fg_vlad"], lw=0.25, alpha=0.7)
    for x in range(0, W, 224):
        ax_page.axvline(x, color=C["fg_vlad"], lw=0.25, alpha=0.7)
    ax_page.add_patch(Rectangle((wx, wy), 224, 224, fill=False, ec=BAD, lw=1.2))
    ax_page.set_xlim(0, W); ax_page.set_ylim(H, 0)
    ax_page.set_title("page, windows\n224$\\times$224, stride $S$", fontsize=7.5, pad=2)

    # (2) window with FG tokens
    ov = np.zeros((224, 224, 4))
    m = np.kron(tok, np.ones((16, 16))).astype(bool)
    ov[m] = matplotlib.colors.to_rgba(C["softtopk"], 0.35)
    ax_win.imshow(win, cmap="gray", vmin=0, vmax=255)
    ax_win.imshow(ov)
    for k in range(0, 225, 16):
        ax_win.axhline(k - 0.5, color=MUTED, lw=0.2); ax_win.axvline(k - 0.5, color=MUTED, lw=0.2)
    for s in ax_win.spines.values():
        s.set_visible(True); s.set_color(BAD); s.set_linewidth(1.2)
    ax_win.set_title(f"14$\\times$14 tokens\n{tok.sum()} FG ($\\geq t_{{fg}}$ ink px)", fontsize=7.5, pad=2)

    # (3) ViT box
    ax_vit.set_xlim(0, 1); ax_vit.set_ylim(0, 1)
    ax_vit.add_patch(FancyBboxPatch((0.05, 0.05), 0.9, 0.9, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="#eef3fb", ec=C["fg_vlad"], lw=1.0))
    ax_vit.text(0.5, 0.62, "ViT-S/16", ha="center", va="center", fontsize=8.5)
    ax_vit.text(0.5, 0.36, "AttMask SSL\n(frozen)", ha="center", va="center", fontsize=6.5, color=INK2)
    ax_vit.set_title("encoder", fontsize=7.5, pad=2)

    # (4) descriptor space with codebook (schematic)
    rng = np.random.default_rng(3)
    cents = np.array([[0.2, 0.7], [0.55, 0.85], [0.8, 0.45], [0.35, 0.25], [0.7, 0.12]])
    cols = [C["fg_vlad"], C["softtopk"], C["fg_sum"], C["cls_sum"], C["cls_vlad"]]
    for c, col in zip(cents, cols):
        pts = c + 0.065 * rng.standard_normal((14, 2))
        ax_desc.scatter(pts[:, 0], pts[:, 1], s=5, color=col, alpha=0.75, lw=0)
        for p in pts[:3]:
            ax_desc.annotate("", xy=p, xytext=c, arrowprops=dict(arrowstyle="-|>", lw=0.5, color=col,
                                                                  mutation_scale=4))
        ax_desc.scatter(*c, s=34, marker="X", color=col, ec="white", lw=0.6, zorder=3)
    ax_desc.set_xlim(0, 1); ax_desc.set_ylim(0, 1)
    for s in ax_desc.spines.values():
        s.set_visible(True); s.set_color(GRID)
    ax_desc.set_title("FG tokens $x_t\\in\\mathbb{R}^{384}$\nk-means codebook, residuals", fontsize=7.5, pad=2)

    # (5) VLAD vector -> PCA
    ax_vlad.set_xlim(0, 1); ax_vlad.set_ylim(0, 1)
    for i, col in enumerate(cols):
        ax_vlad.add_patch(Rectangle((0.08, 0.9 - (i + 1) * 0.11), 0.3, 0.095, fc=col, ec="white", lw=0.8))
    ax_vlad.text(0.23, 0.30, "$\\vdots$", ha="center", fontsize=9)
    ax_vlad.text(0.23, 0.05, "$K\\cdot 384$\n$=38400$", ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax_vlad.annotate("", xy=(0.62, 0.62), xytext=(0.42, 0.62),
                     arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK2, mutation_scale=7))
    ax_vlad.add_patch(Rectangle((0.66, 0.42), 0.26, 0.4, fc="#d9d8d3", ec="white", lw=0.8))
    ax_vlad.text(0.79, 0.36, "384", ha="center", va="top", fontsize=6.5, color=INK2)
    ax_vlad.set_title("VLAD $\\rightarrow$\nPCA-whiten", fontsize=7.5, pad=2)

    # (6) retrieval list from the real ranking (query writer 366, top hits same writer)
    tiles = os.path.join(FIG, "slide_why_wr")
    items = [("query_writer366.png", INK, "query"), ("A_same_writer366.png", GOOD, "#1"),
             ("C_same_writer366.png", GOOD, "#2"), ("B_other_writer42.png", BAD, "#5")]
    ax_ret.set_xlim(0, 4); ax_ret.set_ylim(0, 1.25); ax_ret.set_aspect("auto")
    for i, (f, col, lab) in enumerate(items):
        im = np.asarray(Image.open(os.path.join(tiles, f)).convert("L"))
        x0 = i * 1.0 + 0.06
        ax_ret.imshow(im, cmap="gray", vmin=0, vmax=255, extent=(x0, x0 + 0.88, 0.1, 1.1), zorder=1)
        ax_ret.add_patch(Rectangle((x0, 0.1), 0.88, 1.0, fill=False, ec=col, lw=1.2, zorder=2))
        ax_ret.text(x0 + 0.44, 0.04, lab, ha="center", va="top", fontsize=6.5, color=INK2)
    ax_ret.set_title("cosine ranking\n(green = same writer)", fontsize=7.5, pad=2)

    # arrows between stages (figure coords)
    for x0, x1 in [(0.152, 0.183), (0.338, 0.368), (0.472, 0.503), (0.677, 0.703), (0.818, 0.843)]:
        fig.add_artist(FancyArrowPatch((x0, 0.49), (x1, 0.49), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=8, lw=0.9, color=INK2))
    save(fig, "fig_pipeline")


# ---------------------------------------------------------------------------------------------
def fig_stride():
    """Tables 4.1-4.2 + paper-protocol stride-224 run: mAP vs inference stride, two backbones."""
    # stride-128 baseline (Table 4.2); stride-32 paper-protocol runs (results.log of
    # paperstride32_baseline_final_paperproto_stride{224,56}); paper: Raven et al. Sec. 5.4.
    data = {
        "stride-128 training, 100 ep": {
            "FG VLAD": (77.13, 78.79), "Soft Top-$k$ VLAD": (77.47, 79.98),
            "FG Sum": (71.98, 74.92), "CLS Sum": (72.49, 75.18)},
        "stride-32 training, 20 ep (paper-aligned)": {
            "FG VLAD": (79.18, 80.01), "Soft Top-$k$ VLAD": (79.63, 80.75),
            "FG Sum": (75.09, 77.55), "CLS Sum": (77.22, 78.69)},
    }
    col = {"FG VLAD": C["fg_vlad"], "Soft Top-$k$ VLAD": C["softtopk"], "FG Sum": C["fg_sum"],
           "CLS Sum": C["cls_sum"]}
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.5), sharey=True)
    for ax, (title, d), lab in zip(axes, data.items(), "ab"):
        names = list(d)
        L = repel([d[n][0] for n in names], 0.55)
        R = repel([d[n][1] for n in names], 0.55)
        for name, ly, ry in zip(names, L, R):
            a, b = d[name]
            ax.plot([0, 1], [a, b], color=col[name], marker="o", ms=4.5, mec="white", mew=0.8)
            ax.text(1.06, ry, f"{name}  {b:.2f}", va="center", fontsize=7, color=INK)
            ax.text(-0.06, ly, f"{a:.2f}", va="center", ha="right", fontsize=7, color=INK2)
        if lab == "b":
            ax.plot([0, 1], [81.1, 82.6], color=C["paper"], ls="--", lw=1.1, marker="s", ms=3.5)
            ax.text(1.06, 82.6, "paper FG VLAD  82.6", va="center", fontsize=7, color=INK2)
            ax.text(-0.06, 81.1, "81.1", va="center", ha="right", fontsize=7, color=INK2)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["$S=224$", "$S=56$"])
        ax.set_xlim(-0.45, 1.9)
        ax.set_title(title, fontsize=8.5)
        ax.grid(axis="x", visible=False)
        panel_label(ax, f"({lab})", x=0.0)
    axes[0].set_ylabel("test mAP (%), PCA$_{384}$")
    axes[0].set_ylim(70.5, 83.5)
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig_stride")


# ---------------------------------------------------------------------------------------------
def fig_whitening():
    """Sec. 4.3.1: PrePCA -> PCA384, stride-128 baseline at S=56 (baseline_nosigreg_e100_bs64_stride56)."""
    rows = [  # name, PrePCA, PCA, colour key
        ("FG Soft Top-$k$ VLAD", 72.07, 79.98, "softtopk"),
        ("FG VLAD", 73.00, 78.79, "fg_vlad"),
        ("CLS Sum", 65.97, 75.18, "cls_sum"),
        ("FG Sum", 61.38, 74.92, "fg_sum"),
        ("CLS VLAD", 65.94, 55.43, "cls_vlad"),
        ("CLS Soft Top-$k$ VLAD", 62.80, 54.31, "cls_soft"),
    ]
    fig, ax = plt.subplots(figsize=(TEXTWIDTH * 0.75, 2.3))
    for i, (n, a, b, k) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([a, b], [y, y], color=GRID, lw=3, solid_capstyle="round", zorder=1)
        ax.scatter(a, y, s=30, facecolor="white", edgecolor=C[k], lw=1.4, zorder=3)
        ax.scatter(b, y, s=34, color=C[k], ec="white", lw=0.8, zorder=3)
        d = b - a
        ax.text(max(a, b) + 0.8, y, f"{d:+.1f}", va="center", fontsize=7.5,
                color=INK if d > 0 else BAD)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlabel("test mAP (%)")
    ax.set_xlim(52, 84)
    ax.grid(axis="y", visible=False)
    ax.scatter([], [], s=30, facecolor="white", edgecolor=INK2, label="before PCA")
    ax.scatter([], [], s=30, color=INK2, label="after PCA-whitening (384)")
    ax.legend(loc="upper left", frameon=False, handletextpad=0.3)
    save(fig, "fig_whitening")


# ---------------------------------------------------------------------------------------------
def fig_sigreg():
    """Sec. 4.3.2: (a) lambda sweep, stride-128 training, S=224; (b) Tables 4.4/4.5 repeated evals."""
    lam = np.array([3e-5, 1e-4, 3e-4, 1e-3])
    vlad = np.array([77.55, 77.78, 78.07, 76.60])
    soft = np.array([78.18, 78.21, 78.26, 76.94])
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.45), gridspec_kw={"width_ratios": [1.15, 1]})
    for y, base, sd, k, name in [(vlad, 77.10, 0.06, "fg_vlad", "FG VLAD"),
                                 (soft, 77.49, 0.04, "softtopk", "Soft Top-$k$")]:
        a.axhspan(base - sd, base + sd, color=C[k], alpha=0.12, lw=0)
        a.axhline(base, color=C[k], ls="--", lw=0.9)
        a.plot(lam, y, color=C[k], marker="o", ms=4.5, mec="white", mew=0.8, label=name)
    a.set_xscale("log")
    a.set_xticks(lam); a.set_xticklabels(["3e-5", "1e-4", "3e-4", "1e-3"])
    a.minorticks_off()
    a.set_xlabel("SIGReg weight $\\lambda_{\\mathrm{sig}}$")
    a.set_ylabel("test mAP (%)")
    a.set_title("stride-128 training, $S=224$", fontsize=8.5)
    panel_label(a, "(a)", x=0.0)

    # (b) paper-aligned, n=4 evaluations each (Table 4.5)
    models = ["baseline", "$\\lambda_{\\mathrm{sig}}{=}10^{-4}$", "$\\lambda_{\\mathrm{sig}}{=}3{\\times}10^{-5}$"]
    m_v = [80.05, 80.61, 80.49]; s_v = [0.04, 0.07, 0.13]
    m_s = [80.86, 81.18, 81.20]; s_s = [0.09, 0.04, 0.11]
    x = np.arange(3)
    b.errorbar(x - 0.12, m_v, yerr=s_v, fmt="o", color=C["fg_vlad"], ms=4.5, mec="white", capsize=2.5,
               label="FG VLAD")
    b.errorbar(x + 0.12, m_s, yerr=s_s, fmt="o", color=C["softtopk"], ms=4.5, mec="white", capsize=2.5,
               label="Soft Top-$k$")
    b.axhline(82.6, color=C["paper"], ls=":", lw=1)
    b.text(2.35, 82.55, "paper 82.6", fontsize=6.5, color=INK2, va="top", ha="right")
    b.set_xticks(x); b.set_xticklabels(models)
    b.set_xlim(-0.5, 2.5); b.set_ylim(79.8, 82.8)
    b.grid(axis="x", visible=False)
    b.set_title("stride-32 training, paper protocol, $S=56$", fontsize=8.5)
    panel_label(b, "(b)", x=0.0)
    h = [matplotlib.lines.Line2D([], [], color=C["fg_vlad"], marker="o", mec="white", label="FG VLAD"),
         matplotlib.lines.Line2D([], [], color=C["softtopk"], marker="o", mec="white", label="Soft Top-$k$ VLAD"),
         matplotlib.lines.Line2D([], [], color=INK2, ls="--", lw=0.9, label="baseline ($\\pm$1 s.d. band)"),
         matplotlib.lines.Line2D([], [], color=C["paper"], ls=":", lw=1, label="Raven et al. (2024)")]
    fig.tight_layout(w_pad=1.2, rect=(0, 0.08, 1, 1))
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    save(fig, "fig_sigreg")


# ---------------------------------------------------------------------------------------------
def fig_clustervicreg():
    """Table 4.7 as a dot plot, deltas vs baseline."""
    rows = [("Baseline", 78.31, 79.45), ("Mixed", 71.50, 73.18), ("Hybrid", 68.59, 71.67),
            ("Learnable weights", 68.48, None), ("Fully cluster-wise", 54.63, 50.72)]
    fig, ax = plt.subplots(figsize=(TEXTWIDTH * 0.75, 2.0))
    for i, (n, v, s) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.scatter(v, y + 0.1, s=30, color=C["fg_vlad"], ec="white", lw=0.8, zorder=3,
                   label="FG VLAD" if i == 0 else None)
        if s is not None:
            ax.scatter(s, y - 0.1, s=30, color=C["softtopk"], ec="white", lw=0.8, zorder=3,
                       label="Soft Top-$k$ VLAD" if i == 0 else None)
        if i:
            ax.text(min(v, s or v) - 0.8, y, f"{v - rows[0][1]:+.1f}", ha="right", va="center", fontsize=7,
                    color=BAD)
    ax.axvline(rows[0][1], color=C["fg_vlad"], ls="--", lw=0.8)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlabel("test mAP (%), PCA-whitened")
    ax.set_xlim(44, 82)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "fig_clustervicreg")


# ---------------------------------------------------------------------------------------------
def fig_formwr():
    """Sec. 4.5: (a) Stage 1 -> Stage 2 (Table 4.14), (b) where the effective gate weight goes (Table 4.16)."""
    rows = [("X-VLAD $N$=4", 67.86, 72.74, C["fg_vlad"]), ("X-VLAD $N$=16", 67.64, 72.26, C["cls_vlad"]),
            ("SuperVLAD", 66.63, 71.47, C["softtopk"]), ("GhostVLAD", 64.50, 68.18, C["fg_sum"]),
            ("Gated VLAD $\\rho$=1.0", 62.24, 67.09, C["cls_sum"]),
            ("Gated VLAD $\\rho$=0.5", 62.24, 53.51, BAD)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.6), gridspec_kw={"width_ratios": [1.1, 1]})
    R = repel([r[2] for r in rows], 1.35)
    for (n, s1, s2, col), ry in zip(rows, R):
        a.plot([0, 1], [s1, s2], color=col, marker="o", ms=4.5, mec="white", mew=0.8)
        a.text(1.06, ry, f"{n}  {s2:.2f}", va="center", fontsize=6.8, color=INK)
    a.set_xticks([0, 1]); a.set_xticklabels(["Stage 1\n(patches)", "Stage 2\n(full page)"])
    a.set_xlim(-0.2, 2.15); a.set_ylabel("validation mAP (%)")
    a.grid(axis="x", visible=False)
    panel_label(a, "(a)", x=0.0)

    # (b) per-descriptor keep prob vs share of total weight, Stage 2, rho=0.5 (300-page subset)
    n_hw, n_bg = 407812, 7789151
    labels = ["share of\ndescriptors", "mean $p^{\\mathrm{keep}}_i$", "share of effective\naggregation weight"]
    hw_desc = n_hw / (n_hw + n_bg)
    eff_hw = 1 - 0.926
    y = np.arange(3)[::-1]
    # stacked horizontal bars for shares; for p_keep show two dots
    b.barh(y[0], hw_desc, color=HW, height=0.42)
    b.barh(y[0], 1 - hw_desc, left=hw_desc, color=BG, height=0.42)
    b.barh(y[2], eff_hw, color=HW, height=0.42)
    b.barh(y[2], 1 - eff_hw, left=eff_hw, color=BG, height=0.42)
    b.scatter([0.7033], [y[1]], s=36, color=HW, ec="white", zorder=3)
    b.scatter([0.1169], [y[1]], s=36, color=BG, ec="white", zorder=3)
    b.plot([0.1169, 0.7033], [y[1]] * 2, color=GRID, lw=3, zorder=1)
    b.text(hw_desc + 0.02, y[0], f"HW {hw_desc:.1%}", va="center", fontsize=7, color=INK)
    b.text(eff_hw + 0.02, y[2], f"HW {eff_hw:.1%} / BG 92.6%", va="center", fontsize=7, color=INK)
    b.text(0.7033, y[1] + 0.28, "HW 0.70", ha="center", fontsize=7, color=INK)
    b.text(0.1169, y[1] + 0.28, "BG 0.12", ha="center", fontsize=7, color=INK)
    b.set_yticks(y); b.set_yticklabels(labels)
    b.set_xlim(0, 1); b.set_ylim(-0.6, 2.7)
    b.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    b.grid(axis="y", visible=False)
    b.set_title("Gated VLAD $\\rho$=0.5, Stage 2", fontsize=8.5)
    from matplotlib.patches import Patch
    b.legend(handles=[Patch(color=HW, label="handwriting (HW)"), Patch(color=BG, label="background (BG)")],
             frameon=False, loc="upper center", fontsize=7, bbox_to_anchor=(0.45, -0.13), ncol=2)
    panel_label(b, "(b)", x=0.0)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_formwr")


# ---------------------------------------------------------------------------------------------
def fig_bullinger_dist():
    """Sec. 4.2.2: pages per writer, computed from the released filenames (writer = 1st token)."""
    from collections import Counter

    def counts(d, sep):
        return np.array(sorted(Counter(f.split(sep)[0] for f in os.listdir(d)).values(), reverse=True))

    series = [("BullingerDB train (164 writers)", counts(os.path.join(BULLINGER, "train"), "_"), C["softtopk"]),
              ("BullingerDB test (632 writers)", counts(os.path.join(BULLINGER, "test"), "_"), C["fg_vlad"]),
              ("Historical-WI train (394 writers)", counts(ICDAR_TRAIN, "-"), C["fg_sum"])]

    def gini(c):
        c = np.sort(c); n = len(c)
        return (2 * np.arange(1, n + 1) - n - 1).dot(c) / (n * c.sum())

    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.4))
    for name, c, col in series:
        r = np.arange(1, len(c) + 1) / len(c)
        a.step(r, c, where="post", color=col, label=name)
        cs = np.concatenate([[0], np.cumsum(np.sort(c)) / c.sum()])
        b.plot(np.linspace(0, 1, len(cs)), cs, color=col, label=f"{name.split(' (')[0]}: Gini {gini(c):.2f}")
        print(name, len(c), c.sum(), "median", np.median(c), "max", c.max(), "gini", round(gini(c), 3))
    a.set_yscale("log")
    a.set_xlabel("writer rank (fraction of writers)")
    a.set_ylabel("pages per writer")
    a.legend(frameon=False, fontsize=6.8, loc="upper right")
    panel_label(a, "(a)", x=0.0)
    b.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=":")
    b.set_xlabel("cumulative fraction of writers")
    b.set_ylabel("cumulative fraction of pages")
    b.legend(frameon=False, fontsize=6.8, loc="upper left")
    panel_label(b, "(b)", x=0.0)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_bullinger_dist")


# ---------------------------------------------------------------------------------------------
# Chapter 3 method schematics (no measured numbers; every symbol refers to an equation in Ch. 3)
# ---------------------------------------------------------------------------------------------
def _blank(ax, xlim, ylim):
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def _box(ax, x, y, w, h, text, fc="#f4f3ef", ec=MUTED, fs=7.5, color=INK, lw=0.9, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color)


def _arrow(ax, p0, p1, color=INK2, lw=0.9, ls="-", ms=8):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color,
                                 linestyle=ls, shrinkA=0, shrinkB=0))


def fig_objectives():
    """Sec. 3.2: where each label-free auxiliary objective attaches along the representation path."""
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 2.75))
    _blank(ax, (-0.08, 13.05), (0, 5.9))
    main = C["fg_vlad"]
    obj_fc, obj_ec = "#fdf0ea", C["softtopk"]
    w, h, y = 1.95, 0.95, 2.45
    xs = [0.0, 2.2, 4.4, 6.6, 8.8, 11.0]
    labels = ["two global crops\n$c_1, c_2$ of a page", "ViT-S/16\nstudent",
              "patch tokens\n$h_i\\in\\mathbb{R}^{384}$", "FG tokens\n($\\geq t_{\\mathrm{fg}}$ ink px)",
              "assignment\n+ residuals $v_k$", "VLAD\n(retrieval)"]
    for i, (x, t) in enumerate(zip(xs, labels)):
        last = i == len(xs) - 1
        _box(ax, x, y, w, h, t, fc="#eef3fb" if not last else "#dfe9f8", ec=main, lw=1.0 if not last else 1.4,
             fs=6.6)
        if i:
            _arrow(ax, (xs[i - 1] + w + 0.03, y + h / 2), (x - 0.03, y + h / 2), color=main)

    def attach(x_box, pos, text, ref, x_off=0.0, wdt=1.95):
        """Objective pill above (pos='up') or below (pos='down') a main box, joined by a dashed line."""
        cx = x_box + w / 2 + x_off
        if pos == "up":
            py = 4.15
            ax.plot([x_box + w / 2, cx], [y + h, py], color=obj_ec, lw=0.8, ls=(0, (2, 1.5)))
        else:
            py = 0.55
            ax.plot([x_box + w / 2, cx], [y, py + 0.85], color=obj_ec, lw=0.8, ls=(0, (2, 1.5)))
        _box(ax, cx - wdt / 2, py, wdt, 0.85, f"{text}\n({ref})", fc=obj_fc, ec=obj_ec, fs=6.3)

    attach(xs[1], "up", "CLS / patch-head\nSIGReg", "Sec. 3.3", x_off=-0.45, wdt=2.25)
    attach(xs[3], "up", "raw-FG\nSIGReg", "Sec. 3.3", x_off=-1.15, wdt=1.85)
    attach(xs[3], "up", "local VICReg,\nmutual-NN pairs", "Sec. 3.4.2", x_off=0.95, wdt=2.15)
    attach(xs[4], "up", "Cluster-VICReg\n(4 variants)", "Sec. 3.5", x_off=1.55, wdt=2.05)
    # crop-level consistency acts on the FG mean, a side branch below the FG tokens
    mx = xs[3] + 0.2
    _box(ax, mx, 0.62, 1.55, 0.7, "FG mean $z^{(c)}$\n(Eq. 3.7)", fc="#f4f3ef", ec=MUTED, fs=6.3)
    _arrow(ax, (xs[3] + w / 2, y - 0.02), (mx + 0.775, 1.34), color=MUTED, lw=0.8)
    _box(ax, mx - 2.55, 0.55, 2.15, 0.85, "crop-level VICReg\n(Sec. 3.4.1)", fc=obj_fc, ec=obj_ec, fs=6.3)
    ax.plot([mx - 0.4, mx], [0.97, 0.97], color=obj_ec, lw=0.8, ls=(0, (2, 1.5)))

    # direction of increasing alignment with the retrieval descriptor
    ax.annotate("", xy=(12.9, 0.2), xytext=(9.3, 0.2),
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8, mutation_scale=8))
    ax.text(11.1, 0.32, "closer to the retrieval descriptor", ha="center", va="bottom", fontsize=6.3, color=INK2)
    ax.text(0.0, 5.85, "orange: auxiliary objective (training only)", ha="left", va="top", fontsize=6.3,
            color=obj_ec)
    ax.text(0.0, 1.85, "blue: representation path", ha="left", va="top", fontsize=6.3, color=main)
    save(fig, "fig_objectives")


def fig_softtopk():
    """Sec. 3.6.1: hard nearest-centre assignment (Eq. 3.68) vs Soft Top-k assignment (Eq. 3.72)."""
    cents = np.array([[0.22, 0.70], [0.55, 0.82], [0.80, 0.52], [0.30, 0.25], [0.68, 0.18], [0.52, 0.47]])
    cols = [C["fg_vlad"], C["softtopk"], C["fg_sum"], C["cls_sum"], C["cls_vlad"], C["cls_soft"]]
    # x sits just on the blue side of the blue/magenta boundary; x2 is a small shift across it
    mid = (cents[0] + cents[5]) / 2
    dirn = (cents[0] - cents[5]) / np.linalg.norm(cents[0] - cents[5])
    x, x2 = mid + 0.022 * dirn, mid - 0.022 * dirn
    assert np.argmin(((cents - x) ** 2).sum(1)) == 0 and np.argmin(((cents - x2) ** 2).sum(1)) == 5
    k, alpha = 3, 40.0                  # 2-D toy scale; the thesis uses k=5, alpha=10 on 384-d tokens

    g = np.linspace(0, 1, 400)
    gx, gy = np.meshgrid(g, g)
    lab = np.argmin(((np.stack([gx, gy], -1)[..., None, :] - cents) ** 2).sum(-1), -1)
    cmap = matplotlib.colors.ListedColormap([matplotlib.colors.to_rgba(c, 0.10) for c in cols])

    fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.75))
    for ax in axs:
        _blank(ax, (0, 1), (0, 1))
        ax.set_aspect("equal")
        ax.imshow(lab, origin="lower", extent=(0, 1, 0, 1), cmap=cmap, interpolation="nearest")
        ax.contour(gx, gy, lab, levels=np.arange(len(cents)) + 0.5, colors=MUTED, linewidths=0.5)
        for c, col in zip(cents, cols):
            ax.scatter(*c, s=55, marker="X", color=col, ec="white", lw=0.7, zorder=4)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(GRID)

    d2 = ((cents - x) ** 2).sum(1)
    # (a) hard: x and its perturbed copy x' land in different cells
    a = axs[0]
    for p, ls, name in ((x, "-", "$x_t$"), (x2, "--", "$x_t'$")):
        j = np.argmin(((cents - p) ** 2).sum(1))
        a.annotate("", xy=p, xytext=cents[j], arrowprops=dict(arrowstyle="-|>", lw=1.3, color=cols[j],
                                                              ls=ls, mutation_scale=8))
        a.scatter(*p, s=16, color=INK, zorder=5)
        off = np.array([-0.075, 0.02]) if name == "$x_t$" else np.array([0.03, -0.05])
        a.text(*(p + off), name, fontsize=8, color=INK, zorder=6,
               bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.4))
    a.set_title("(a) hard VLAD: one centre per descriptor", fontsize=8, pad=3)
    a.text(0.5, -0.04, "a small shift ($x_t\\to x_t'$) changes the receiving block",
           transform=a.transAxes, ha="center", va="top", fontsize=6.8, color=INK2)

    # (b) soft top-k: residuals to the k nearest centres, width ~ weight
    b = axs[1]
    nn = np.argsort(d2)[:k]
    wts = np.exp(-alpha * d2[nn]); wts /= wts.sum()
    for j, wj in zip(nn, wts):
        b.annotate("", xy=x, xytext=cents[j], arrowprops=dict(arrowstyle="-|>", lw=0.6 + 3.2 * wj,
                                                              color=cols[j], mutation_scale=7 + 6 * wj))
        # label next to the centre end of the arrow, pushed away from x
        u = (cents[j] - x) / np.linalg.norm(cents[j] - x)
        lp = cents[j] + 0.085 * u
        b.text(lp[0], lp[1], f"$a_{{tj}}={wj:.2f}$", fontsize=6.8, color=cols[j], ha="center", va="center",
               bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5), zorder=6)
    b.scatter(*x, s=16, color=INK, zorder=5)
    b.text(x[0] - 0.075, x[1] + 0.02, "$x_t$", fontsize=8, color=INK, zorder=6,
           bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.4))
    b.set_title(f"(b) Soft Top-$k$ VLAD ($k={k}$ shown)", fontsize=8, pad=3)
    b.text(0.5, -0.04, "residuals $x_t-c_j$ weighted by $\\mathrm{softmax}(-\\alpha\\|x_t-c_j\\|^2)$",
           transform=b.transAxes, ha="center", va="top", fontsize=6.8, color=INK2)
    fig.tight_layout(w_pad=1.0)
    print("soft weights", dict(zip((nn + 1).tolist(), np.round(wts, 3).tolist())))
    save(fig, "fig_softtopk")


def fig_gatedvlad():
    """Sec. 3.6.2: Gated VLAD data flow (Eqs. 3.82-3.91) and the effect of the retention floor rho."""
    fig = plt.figure(figsize=(TEXTWIDTH, 2.6))
    ax = fig.add_axes([0.0, 0.0, 0.72, 1.0])
    _blank(ax, (0, 10.6), (0, 5.2))
    blue, orange = C["fg_vlad"], C["softtopk"]
    fs = 6.4
    _box(ax, 0.0, 2.0, 1.35, 1.1, "descriptor\n$x_i\\in\\mathbb{R}^D$", fc="#f4f3ef", fs=fs)
    # assignment branch
    _box(ax, 1.8, 3.25, 2.25, 1.3, "$d^2_{ik}=\\|x_i-c_k\\|^2$\nlearnable $c_k$", fc="#eef3fb", ec=blue, fs=fs)
    _box(ax, 4.4, 3.25, 2.45, 1.3, "top-$k$ nearest $c_k$\nsoftmax$(-\\alpha\\, d^2_{ik})\\to a_{ik}$\n$\\alpha$ learnable",
         fc="#eef3fb", ec=blue, fs=fs)
    # gate branch
    _box(ax, 1.8, 0.5, 2.25, 1.3, "softmax$(W_g x_i+b_g)$\n(1 keep, $g$ discard)\n$\\to p_i^{\\mathrm{keep}}$",
         fc="#fdf0ea", ec=orange, fs=fs)
    _box(ax, 4.4, 0.5, 2.45, 1.3, "$\\mathrm{keep}_i=$\n$(1-\\rho)+\\rho\\,p_i^{\\mathrm{keep}}$",
         fc="#fdf0ea", ec=orange, fs=fs)
    # merge
    _box(ax, 7.25, 1.75, 3.3, 1.6,
         "$v_k=\\sum_i a_{ik}\\,\\mathrm{keep}_i\\,(x_i-c_k)$\nintra-norm, signed $\\sqrt{\\cdot}$, $\\ell_2$\n$\\to v\\in\\mathbb{R}^{KD}$",
         fc="#f4f3ef", fs=fs)
    _arrow(ax, (1.37, 2.8), (1.78, 3.8)); _arrow(ax, (1.37, 2.3), (1.78, 1.25))
    _arrow(ax, (4.07, 3.9), (4.38, 3.9), color=blue); _arrow(ax, (4.07, 1.15), (4.38, 1.15), color=orange)
    _arrow(ax, (6.87, 3.75), (7.23, 3.0), color=blue); _arrow(ax, (6.87, 1.3), (7.23, 2.1), color=orange)
    ax.text(4.3, 4.72, "where $x_i$ contributes (assignment)", ha="center", fontsize=fs, color=blue)
    ax.text(4.3, 0.02, "how strongly $x_i$ contributes (gate)", ha="center", fontsize=fs, color=orange)
    ax.text(0.0, 5.1, "(a)", fontsize=9, color=INK, va="top")

    # (b) retention floor: keep_i as a function of p_keep
    b = fig.add_axes([0.795, 0.22, 0.2, 0.62])
    p = np.linspace(0, 1, 50)
    for rho, col, ls, lab in ((0.5, orange, "-", "$\\rho=0.5$"), (1.0, INK2, "--", "$\\rho=1$")):
        b.plot(p, (1 - rho) + rho * p, color=col, ls=ls, lw=1.4, label=lab)
    b.axhspan(0.5, 1.0, color=orange, alpha=0.08, lw=0)
    b.set_xlim(0, 1); b.set_ylim(0, 1.05)
    b.set_xticks([0, 0.5, 1]); b.set_yticks([0, 0.5, 1])
    b.set_xlabel("$p_i^{\\mathrm{keep}}$", labelpad=1); b.set_ylabel("$\\mathrm{keep}_i$", labelpad=1)
    b.legend(frameon=False, loc="lower right", fontsize=6.8, handlelength=1.6)
    b.text(0.97, 0.53, "floor $1-\\rho$", fontsize=6.3, color=orange, va="bottom", ha="right")
    b.set_title("(b) retention floor", fontsize=8, pad=3)
    save(fig, "fig_gatedvlad")


def fig_xvlad():
    """Sec. 3.6.4: X-VLAD data flow (Eqs. 3.104-3.109), drawn in the style of fig_gatedvlad."""
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 2.85))
    _blank(ax, (-0.05, 13.0), (-0.35, 5.6))
    blue, orange = C["fg_vlad"], C["softtopk"]
    fs = 6.4
    _box(ax, 0.0, 2.15, 1.35, 1.1, "descriptor\n$x_i\\in\\mathbb{R}^D$", fc="#f4f3ef", fs=fs)
    rows = [(4.15, "1"), (2.35, "2"), (0.15, "N")]
    h = 1.15
    for y, n in rows:
        _box(ax, 1.9, y, 2.25, h, f"$z_i^{{({n})}}=P^{{({n})}}x_i$\n$P^{{({n})}}\\in\\mathbb{{R}}^{{d\\times D}}$",
             fc="#eef3fb", ec=blue, fs=fs)
        _box(ax, 4.55, y, 2.55, h,
             f"softmax over $s^{{({n})}}_{{i,m}}$\n(1 keep, $g$ discard)\n$\\to a^{{({n})}}_{{i,0}}$",
             fc="#fdf0ea", ec=orange, fs=fs)
        _box(ax, 7.5, y, 2.25, h, f"$v^{{({n})}}=\\Sigma_i\\, a^{{({n})}}_{{i,0}}\\,z_i^{{({n})}}$\n$\\ell_2\\to\\hat v^{{({n})}}\\in\\mathbb{{R}}^d$",
             fc="#f4f3ef", fs=fs)
        yc = y + h / 2
        _arrow(ax, (1.37, 2.7), (1.88, yc))
        _arrow(ax, (4.17, yc), (4.53, yc), color=blue)
        _arrow(ax, (7.12, yc + 0.15), (7.48, yc + 0.15), color=orange)
        # discard modes leave the head
        _arrow(ax, (5.825, y), (5.825, y - 0.32), color=MUTED, ls=(0, (2, 1.5)), ms=6)
        ax.text(5.9, y - 0.2, "discarded", fontsize=5.4, color=MUTED, ha="left", va="center")
        _arrow(ax, (9.77, yc), (10.28, 2.7))
    ax.text(5.8, 1.72, "$\\vdots$", fontsize=10, color=MUTED, ha="center", va="center")
    _box(ax, 10.3, 1.85, 2.6, 1.7,
         "$v=[\\hat v^{(1)};\\dots;\\hat v^{(N)}]$\n$\\in\\mathbb{R}^{Nd}$, $\\ell_2$-norm.\n(no centres $c_k$,\nno residuals)",
         fc="#f4f3ef", fs=fs)
    ax.text(1.9 + 2.25 / 2, 5.45, "projection per head", ha="center", fontsize=fs, color=blue)
    ax.text(4.55 + 2.55 / 2, 5.45, "keep / discard", ha="center", fontsize=fs, color=orange)
    ax.text(7.5 + 2.25 / 2, 5.45, "pool kept share", ha="center", fontsize=fs, color=INK2)
    save(fig, "fig_xvlad")


def fig_cluster_weights():
    """Sec. 3.5.5: what the learnable cluster weights converge to (run 3920768, beta=0.5, T_w=1, lambda_w=0.01).
    (a) per-epoch max weight / normalised entropy from the training log; (b) per valid cluster, mean
    L_inv,k vs applied w_k, replayed with the final student + centroids on 40 fresh batches of 128
    (data/extract_ch3_fig_data.py, job 5058340)."""
    import json
    ep = json.load(open(os.path.join(HERE, "data", "clustervic_learn_epoch_stats.json")))
    z = np.load(os.path.join(HERE, "data", "cluster_weights.npz"))
    n = int(z["n_steps"]); vs = z["valid_steps"]; m = vs > 0
    inv = z["inv_sum"][m] / vs[m]; w = z["w_sum"][m] / vs[m]; spc = z["samples"][m] / vs[m]
    M = float(np.mean(z["M"]))
    top = int(np.argmax(w))
    blue, orange = C["fg_vlad"], C["softtopk"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.45), gridspec_kw=dict(width_ratios=[1, 1.1]))
    e = np.arange(1, len(ep) + 1)
    a.plot(e, [d["cluster_vicreg_weight_max"] for d in ep], color=orange, lw=1.4, label="largest weight $w_k$")
    a.plot(e, [d["cluster_vicreg_weight_entropy"] for d in ep], color=blue, lw=1.4,
           label="normalised entropy of $w$")
    a.axhline(0.5 + 0.5 / M, color=orange, ls="--", lw=0.9)
    a.text(98, 0.5 + 0.5 / M + 0.03, f"bound $0.5+0.5/M$ (Eq. 3.56)", fontsize=6.3, color=orange, ha="right")
    a.axhline(1 / M, color=MUTED, ls=":", lw=0.9)
    a.text(98, 1 / M + 0.03, f"uniform $1/M$, $M\\approx{M:.0f}$", fontsize=6.3, color=MUTED, ha="right")
    a.set_xlim(0, 100); a.set_ylim(0, 1.05)
    a.set_xlabel("epoch"); a.set_ylabel("value")
    a.legend(frameon=False, fontsize=6.5, loc="lower left", bbox_to_anchor=(0.2, 0.1))
    panel_label(a, "(a)", x=0.0)

    rest = np.arange(len(w)) != top
    b.scatter(inv[rest], w[rest], s=6 + spc[rest] * 0.45, color=MUTED, alpha=0.75, lw=0)
    b.scatter(inv[top], w[top], s=6 + spc[top] * 0.45, color=orange, lw=0, zorder=3)
    b.annotate("one cluster takes the\nwhole learned share", xy=(inv[top], w[top]),
               xytext=(inv[top] + 0.3, 0.13), fontsize=6.3, color=orange,
               arrowprops=dict(arrowstyle="-|>", color=orange, lw=0.8, mutation_scale=7))
    b.axhline(0.5 / M, color=MUTED, ls=":", lw=0.9)
    b.text(1.0, 0.5 / M * 1.25, "$(1-\\beta)\\,\\bar w_k=0.5/M$", fontsize=6.3, color=MUTED, ha="right",
           transform=matplotlib.transforms.blended_transform_factory(b.transAxes, b.transData))
    b.set_yscale("log"); b.set_ylim(0.012, 0.9)
    b.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5]); b.set_yticklabels(["0.02", "0.05", "0.1", "0.2", "0.5"])
    b.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    b.set_xlabel("mean invariance loss $\\mathcal{L}_{\\mathrm{inv},k}$ (Eq. 3.59)")
    b.set_ylabel("applied weight $w_k$")
    b.text(0.98, 0.97, f"{int(m.sum())} of $K={len(vs)}$ clusters\never valid; marker size\n$\\propto$ valid samples per step",
           transform=b.transAxes, fontsize=6.0, color=INK2, ha="right", va="top")
    panel_label(b, "(b)", x=0.0)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_cluster_weights")


def fig_local_mnn():
    """Sec. 3.4.2: real mutual-nearest-neighbour matches (Eqs. 3.12-3.13) between the two global crops of one
    training window, stride-128 bs128 control student (no aux loss), FG threshold 1 ink pixel, top-32 cap as in training
    (data/extract_ch3_fig_data.py, job 5058340)."""
    from matplotlib.patches import ConnectionPatch, Rectangle
    z = np.load(os.path.join(HERE, "data", "local_mnn.npz"))
    blue, orange = C["fg_vlad"], C["softtopk"]
    fig = plt.figure(figsize=(TEXTWIDTH, 2.75))
    a1 = fig.add_axes([0.01, 0.12, 0.36, 0.8]); a2 = fig.add_axes([0.45, 0.12, 0.36, 0.8])
    for ax, img, fg, lab in ((a1, z["img1"], z["fg1"], "crop $c_1$"), (a2, z["img2"], z["fg2"], "crop $c_2$")):
        ink = img > 0.5 if img.mean() < 0.5 else img < 0.5
        ax.imshow(1 - ink.astype(float), cmap="gray", vmin=0, vmax=1, extent=(0, 224, 224, 0))
        for p in np.nonzero(fg)[0]:
            r, c = divmod(int(p), 14)
            ax.add_patch(Rectangle((c * 16, r * 16), 16, 16, fc=blue, alpha=0.10, ec="none"))
        ax.set_xlim(0, 224); ax.set_ylim(224, 0); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(GRID)
        ax.set_title(f"{lab}: $N_c={int(fg.sum())}$ FG patches", fontsize=7.5, pad=3)
    ctr = lambda p: ((int(p) % 14) * 16 + 8, (int(p) // 14) * 16 + 8)
    sel = set(zip(z["sel_rows"].tolist(), z["sel_cols"].tolist()))
    for r, c in zip(z["mnn_rows"], z["mnn_cols"]):
        chosen = (int(r), int(c)) in sel
        fig.add_artist(ConnectionPatch(ctr(r), ctr(c), "data", "data", axesA=a1, axesB=a2,
                                       color=orange if chosen else MUTED, lw=0.6 if chosen else 0.3,
                                       alpha=0.9 if chosen else 0.3, zorder=5 if chosen else 4))
    nm, ns = len(z["mnn_rows"]), len(z["sel_rows"])
    txt = (f"this window\n  mutual NN pairs: {nm}\n  used by the loss: {ns}\n\n"
           f"average over {len(z['n1'])} windows\n  FG patches: {z['n1'].mean():.0f} / {z['n2'].mean():.0f}\n"
           f"  mutual NN pairs: {z['mnn'].mean():.0f}\n  used by the loss: {z['sel'].mean():.0f}")
    fig.text(0.835, 0.52, txt, fontsize=6.5, color=INK2, va="center", ha="left", family="serif")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=orange, lw=1.2, label="matched pair in $\\mathcal{M}$ (top 32 by similarity)"),
                        Line2D([], [], color=MUTED, lw=0.8, label="other mutual nearest neighbours"),
                        Rectangle((0, 0), 1, 1, fc=blue, alpha=0.25, label="foreground patch")],
               loc="lower center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.42, -0.02))
    save(fig, "fig_local_mnn")


def fig_learned_whitening():
    """Sec. 4.6.1 / Table 4.17: effect of PCA whitening on the Stage 2 learned aggregators,
    Historical-WI (ResNet18, Table 4.8) vs FormWR (Tables 4.14/4.15)."""
    rows = [("GhostVLAD", (39.39, 45.88), (68.18, 63.88), C["fg_sum"]),
            ("SuperVLAD", (48.09, 54.14), (71.47, 63.05), C["softtopk"]),
            ("X-VLAD $N$=16", (50.83, 55.21), (72.26, 65.94), C["cls_vlad"]),
            ("X-VLAD $N$=4", (47.27, 51.40), (72.74, 63.11), C["fg_vlad"])]
    fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.5))
    for ax, idx, title in ((axs[0], 1, "Historical-WI"), (axs[1], 2, "FormWR")):
        vals = [r[idx] for r in rows]
        for (name, *_ , col), (a0, a1) in zip(rows, vals):
            ax.plot([0, 1], [a0, a1], color=col, marker="o", ms=4.5, mec="white", mew=0.8, lw=1.6)
        lo = min(min(v) for v in vals); hi = max(max(v) for v in vals)
        gap = 0.075 * (hi - lo)
        ax.set_ylim(lo - 2.2 * gap, hi + 2.2 * gap)
        R = repel([v[1] for v in vals], gap)
        L = repel([v[0] for v in vals], gap)
        for (name, *_ , col), (a0, a1), ry, ly in zip(rows, vals, R, L):
            ax.text(1.06, ry, f"{name}  {a1:.2f}", va="center", fontsize=6.6, color=INK)
            ax.text(-0.06, ly, f"{a0:.2f}", va="center", ha="right", fontsize=6.6, color=INK2)
        d = np.mean([v[1] - v[0] for v in vals])
        ax.set_title(f"{title}: mean change {d:+.2f}", fontsize=8, pad=3)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["raw", "+ whitening"])
        ax.set_xlim(-0.35, 2.05)
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("Stage 2 mAP (%)")
    panel_label(axs[0], "(a)", x=0.0); panel_label(axs[1], "(b)", x=0.0)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_learned_whitening")


def fig_sigreg_divergence():
    """Sec. 4.3.2: stride-32 training (6,838 steps/epoch, peak lr 0.002) with raw-FG SIGReg, first three
    epochs, parsed from the job logs (baseline 3865887; lambda 3e-4 4658906; 1e-4 4658909; 3e-5 4662403-05).
    Logged every 10 steps; curves smoothed with a 15-point moving average."""
    z = np.load(os.path.join(HERE, "data", "sigreg_s32_curves.npz"))
    runs = [("baseline", "baseline", MUTED), ("3e-5", "$\\lambda_{\\mathrm{sig}}=3{\\times}10^{-5}$", C["fg_sum"]),
            ("1e-4", "$\\lambda_{\\mathrm{sig}}=10^{-4}$", C["fg_vlad"]),
            ("3e-4", "$\\lambda_{\\mathrm{sig}}=3{\\times}10^{-4}$", BAD)]
    sm = lambda y, w=15: np.convolve(y, np.ones(w) / w, mode="valid")
    spe = 6838
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.4))
    for key, lab, col in runs:
        st = z[f"{key}_step"]; v = z[f"{key}_vals"]
        ibot = v[:, 1] + v[:, 2]
        a.plot(sm(st) / spe, sm(ibot), color=col, lw=1.2, label=lab)
        if key != "baseline":
            b.plot(sm(st) / spe, sm(v[:, 3]), color=col, lw=1.2, label=lab)
    st = z["3e-4_step"]; xn = st[-1] / spe
    for ax in (a, b):
        ax.axvline(xn, color=BAD, ls=":", lw=0.9)
        ax.set_xlim(0, 3); ax.set_xlabel("epoch")
    a.text(xn + 0.05, 7.6, "NaN loss,\ntraining stops", color=BAD, fontsize=6.3, va="top")
    a.set_ylabel("iBOT loss $L_{\\mathrm{iBOT}}$")
    b.set_ylabel("SIGReg statistic $L_{\\mathrm{SIGReg}}$"); b.set_yscale("log")
    a.legend(frameon=False, fontsize=6.4, loc="upper right", bbox_to_anchor=(1.0, 0.7))
    panel_label(a, "(a)", x=0.0); panel_label(b, "(b)", x=0.0)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_sigreg_divergence")


def fig_retrieval_examples():
    """Sec. 4.3.1: qualitative top-5 retrieval on the Historical-WI test set with the final paper-aligned model
    (stride-32 training, reference protocol, S=56, Soft Top-k VLAD, PCA-whitened to 384; PCA re-fitted, so
    mAP 80.74 / Top-1 91.22 instead of 80.75 / 91.06). Data: data/retrieval_ranking.npz."""
    from PIL import Image, ImageOps
    from matplotlib.patches import Rectangle
    z = np.load(os.path.join(HERE, "data", "retrieval_ranking.npz"), allow_pickle=True)
    lab, top, sim, ap, paths = z["labels"], z["top10"], z["sim10"], z["ap"], z["paths"]
    skip = {"1888", "3116"}                      # possible annotation inconsistency (Appendix A.5)
    ok = np.array([str(l) not in skip and all(str(lab[j]) not in skip for j in top[i, :5]) for i, l in enumerate(lab)])
    corr = lab[top] == lab[:, None]
    rng = np.random.default_rng(3)
    def pick(mask):
        idx = np.nonzero(mask & ok)[0]
        return int(rng.choice(idx))
    rows = [("(a) success", pick((ap == 1) & corr[:, :4].all(1))),
            ("(b) partial", pick(corr[:, 0] & (ap > 0.4) & (ap < 0.7))),
            ("(c) failure", pick(~corr[:, 0] & (sim[:, 0] > 0.55)))]
    H = 260
    def thumb(pth):
        im = ImageOps.invert(Image.open(str(pth)).convert("L"))
        return np.asarray(im.resize((int(im.width * H / im.height), H), Image.LANCZOS))
    fig, axs = plt.subplots(3, 6, figsize=(TEXTWIDTH, 4.9), gridspec_kw=dict(wspace=0.08, hspace=0.42))
    green, red = C["fg_sum"], BAD
    for r, (desc, q) in enumerate(rows):
        cells = [(q, None)] + [(int(j), k) for k, j in enumerate(top[q, :5])]
        for c, (j, k) in enumerate(cells):
            ax = axs[r, c]; img = thumb(paths[j])
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([])
            col = INK if k is None else (green if lab[j] == lab[q] else red)
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_color(col); sp.set_linewidth(2.0 if k is not None else 1.2)
            if k is None:
                ax.set_title(f"query, AP {ap[q]:.3f}" if ap[q] < 0.01 else f"query, AP {ap[q]:.2f}", fontsize=6.6, pad=2, color=INK)
            else:
                ax.set_title(f"#{k + 1}  cos {sim[q, k]:.2f}", fontsize=6.6, pad=2, color=col)
        axs[r, 0].set_ylabel(desc, fontsize=7.2, color=INK, labelpad=3)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(fc="white", ec=green, lw=2, label="same writer"),
                        Patch(fc="white", ec=red, lw=2, label="different writer")],
               loc="lower center", ncol=2, frameon=False, fontsize=6.8, bbox_to_anchor=(0.5, -0.01))
    print("queries", [(d, str(lab[q]), round(float(ap[q]), 3)) for d, q in rows])
    save(fig, "fig_retrieval_examples")


def fig_clustervicreg_stats():
    """Sec. 3.5 / Table 3.1: over which (page, cluster) entries each VICReg term is pooled."""
    rng = np.random.default_rng(7)
    Bn, Kn = 6, 8
    active = rng.random((Bn, Kn)) < 0.62          # m_{b,k}: cluster active in both crops (Eq. 3.25)
    active[:, 2] = [1, 0, 1, 1, 0, 1]
    pal = [C["fg_vlad"], C["softtopk"], C["fg_sum"], C["cls_sum"], C["cls_vlad"], C["cls_soft"],
           "#1aa3b8", "#9c6b30"]
    one = "#7d7c78"
    variants = [("Mixed", "global", "global"), ("Fully cluster-wise", "cluster", "cluster"),
                ("Hybrid", "cluster", "global")]
    fig, axs = plt.subplots(2, 3, figsize=(TEXTWIDTH, 3.0), gridspec_kw=dict(hspace=0.35, wspace=0.12))
    for j, (name, inv, vc) in enumerate(variants):
        for i, mode in enumerate((inv, vc)):
            ax = axs[i, j]
            _blank(ax, (-0.6, Kn - 0.4), (-0.6, Bn - 0.4))
            ax.set_aspect("equal")
            ax.invert_yaxis()
            for b in range(Bn):
                for k in range(Kn):
                    if active[b, k]:
                        col = pal[k] if mode == "cluster" else one
                        ax.add_patch(Rectangle((k - 0.42, b - 0.42), 0.84, 0.84, fc=col, ec="white", lw=0.5,
                                               alpha=0.85))
                    else:
                        ax.add_patch(Rectangle((k - 0.42, b - 0.42), 0.84, 0.84, fc="white", ec=GRID, lw=0.5))
            if mode == "cluster":
                for k in range(Kn):
                    ax.add_patch(Rectangle((k - 0.5, -0.5), 1.0, Bn, fill=False, ec=pal[k], lw=0.6))
            else:
                ax.add_patch(Rectangle((-0.5, -0.5), Kn, Bn, fill=False, ec=one, lw=0.9))
            if j == 0:
                ax.text(-0.9, (Bn - 1) / 2, ["invariance", "variance /\ncovariance"][i], rotation=90,
                        ha="right", va="center", fontsize=7.5, color=INK)
            if i == 0:
                ax.set_title(name, fontsize=8, pad=3)
            sub = "one pool over all active entries" if mode == "global" else "one pool per cluster $k$"
            ax.text((Kn - 1) / 2, Bn - 0.25, sub, ha="center", va="top", fontsize=6.4, color=INK2)
    axs[1, 1].text((Kn - 1) / 2, Bn + 0.75, "$N_k\\leq B$ rows per $384\\times384$ covariance",
                   ha="center", va="top", fontsize=6.4, color=BAD)
    fig.text(0.53, 0.955, "columns: clusters $k$;  rows: pages $b$ in the batch;  white: $m_{b,k}=0$",
             ha="center", fontsize=6.8, color=INK2)
    save(fig, "fig_clustervicreg_stats")


def fig_sigreg_projection():
    """Sec. 3.3: 1-D random projections of LayerNorm'd FG tokens vs N(0,1), the quantity SIGReg
    regularizes (Eq. 3.4). Data: data/sigreg_projections.npz, 24,000 test FG tokens (300 pages x 80) per
    model, stride-224 features, 256 shared random directions. mAP: single evaluations from the stride-128 lambda sweep (Fig. 4.x(a)), all three from
    the same protocol (FG VLAD, S=224), not the 5-eval means of Table 4.4."""
    from scipy.stats import norm
    z = np.load(os.path.join(HERE, "data", "sigreg_projections.npz"))
    models = [("baseline", "baseline", MUTED, "77.13"),
              ("lam3e-4", "SIGReg $\\lambda_{\\mathrm{sig}}=3{\\times}10^{-4}$", C["fg_vlad"], "78.07"),
              ("lam1e-3", "SIGReg $\\lambda_{\\mathrm{sig}}=10^{-3}$", C["softtopk"], "76.60")]
    ks_b = z["baseline_ks"]
    j = int(np.argmin(abs(ks_b[:8] - np.median(ks_b))))  # a direction typical for the baseline
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.3), gridspec_kw=dict(width_ratios=[1.15, 1]))
    bins = np.linspace(-4, 4, 61)
    for key, lab, col, _ in models[:2]:
        a.hist(z[f"{key}_proj"][:, j], bins=bins, density=True, histtype="stepfilled", alpha=0.35, color=col, lw=0)
        a.hist(z[f"{key}_proj"][:, j], bins=bins, density=True, histtype="step", color=col, lw=1.0,
               label=f"{lab.replace('SIGReg ', '')}, KS {z[f'{key}_ks'][j]:.3f}")
    g = np.linspace(-4, 4, 200)
    a.plot(g, norm.pdf(g), color=INK, lw=1.0, ls="--", label="$\\mathcal{N}(0,1)$")
    a.set_xlabel("projection $u^\\top z$ on one random direction $u$")
    a.set_ylabel("density")
    a.set_xlim(-4, 4); a.set_ylim(0, 0.62)
    a.legend(frameon=False, fontsize=6.3, loc="upper left", handlelength=1.4)
    panel_label(a, "(a)", x=0.0)
    # (b) KS distance over all 256 directions, one strip per model, with retrieval mAP
    kmax = max(z[f"{m[0]}_ks"].max() for m in models)
    for y, (key, lab, col, mapv) in enumerate(models[::-1]):
        ks = z[f"{key}_ks"]
        jit = (np.random.default_rng(y).random(ks.size) - 0.5) * 0.38
        b.scatter(ks, y + jit, s=3, color=col, alpha=0.55, lw=0)
        b.plot([np.median(ks)] * 2, [y - 0.27, y + 0.27], color=INK, lw=1.3)
    b.set_yticks(range(3))
    b.set_yticklabels([f"{m[1]}\nmAP {m[3]}" for m in models[::-1]], fontsize=6.6)
    b.set_xlim(0, kmax * 1.03)
    b.set_xlabel("KS distance to $\\mathcal{N}(0,1)$")
    b.grid(axis="y", visible=False)
    panel_label(b, "(b)", x=0.0)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_sigreg_projection")


def fig_supervised_pipeline():
    """Sec. 3.6.2: supervised two-stage training of the learned aggregators (Eqs. 3.92-3.96)."""
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 2.75))
    _blank(ax, (0, 13.0), (0, 6.0))
    blue, orange = C["fg_vlad"], C["softtopk"]
    fs = 6.4
    # writer-balanced batch
    wcols = [C["fg_vlad"], C["softtopk"], C["fg_sum"], C["cls_vlad"]]
    ax.text(1.15, 5.75, "writer-balanced batch", ha="center", va="top", fontsize=fs, color=INK)
    for r, col in enumerate(wcols):
        for c in range(3):
            ax.add_patch(Rectangle((0.2 + c * 0.62, 4.6 - r * 0.78), 0.5, 0.66, fc="white", ec=col, lw=1.1))
            for l in range(3):
                ax.plot([0.27 + c * 0.62, 0.63 + c * 0.62], [5.1 - r * 0.78 - l * 0.14] * 2, color=col, lw=0.6)
    ax.text(1.15, 1.55, "$\\vdots$", ha="center", fontsize=8, color=INK2)
    ax.text(1.15, 1.05, "$B/n_p=42$ writers\n$\\times$ $n_p=3$ pages", ha="center", va="top", fontsize=fs, color=INK2)
    # stage inputs
    _box(ax, 2.55, 3.55, 2.35, 1.4, "Stage 1\n$32{\\times}32$ patches\nfrom the HW mask", fc="#f4f3ef", fs=fs)
    _box(ax, 2.55, 0.95, 2.35, 1.4, "Stage 2\nfull page, tiled into\n$32{\\times}32$ windows", fc="#f4f3ef", fs=fs)
    _arrow(ax, (2.2, 4.0), (2.53, 4.2)); _arrow(ax, (2.2, 2.55), (2.53, 1.8))
    _arrow(ax, (3.72, 3.53), (3.72, 2.37), color=MUTED, lw=0.7, ls=(0, (2, 1.5)))
    ax.text(3.82, 2.95, "initialise\nfrom Stage 1", ha="left", va="center", fontsize=5.9, color=INK2)
    # backbone, aggregator, embedding
    _box(ax, 5.35, 2.25, 1.6, 1.5, "backbone\n$f_\\theta$\nResNet18$^{\\ast}$", fc="#eef3fb", ec=blue, fs=fs)
    _arrow(ax, (4.92, 4.15), (5.33, 3.25)); _arrow(ax, (4.92, 1.8), (5.33, 2.75))
    _box(ax, 7.35, 2.0, 2.0, 2.0, "aggregator $A_\\phi$\nGhostVLAD\nSuperVLAD\nX-VLAD\nGated VLAD", fc="#eef3fb", ec=blue, fs=fs)
    _arrow(ax, (6.97, 3.0), (7.33, 3.0))
    _box(ax, 9.75, 2.5, 1.2, 1.0, "$e_b$\n$\\ell_2$-norm.", fc="#f4f3ef", fs=fs)
    _arrow(ax, (9.37, 3.0), (9.73, 3.0))
    # losses
    _box(ax, 11.3, 3.4, 1.65, 1.25, "ArcFace\n$m=0.2$, $s=64$\n$C_w$ writers", fc="#fdf0ea", ec=orange, fs=fs)
    _box(ax, 11.3, 1.35, 1.65, 1.25, "batch-hard\ntriplet\n$\\times\\,\\lambda_{\\mathrm{tri}}=10$", fc="#fdf0ea", ec=orange, fs=fs)
    _arrow(ax, (10.97, 3.2), (11.28, 3.9), color=orange); _arrow(ax, (10.97, 2.8), (11.28, 2.1), color=orange)
    ax.text(12.12, 0.95, "$\\mathcal{L}=\\mathcal{L}_{\\mathrm{ArcFace}}+\\lambda_{\\mathrm{tri}}\\mathcal{L}_{\\mathrm{triplet}}$",
            ha="center", va="top", fontsize=fs, color=orange)
    ax.text(5.35, 0.55, "$^{\\ast}$Gated VLAD on Historical-WI (Table 4.9): SSL ViT-S/16 backbone, lr $10^{-5}$,\n"
            "new parameters ($c_k$, $\\log\\alpha$, gate, ArcFace) in separate parameter groups",
            ha="left", va="top", fontsize=5.9, color=INK2)
    save(fig, "fig_supervised_pipeline")


def fig_aggregators():
    """Sec. 3.6: where the contribution of ONE descriptor x_i goes in each aggregator.
    Bars are illustrative weights (Gated VLAD = Soft Top-k shares x keep=0.6, inside [0.5,1] for rho=0.5); filled = enters the page descriptor, hatched = discarded."""
    keep_col, drop_col = C["fg_vlad"], "#c9c8c2"
    panels = [
        ("hard VLAD", "residual $x_i-c_k$\nfixed $k$-means",
         [("$1$", 0), ("$2$", 0), ("$3$", 1.0), ("$4$", 0), ("$5$", 0), ("$6$", 0)], []),
        ("Soft Top-$k$ VLAD", "residual $x_i-c_k$\nfixed $k$-means",
         [("$1$", 0), ("$2$", .30), ("$3$", .55), ("$4$", 0), ("$5$", .15), ("$6$", 0)], []),
        ("GhostVLAD", "residual $x_i-c_k$\nlearned",
         [("$1$", .03), ("$2$", .15), ("$3$", .30), ("$4$", .04), ("$5$", .05), ("$6$", .03)], [("G", .40)]),
        ("X-VLAD", "projection $P^{(n)}x_i$\nlearned",
         [("h1", .70), ("h2", .20), ("h3", .90), ("h4", .50)], [("disc.", 0.0)]),
        ("Gated VLAD", "residual $x_i-c_k$\nlearned, $\\times\\,\\mathrm{keep}_i$",
         [("$1$", 0), ("$2$", .18), ("$3$", .33), ("$4$", 0), ("$5$", .09), ("$6$", 0)], [("sup.", .40)]),
    ]
    fig, axs = plt.subplots(1, 5, figsize=(TEXTWIDTH, 1.95), sharey=True, gridspec_kw=dict(wspace=0.12))
    for ax, (title, sub, kept, dropped) in zip(axs, panels):
        names = [n for n, _ in kept] + [n for n, _ in dropped]
        x = np.arange(len(names))
        ax.bar(x[:len(kept)], [v for _, v in kept], width=0.7, color=keep_col)
        if title == "X-VLAD":  # per head: keep share pooled, discard share dropped (stacked)
            kv = np.array([v for _, v in kept])
            ax.bar(x[:len(kept)], 1 - kv, bottom=kv, width=0.7, color="white", ec=drop_col, hatch="////", lw=0.6)
            names = names[:len(kept)]; x = x[:len(kept)]
        elif dropped:
            ax.bar(x[len(kept):], [v for _, v in dropped], width=0.7, color="white", ec=drop_col,
                   hatch="////", lw=0.6)
        ax.set_xticks(x); ax.set_xticklabels(names, fontsize=6.2)
        ax.set_ylim(0, 1.05); ax.set_yticks([0, 0.5, 1])
        ax.tick_params(axis="x", length=0, pad=1.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, fontsize=7.4, pad=3)
        ax.text(0.5, -0.24, sub, transform=ax.transAxes, ha="center", va="top", fontsize=6.0, color=INK2)
    axs[0].set_ylabel("share of $x_i$", fontsize=7)
    axs[0].text(0.5, -0.12, "output block $k$", transform=axs[0].transAxes, ha="center", va="top",
                fontsize=5.8, color=MUTED)
    axs[3].text(0.5, -0.12, "head $n$", transform=axs[3].transAxes, ha="center", va="top", fontsize=5.8,
                color=MUTED)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(fc=keep_col, label="enters the page descriptor"),
                        Patch(fc="white", ec=drop_col, hatch="////", label="discarded / suppressed")],
               loc="upper center", ncol=2, frameon=False, fontsize=6.6, bbox_to_anchor=(0.5, 1.09))
    save(fig, "fig_aggregators")


GATE_DIAG = "/home/woody/iwi5/iwi5390h/shared_cm1_data/_full_outputs/gate_diagnostics"
CM1_VAL = "/home/woody/iwi5/iwi5390h/shared_cm1_data/_full_root/cm1_final/val"
CM1_VAL_MASK = "/home/woody/iwi5/iwi5390h/shared_cm1_data/_full_root/cm1_final_masks/val"


def fig_gate_heatmap(page_idx=None):
    """Sec. 4.5.2: Gated VLAD gate on one FormWR validation page, from tools/diagnose_gate.py
    (writer-retrieval-at-scale; jobs 4652864 for rho=0.5 and 5057226 for rho=1.0, same 300 pages,
    seed 0). Maps are per token (8x8 px of the 1120x1568 model input)."""
    runs = {k: np.load(os.path.join(GATE_DIAG, k, "gate_heatmaps.npz"))
            for k in ("gatedvlad_s2", "gatedvlad_s2_rho1")}
    files = [str(f) for f in runs["gatedvlad_s2"]["files"]]
    assert files == [str(f) for f in runs["gatedvlad_s2_rho1"]["files"]], "heatmap pages differ"
    if page_idx is None:  # page with the most handwriting tokens among the dumped ones
        page_idx = int(np.argmax([(runs["gatedvlad_s2"][f"{i}_ink_map"] > 0.10).mean()
                                  for i in range(len(files))]))
    i = page_idx
    keep05 = runs["gatedvlad_s2"][f"{i}_keep_map"]          # applied keep, rho=0.5
    p05 = (keep05 - 0.5) / 0.5                               # raw softmax keep probability
    keep10 = runs["gatedvlad_s2_rho1"][f"{i}_keep_map"]     # rho=1: applied keep == p_keep
    ink = runs["gatedvlad_s2"][f"{i}_ink_map"]
    hw, bg = ink > 0.10, ink < 0.01                          # same token classes as the diagnostic

    page = Image.open(os.path.join(CM1_VAL, files[i])).convert("L").resize((1120, 1568), Image.BILINEAR)
    page = np.asarray(page)
    stem = os.path.splitext(files[i])[0]
    mpath = next(p for p in (os.path.join(CM1_VAL_MASK, stem + e) for e in (".png", ".jpg")) if os.path.isfile(p))
    mask = np.asarray(Image.open(mpath).convert("L").resize((1120, 1568), Image.NEAREST)) >= 128

    panels = [("(a) page, handwriting mask", None, None),
              ("(b) $p^{\\mathrm{keep}}_i$, $\\rho=0.5$", p05, None),
              ("(c) applied $\\mathrm{keep}_i$, $\\rho=0.5$", keep05, None),
              ("(d) $\\mathrm{keep}_i=p^{\\mathrm{keep}}_i$, $\\rho=1$", keep10, None)]
    fig, axs = plt.subplots(1, 4, figsize=(TEXTWIDTH, 2.55), gridspec_kw=dict(wspace=0.04))
    cmap = plt.get_cmap("magma")
    for ax, (title, m, _) in zip(axs, panels):
        _blank(ax, (0, 1120), (1568, 0))
        ax.imshow(page, cmap="gray", vmin=0, vmax=255, extent=(0, 1120, 1568, 0))
        if m is None:
            ov = np.zeros(mask.shape + (4,)); ov[mask] = matplotlib.colors.to_rgba(C["fg_vlad"], 0.55)
            ax.imshow(ov, extent=(0, 1120, 1568, 0))
        else:
            im = ax.imshow(m, cmap=cmap, vmin=0, vmax=1, alpha=0.82, extent=(0, 1120, 1568, 0),
                           interpolation="nearest")
            ax.text(0.5, -0.02, f"HW {m[hw].mean():.2f} / BG {m[bg].mean():.2f}", transform=ax.transAxes,
                    ha="center", va="top", fontsize=6.8, color=INK2)
        ax.set_title(title, fontsize=7.2, pad=3)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(GRID)
    cb = fig.colorbar(im, ax=axs[1:], fraction=0.025, pad=0.015)
    cb.ax.tick_params(labelsize=6.5); cb.outline.set_visible(False)
    axs[0].text(0.5, -0.02, f"HW tokens {hw.mean() * 100:.1f}\\%".replace("\\%", "%"), transform=axs[0].transAxes,
                ha="center", va="top", fontsize=6.8, color=INK2)
    print("page", files[i], "hw frac", round(float(hw.mean()), 4),
          "p05 hw/bg", round(float(p05[hw].mean()), 3), round(float(p05[bg].mean()), 3),
          "keep10 hw/bg", round(float(keep10[hw].mean()), 3), round(float(keep10[bg].mean()), 3))
    save(fig, "fig_gate_heatmap")


FIGS = {f.__name__: f for f in [fig_datasets, fig_pipeline, fig_stride, fig_whitening, fig_sigreg,
                                fig_clustervicreg, fig_formwr, fig_bullinger_dist,
                                fig_objectives, fig_softtopk, fig_gatedvlad, fig_clustervicreg_stats,
                                fig_gate_heatmap, fig_sigreg_projection, fig_supervised_pipeline,
                                fig_aggregators, fig_xvlad, fig_cluster_weights, fig_local_mnn, fig_learned_whitening, fig_sigreg_divergence, fig_retrieval_examples]}

if __name__ == "__main__":
    for name in (sys.argv[1:] or FIGS):
        FIGS[name]()
