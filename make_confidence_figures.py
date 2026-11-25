"""
Print-quality versions of the three retrieval-confidence figures used in the thesis appendix,
written as 300 dpi PNG plus vector PDF:

  hist_correct_vs_wrong   ICDAR17 top-1 similarity and z-score, Top-1 correct vs wrong
  openset_s1              ICDAR17 top-1 similarity with the writer in / removed from the gallery,
                          and BullingerDB pages queried against the ICDAR17 gallery
  signatures_1888_3116    signature crops of ICDAR17 writers 1888 and 3116 (full-resolution pages)

Inputs are the outputs of analyze_retrieval_confidence.py and build_ood_encodings.py; nothing is
re-extracted. The open-set panel refits the PCA, which is randomized: Top-1 of that ranking moved
from 90.19 to 90.53 between two refits, so the summary numbers it prints are worth comparing with
the ones quoted in the text.
"""
import argparse
import csv
import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_retrieval_confidence import (  # noqa: E402
    auroc, confidence_scores, embed, fig_histograms, fig_openset, ranking_metrics, similarity)

RUNS = "/home/atuin/b292dc/b292dc24/SSL_ViT_WR_runs/confidence"
ICDAR17_TEST = ("/home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/test_binary/"
                "ScriptNet-HistoricalWI-2017-binarized")
# (file, crop box as fractions of width/height: left, top, right, bottom)
SIGNATURES = [
    ("1888-IMG_MAX_924670.jpg", (0.55, 0.75, 1.0, 0.88)),
    ("1888-IMG_MAX_924676.jpg", (0.35, 0.74, 1.0, 0.90)),
    ("3116-IMG_MAX_965770.jpg", (0.50, 0.86, 0.98, 0.98)),
    ("3116-IMG_MAX_965783.jpg", (0.35, 0.85, 1.0, 1.0)),
]


def histograms(out, dpi):
    rows = list(csv.DictReader(open(os.path.join(
        RUNS, "icdar17_paperproto_stride56_pca384", "fg_VLAD_pca384", "queries.csv"))))
    scores = {k: np.array([float(r[k]) for r in rows]) for k in ("s1", "zscore")}
    correct = np.array([r["top1_correct"] == "1" for r in rows])
    fig_histograms(scores, correct, os.path.join(out, "hist_correct_vs_wrong.png"),
                   "fg_VLAD, PCA-whitened 384", dpi=dpi, pdf=True)


def openset(out, dpi):
    run = os.path.join(RUNS, "icdar17_stride224_vs_bullinger")
    data = np.load(os.path.join(run, "encodings.npz"), allow_pickle=True)
    docs = joblib.load(os.path.join(run, "encodings_docs.pkl"))
    labels = np.array([int(d.writer_id) for d in docs["test"]])
    _, (z, zood) = embed(data["fg_VLAD_train"], [data["fg_VLAD_test"], data["fg_VLAD_ood"]], 384)

    S = similarity(z, labels)
    correct, _, order, _ = ranking_metrics(S, labels)
    print(f"open-set panel: recomputed Top-1 {100 * correct.mean():.2f} (stride-224 run: 90.19)")
    present = confidence_scores(S, order, 4)["s1"]
    S_abs = similarity(z, labels, drop_same_writer=True)
    absent = confidence_scores(S_abs, np.argsort(-S_abs, axis=1), 4)["s1"]
    ood = (zood @ z.T).max(axis=1)
    print(f"  median s1: present {np.median(present):.3f}, removed {np.median(absent):.3f}, "
          f"BullingerDB {np.median(ood):.3f}")
    print(f"  AUROC present vs removed {auroc(present, absent):.3f}, present vs BullingerDB "
          f"{auroc(present, ood):.3f}, removed vs BullingerDB {auroc(absent, ood):.3f}")

    fig_openset({"writer in gallery": present, "writer removed from gallery": absent,
                 f"out of domain: {data['ood_name']}": ood},
                os.path.join(out, "openset_s1.png"), "fg_VLAD, PCA-whitened 384", dpi=dpi, pdf=True)


def signatures(out, dpi):
    fig, axes = plt.subplots(2, 2, figsize=(16, 7.5), facecolor="#FBFBF8")
    for ax, (name, (x0, y0, x1, y1)) in zip(axes.flat, SIGNATURES):
        img = ImageOps.invert(Image.open(os.path.join(ICDAR17_TEST, name)).convert("L"))  # ink white on black
        w, h = img.size
        ax.imshow(img.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))), cmap="gray",
                  interpolation="none")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"writer {name.split('-')[0]}  ·  {name}", fontsize=15, color="#1B2430", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "signatures_1888_3116.png"), dpi=dpi, facecolor="#FBFBF8")
    fig.savefig(os.path.join(out, "signatures_1888_3116.pdf"), dpi=dpi, facecolor="#FBFBF8")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                     "figures", "confidence"))
    p.add_argument("--dpi", type=int, default=300)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    plt.rcParams["pdf.fonttype"] = 42  # embed TrueType so the PDF text stays selectable in LaTeX output
    histograms(args.out_dir, args.dpi)
    openset(args.out_dir, args.dpi)
    signatures(args.out_dir, args.dpi)
    print("wrote", args.out_dir)


if __name__ == "__main__":
    main()
