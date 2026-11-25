"""
Paper figures for ICDAR17 writer retrieval, built from a finished run's saved docsets.

  1. dataset_samples.png   -- a few writers, several pages each
  2. method_windows.png    -- the stride-224 window grid actually used at inference, and one
                              window's 16x16 tokens with the foreground ones highlighted
  3. retrieval_examples.png -- queries with their top-k results, green = same writer

Rankings are recomputed exactly like Retrieval.evaluate (PCA-whitening fitted on train, then
cosine similarity, leave-one-out over the test set), and the recomputed Top-1/mAP are printed
so they can be checked against the run's results.log before the figure is trusted.

Binarized pages store ink as white on black; they are inverted for display only.
"""
import argparse
import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retrieval import Retrieval  # noqa: E402  (also makes misc.documentSet importable for joblib)


def load_page(doc, height=None):
    img = Image.open(os.path.join(doc.directory, doc.filename)).convert("L")
    img = ImageOps.invert(img)  # ink black on white for display
    if height is not None:
        img = img.resize((int(img.width * height / img.height), height), Image.LANCZOS)
    return img


def rank_test_set(run_dir, method, pca_dim):
    train = list(joblib.load(os.path.join(run_dir, "docsets", "train", method)).values())
    test = list(joblib.load(os.path.join(run_dir, "docsets", "test", method)).values())
    train_encs = np.concatenate([d.encoding.reshape(1, -1) for d in train], axis=0)
    test_encs = np.concatenate([d.encoding.reshape(1, -1) for d in test], axis=0)
    labels = [d.writer_id for d in test]

    pca = PCA(n_components=pca_dim, whiten=True).fit(train_encs)
    z = torch.nn.functional.normalize(torch.tensor(pca.transform(test_encs)), p=2, dim=1)

    top1, mAP = Retrieval.compute_top1_and_map(z, labels)
    print(f"recomputed {method} PCA{pca_dim}: Top1 {100 * float(top1):.2f}  mAP {100 * float(mAP):.2f}"
          "  (must match results.log)")

    sim = z @ z.T
    sim.fill_diagonal_(-float("inf"))
    order = torch.argsort(sim, dim=1, descending=True)
    lab = torch.tensor(labels)
    aps = []
    for i in range(len(test)):
        rel = (lab[order[i, :-1]] == lab[i]).float()
        prec = torch.cumsum(rel, 0) / torch.arange(1, len(rel) + 1)
        aps.append(float(prec[rel.bool()].mean()) if rel.sum() > 0 else float("nan"))
    return test, sim, order, np.array(aps)


def fig_dataset(test, out, n_writers, n_pages, seed):
    rng = np.random.default_rng(seed)
    by_writer = {}
    for d in test:
        by_writer.setdefault(d.writer_id, []).append(d)
    writers = rng.choice(sorted(w for w, ds in by_writer.items() if len(ds) >= n_pages), n_writers, replace=False)

    fig, axes = plt.subplots(n_writers, n_pages, figsize=(2.2 * n_pages, 2.8 * n_writers))
    for r, w in enumerate(writers):
        for c, d in enumerate(sorted(by_writer[w], key=lambda d: d.filename)[:n_pages]):
            ax = axes[r, c]
            ax.imshow(load_page(d, 600), cmap="gray")
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(f"writer {w}", fontsize=10)
    fig.suptitle("ICDAR17 Historical-WI (test, binarized): pages of the same writer per row", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_method(doc, out, d_patch, patch_size, fg_pixels):
    page = Image.open(os.path.join(doc.directory, doc.filename)).convert("L")
    ink = np.array(page) > 127  # same binarization the model sees (mode "1")
    disp = ImageOps.invert(page)

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 5.5), gridspec_kw={"width_ratios": [1.3, 1]})
    a0.imshow(disp, cmap="gray")
    h = d_patch // 2
    best, best_fg = None, -1
    for row, col in doc.keypoints:
        a0.add_patch(Rectangle((col - h, row - h), d_patch, d_patch, fill=False, lw=0.8, ec="tab:blue"))
        n_fg = ink[row - h:row + h, col - h:col + h].sum()
        if n_fg > best_fg:
            best, best_fg = (row, col), n_fg
    row, col = best
    a0.add_patch(Rectangle((col - h, row - h), d_patch, d_patch, fill=False, lw=2.5, ec="tab:red"))
    a0.set_title(f"{len(doc.keypoints)} windows of {d_patch}x{d_patch}, stride {d_patch}", fontsize=10)
    a0.set_xticks([]); a0.set_yticks([])

    win = ink[row - h:row + h, col - h:col + h]
    a1.imshow(~win, cmap="gray")
    g = d_patch // patch_size
    n_kept = 0
    for i in range(g):
        for j in range(g):
            blk = win[i * patch_size:(i + 1) * patch_size, j * patch_size:(j + 1) * patch_size]
            # forward_features_all: avg-pool >= fg / patch_size**2, i.e. >= fg ink pixels per token
            if blk.sum() >= fg_pixels:
                n_kept += 1
                a1.add_patch(Rectangle((j * patch_size - .5, i * patch_size - .5), patch_size, patch_size,
                                       fc="tab:orange", alpha=0.35, ec="tab:orange", lw=0.5))
            else:
                a1.add_patch(Rectangle((j * patch_size - .5, i * patch_size - .5), patch_size, patch_size,
                                       fill=False, ec="0.75", lw=0.3))
    a1.set_title(f"red window: {n_kept}/{g * g} tokens are foreground (>= {fg_pixels} ink px)", fontsize=10)
    a1.set_xticks([]); a1.set_yticks([])
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_retrieval(test, sim, order, aps, out, n_success, n_failure, top_k, seed, title):
    rng = np.random.default_rng(seed)
    top1_ok = np.array([test[order[i, 0]].writer_id == test[i].writer_id for i in range(len(test))])
    success = rng.choice(np.where((aps == 1.0))[0], n_success, replace=False)
    failure = rng.choice(np.where(~top1_ok)[0], n_failure, replace=False)
    rows = [(i, "success") for i in success] + [(i, "failure") for i in failure]

    fig, axes = plt.subplots(len(rows), top_k + 1, figsize=(1.9 * (top_k + 1), 2.6 * len(rows)))
    for r, (q, kind) in enumerate(rows):
        ax = axes[r, 0]
        ax.imshow(load_page(test[q], 500), cmap="gray")
        ax.set_title(f"query (writer {test[q].writer_id})\nAP {aps[q]:.2f}", fontsize=8)
        for s in ax.spines.values():
            s.set_edgecolor("black"); s.set_linewidth(3)
        ax.set_xticks([]); ax.set_yticks([])
        for k in range(top_k):
            j = int(order[q, k])
            same = test[j].writer_id == test[q].writer_id
            ax = axes[r, k + 1]
            ax.imshow(load_page(test[j], 500), cmap="gray")
            ax.set_title(f"#{k + 1}  writer {test[j].writer_id}\ncos {float(sim[q, j]):.2f}", fontsize=8,
                         color="green" if same else "red")
            for s in ax.spines.values():
                s.set_edgecolor("green" if same else "red"); s.set_linewidth(3)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", required=True, help="inference run dir containing docsets/{train,test}")
    p.add_argument("--method", default="fg_SuperVLAD")
    p.add_argument("--pca_dim", type=int, default=384)
    p.add_argument("--out_dir", default="figures")
    p.add_argument("--top_k", type=int, default=5)
    p.add_argument("--n_success", type=int, default=3)
    p.add_argument("--n_failure", type=int, default=2)
    p.add_argument("--fg_pixels", type=int, default=10, help="--extract_threshold_foreground used at inference")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--title", default=None)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    test, sim, order, aps = rank_test_set(args.run_dir, args.method, args.pca_dim)

    fig_dataset(test, os.path.join(args.out_dir, "dataset_samples.png"), 3, 5, args.seed)
    # the page with the most windows makes the grid easiest to read
    doc = max(test, key=lambda d: len(d.keypoints))
    fig_method(doc, os.path.join(args.out_dir, "method_windows.png"), 224, 16, args.fg_pixels)
    title = args.title or f"{args.method}, PCA-whitened to {args.pca_dim}: top-{args.top_k} (green = same writer)"
    fig_retrieval(test, sim, order, aps, os.path.join(args.out_dir, "retrieval_examples.png"),
                  args.n_success, args.n_failure, args.top_k, args.seed, title)
    print("wrote", ", ".join(sorted(f for f in os.listdir(args.out_dir) if f.endswith(".png"))), "to", args.out_dir)


if __name__ == "__main__":
    main()
