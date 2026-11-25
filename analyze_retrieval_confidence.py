"""
Can the retrieval similarity tell us when a result is unreliable?

Post-hoc analysis on a finished run's saved docsets -- no training, no feature extraction.
Rankings are built exactly like Retrieval.evaluate (PCA-whitening fitted on train, cosine
similarity, leave-one-out over the set), and the recomputed Top-1/mAP are printed so they can
be checked against the run's results.log.

For every query a few confidence scores are computed from its similarity row:
  s1        cosine similarity of the top-1 result
  topm      mean similarity of the top-m results (the "neighbourhood")
  margin    s1 - s2 (expected to be weak: a writer has several pages, so s1 ~ s2 on success)
  zscore    (s1 - mean) / std over the query's whole similarity row; removes a per-query
            offset, e.g. sparse pages that are dissimilar to everything
  mutual    -log(rank of the query in its top-1 result's own ranking), reciprocal-NN style

and the following is reported:
  1. separability   AUROC of each score for "Top-1 correct" vs "Top-1 wrong", Spearman with AP
  2. selective      Top-1 / mAP when only the most confident x% of queries are answered,
                    AURC and E-AURC (area under the risk-coverage curve, minus the oracle's)
  3. calibration    score -> P(Top-1 correct) by isotonic regression, fitted on (a) the train
                    split (leave-one-out within train, writer-disjoint from test) and (b) one
                    half of the test writers and evaluated on the other half; ECE, Brier, and
                    the accuracy / coverage of thresholds chosen for a target accuracy
  4. open set       each query is re-ranked with all other pages of its writer removed from
                    the gallery, which is exactly "the writer is not in the collection";
                    AUROC writer-present vs writer-absent, and FPR at 95% TPR
  5. quality        how scores relate to the number of windows and the ink coverage of a page,
                    duplicated (degenerate) encodings, and the lowest-confidence queries listed
                    for manual inspection
  6. out of domain  optional (--encodings_npz from build_ood_encodings.py): queries from another
                    dataset ranked against this gallery, compared with 1. and 4.

Outputs go to --out_dir: report.md, summary.json, queries.csv, and figures.
"""
import argparse
import csv
import json
import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retrieval import Retrieval  # noqa: E402  (also makes misc.documentSet importable for joblib)

# Reference categorical palette, fixed order; each series also gets its own line style.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
STYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
SCORES = ["s1", "topm", "margin", "zscore", "mutual"]
COVERAGES = [1.0, 0.95, 0.9, 0.8, 0.7, 0.5]


# ---------------------------------------------------------------- data

def load_docsets(run_dir, method):
    train = list(joblib.load(os.path.join(run_dir, "docsets", "train", method)).values())
    test = list(joblib.load(os.path.join(run_dir, "docsets", "test", method)).values())
    return train, test


def stack(docs):
    return np.concatenate([d.encoding.reshape(1, -1) for d in docs], axis=0).astype(np.float32)


def embed(train_encs, other_encs, pca_dim):
    """PCA-whiten (fitted on train only) and L2-normalize, as Retrieval.evaluate does."""
    if pca_dim > 0:
        pca = PCA(n_components=pca_dim, whiten=True).fit(train_encs)
        train_encs = pca.transform(train_encs)
        other_encs = [pca.transform(e) for e in other_encs]
    l2 = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return l2(train_encs), [l2(e) for e in other_encs]


# ---------------------------------------------------------------- scores and metrics

def similarity(z, labels, drop_same_writer=False):
    """Leave-one-out cosine matrix; excluded entries are -inf (self, and optionally the writer)."""
    S = z @ z.T
    if drop_same_writer:
        S[labels[:, None] == labels[None, :]] = -np.inf
    np.fill_diagonal(S, -np.inf)
    return S


def ranking_metrics(S, labels, gallery_labels=None):
    """Per-query Top-1 correctness and AP. Rows with no relevant gallery item get AP nan."""
    gallery_labels = labels if gallery_labels is None else gallery_labels
    order = np.argsort(-S, axis=1)
    rel = gallery_labels[order] == labels[:, None]
    rel &= np.isfinite(np.take_along_axis(S, order, axis=1))
    n_rel = rel.sum(1)
    prec = np.cumsum(rel, 1) / np.arange(1, rel.shape[1] + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ap = (prec * rel).sum(1) / n_rel
    ap[n_rel == 0] = np.nan
    first_rel = np.where(n_rel > 0, rel.argmax(1) + 1, -1)
    return rel[:, 0], ap, order, first_rel


def confidence_scores(S, order, topm, S_gallery=None):
    """Confidence scores from each query's similarity row (-inf entries are ignored).

    S_gallery is the gallery-vs-gallery matrix used for the mutual-rank score; it defaults to
    S itself (queries are the gallery, leave-one-out).
    """
    s = np.take_along_axis(S, order, axis=1)
    finite = np.where(np.isfinite(S), S, np.nan)
    out = {
        "s1": s[:, 0],
        "topm": s[:, :topm].mean(1),
        "margin": s[:, 0] - s[:, 1],
        "zscore": (s[:, 0] - np.nanmean(finite, 1)) / np.nanstd(finite, 1),
    }
    if S_gallery is None:
        top1 = order[:, 0]
        # rank of query i in its top-1 result's ranking (self is -inf there, so it never counts)
        r = (S[top1] > S[np.arange(len(S)), top1][:, None]).sum(1) + 1
    else:
        # out-of-gallery queries: rank the query's similarity against the top-1 item's row
        top1 = order[:, 0]
        r = (S_gallery[top1] > s[:, :1]).sum(1) + 1
    out["mutual"] = -np.log(r)
    return out


def auroc(pos_scores, neg_scores):
    y = np.r_[np.ones(len(pos_scores)), np.zeros(len(neg_scores))]
    return float(roc_auc_score(y, np.r_[pos_scores, neg_scores]))


def fpr_at_tpr(pos_scores, neg_scores, tpr=0.95):
    """Fraction of negatives accepted when the threshold keeps `tpr` of the positives."""
    tau = np.quantile(pos_scores, 1 - tpr)
    return float((neg_scores >= tau).mean())


def selective(score, correct, ap):
    """Top-1 and mAP on the most confident fraction of queries, plus AURC / E-AURC."""
    order = np.argsort(-score, kind="stable")
    c, a = correct[order].astype(float), ap[order]
    n = len(c)
    risk_curve = 1 - np.cumsum(c) / np.arange(1, n + 1)
    oracle = np.sort(correct.astype(float))[::-1]
    oracle_curve = 1 - np.cumsum(oracle) / np.arange(1, n + 1)
    table = {}
    for cov in COVERAGES:
        k = max(1, int(round(cov * n)))
        table[cov] = (float(c[:k].mean()), float(np.nanmean(a[:k])))
    return {
        "table": table,
        "aurc": float(risk_curve.mean()),
        "eaurc": float(risk_curve.mean() - oracle_curve.mean()),
        "curve_top1": 1 - risk_curve,
        "curve_map": np.cumsum(np.nan_to_num(a)) / np.arange(1, n + 1),
    }


def ece(prob, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(prob, edges) - 1, 0, bins - 1)
    err = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            err += m.mean() * abs(prob[m].mean() - correct[m].mean())
    return float(err)


def threshold_for_accuracy(score, correct, target):
    """Lowest threshold whose accepted set still reaches `target` Top-1 accuracy (None if never)."""
    order = np.argsort(-score, kind="stable")
    acc = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    ok = np.nonzero(acc >= target)[0]
    if len(ok) == 0:
        return None
    return float(score[order][ok[-1]])


def calibration(cal_score, cal_correct, eval_score, eval_correct, targets=(0.95, 0.98, 0.99)):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(cal_score, cal_correct)
    p = iso.predict(eval_score)
    res = {
        "ece": ece(p, eval_correct),
        "brier": float(np.mean((p - eval_correct) ** 2)),
        "thresholds": {},
        "iso": iso,
    }
    for t in targets:
        tau = threshold_for_accuracy(cal_score, cal_correct, t)
        if tau is None:
            res["thresholds"][t] = None
            continue
        acc_mask = eval_score >= tau
        res["thresholds"][t] = {
            "tau": tau,
            "coverage": float(acc_mask.mean()),
            "top1": float(eval_correct[acc_mask].mean()) if acc_mask.any() else float("nan"),
        }
    return res


# ---------------------------------------------------------------- page quality

def ink_fraction(doc):
    """Fraction of foreground pixels. Binarized pages store ink as white on black."""
    img = np.asarray(Image.open(os.path.join(doc.directory, doc.filename)).convert("L"))
    return float((img > 127).mean())


def duplicate_groups(encs):
    """Pages whose encodings are bit-identical -- e.g. a page whose features were missing and
    replaced by zeros in load_features_from_disk ends up with the same encoding as any other."""
    seen = {}
    for i, e in enumerate(encs):
        seen.setdefault(e.tobytes(), []).append(i)
    return [g for g in seen.values() if len(g) > 1]


# ---------------------------------------------------------------- figures

def load_page(doc, height=500):
    img = ImageOps.invert(Image.open(os.path.join(doc.directory, doc.filename)).convert("L"))
    return img.resize((max(1, int(img.width * height / img.height)), height), Image.LANCZOS)


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(alpha=0.25, linewidth=0.6)


def save(fig, path, dpi=150, pdf=False):
    """Write the figure to `path` and, for print use, also as a vector PDF next to it."""
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    if pdf:
        fig.savefig(os.path.splitext(path)[0] + ".pdf")
    plt.close(fig)


def fig_histograms(scores, correct, path, title, dpi=150, pdf=False):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, name, label in zip(axes, ["s1", "zscore"], ["top-1 cosine similarity", "top-1 z-score"]):
        v = scores[name]
        bins = np.linspace(np.nanmin(v), np.nanmax(v), 50)
        ax.hist(v[correct], bins=bins, density=True, alpha=0.55, color=COLORS[0], label="Top-1 correct")
        ax.hist(v[~correct], bins=bins, density=True, alpha=0.55, color=COLORS[1], label="Top-1 wrong")
        ax.set_xlabel(label); ax.set_ylabel("density")
        style_axes(ax)
    axes[0].legend(frameon=False)
    fig.suptitle(title, fontsize=10)
    save(fig, path, dpi, pdf)


def fig_coverage(sel, correct, ap, path, title):
    n = len(correct)
    x = np.arange(1, n + 1) / n
    oracle = selective(correct.astype(float), correct, ap)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, ylabel in zip(axes, ["curve_top1", "curve_map"], ["Top-1 accuracy", "mAP"]):
        for i, name in enumerate(SCORES):
            ax.plot(x, 100 * sel[name][key], color=COLORS[i], linestyle=STYLES[i], linewidth=1.6, label=name)
        if key == "curve_top1":
            ax.plot(x, 100 * oracle[key], color="#52514e", linewidth=1.0, linestyle=":", label="oracle")
        ax.set_xlim(0.3, 1.0); ax.invert_xaxis()
        ax.set_xlabel("coverage (fraction of queries answered)"); ax.set_ylabel(ylabel + " on answered (%)")
        style_axes(ax)
    axes[0].set_ylim(bottom=100 * correct.mean() - 2, top=100.5)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_reliability(cal_curves, path, title, bins=10):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color="#52514e", linewidth=1.0, linestyle=":", label="perfect")
    for i, (label, (p, c)) in enumerate(cal_curves.items()):
        edges = np.quantile(p, np.linspace(0, 1, bins + 1))
        idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
        xs = [p[idx == b].mean() for b in range(bins) if (idx == b).any()]
        ys = [c[idx == b].mean() for b in range(bins) if (idx == b).any()]
        ax.plot(xs, ys, marker="o", markersize=4, color=COLORS[i], linestyle=STYLES[i], linewidth=1.6, label=label)
    ax.set_xlabel("predicted P(Top-1 correct)"); ax.set_ylabel("observed Top-1 accuracy")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    style_axes(ax); ax.legend(frameon=False, fontsize=8)
    ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_openset(groups, path, title, score="s1", dpi=150, pdf=False):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    allv = np.concatenate([v for v in groups.values()])
    bins = np.linspace(allv.min(), allv.max(), 60)
    for i, (label, v) in enumerate(groups.items()):
        ax.hist(v, bins=bins, density=True, histtype="step", linewidth=1.8, color=COLORS[i],
                linestyle=STYLES[i], label=f"{label} (n={len(v)})")
    ax.set_xlabel(f"confidence score: {score}"); ax.set_ylabel("density")
    style_axes(ax); ax.legend(frameon=False, fontsize=8)
    ax.set_title(title, fontsize=9)
    save(fig, path, dpi, pdf)


def fig_quality(score, correct, quality, qname, path, title):
    fig, ax = plt.subplots(figsize=(5.4, 4))
    ax.scatter(quality[correct], score[correct], s=8, alpha=0.5, color=COLORS[0], label="Top-1 correct",
               edgecolors="none")
    ax.scatter(quality[~correct], score[~correct], s=14, alpha=0.9, color=COLORS[1], label="Top-1 wrong",
               edgecolors="white", linewidths=0.5)
    ax.set_xscale("log") if np.nanmin(quality) > 0 else None
    ax.set_xlabel(qname); ax.set_ylabel("top-1 cosine similarity")
    style_axes(ax); ax.legend(frameon=False, fontsize=8)
    ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_worst(docs, order, scores, correct, idx, path, title):
    n = len(idx)
    fig, axes = plt.subplots(n, 2, figsize=(6, 2.6 * n))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(idx):
        j = order[i, 0]
        for c, (d, head) in enumerate([(docs[i], "query"), (docs[j], "top-1")]):
            ax = axes[r, c]
            ax.imshow(load_page(d, 400), cmap="gray")
            ax.set_xticks([]); ax.set_yticks([])
            ok = "same writer" if correct[i] else "WRONG writer"
            text = f"{head}: w{d.writer_id}  {d.filename[:28]}"
            if c == 1:
                text += f"\ns1={scores['s1'][i]:.3f}  {ok}"
            ax.set_title(text, fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / n)); fig.savefig(path, dpi=110); plt.close(fig)


# ---------------------------------------------------------------- report

def fmt(x, pct=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{100 * x:.2f}" if pct else f"{x:.3f}"


def analyze(method, tag, train_docs, test_docs, train_encs, test_encs, args, ood=None):
    """Run every analysis for one aggregation method. Returns (markdown lines, json dict)."""
    out = os.path.join(args.out_dir, tag)
    os.makedirs(out, exist_ok=True)
    ytr = np.array([int(d.writer_id) for d in train_docs])
    yte = np.array([int(d.writer_id) for d in test_docs])
    extra = [test_encs] + ([ood["encs"]] if ood is not None else [])
    ztr, zs = embed(train_encs, extra, args.pca_dim)
    zte = zs[0]

    # -- in-gallery (closed set), test leave-one-out
    S = similarity(zte, yte)
    correct, ap, order, first_rel = ranking_metrics(S, yte)
    top1, mAP = Retrieval.compute_top1_and_map(zte, yte.tolist())
    print(f"[{tag}] recomputed Top1 {100 * float(top1):.2f}  mAP {100 * float(mAP):.2f}  (must match results.log)")
    sc = confidence_scores(S, order, args.topm)

    sep = {k: {"auroc": auroc(v[correct], v[~correct]),
               "spearman_ap": float(spearmanr(v, ap, nan_policy="omit").statistic)} for k, v in sc.items()}
    sel = {k: selective(v, correct, ap) for k, v in sc.items()}

    # -- calibration: (a) train leave-one-out, (b) writer-disjoint halves of test
    Str = similarity(ztr, ytr)
    c_tr, ap_tr, o_tr, _ = ranking_metrics(Str, ytr)
    sc_tr = confidence_scores(Str, o_tr, args.topm)
    # Single-page writers (100 of 164 in BullingerDB train) have nothing to find; counting them
    # as "Top-1 wrong" would teach the calibrator that confident queries fail.
    has_pos = ~np.isnan(ap_tr)
    c_tr, sc_tr = c_tr[has_pos], {k: v[has_pos] for k, v in sc_tr.items()}
    if np.isnan(ap).any():
        print(f"[{tag}] WARNING: {int(np.isnan(ap).sum())} test queries have no same-writer page; "
              "they count as Top-1 wrong here but are skipped by Retrieval")
    rng = np.random.default_rng(args.seed)
    writers = np.unique(yte)
    half = np.isin(yte, rng.permutation(writers)[: len(writers) // 2])
    cal = {}
    for k in ("s1", "zscore"):
        a = calibration(sc_tr[k], c_tr, sc[k], correct)
        # 2-fold: fit on one half of the writers, evaluate on the other, then swap; pool predictions
        p2 = np.empty(len(yte))
        fold = []
        for m in (half, ~half):
            r = calibration(sc[k][m], correct[m], sc[k][~m], correct[~m])
            p2[~m] = r["iso"].predict(sc[k][~m])
            fold.append(r)
        b = {"ece": ece(p2, correct), "brier": float(np.mean((p2 - correct) ** 2)),
             "thresholds": {t: (None if any(f["thresholds"][t] is None for f in fold) else {
                 "tau": float(np.mean([f["thresholds"][t]["tau"] for f in fold])),
                 "coverage": float(np.mean([f["thresholds"][t]["coverage"] for f in fold])),
                 "top1": float(np.nanmean([f["thresholds"][t]["top1"] for f in fold]))})
                 for t in fold[0]["thresholds"]}}
        cal[k] = {"train": a, "test2fold": b, "p_train": a["iso"].predict(sc[k]), "p_2fold": p2}
    raw_prob = np.clip(sc["s1"], 0, 1)
    cal_raw = {"ece": ece(raw_prob, correct), "brier": float(np.mean((raw_prob - correct) ** 2))}

    # -- open set: the query's writer removed from the gallery
    S_abs = similarity(zte, yte, drop_same_writer=True)
    o_abs = np.argsort(-S_abs, axis=1)
    sc_abs = confidence_scores(S_abs, o_abs, args.topm)
    openset = {k: {"auroc": auroc(sc[k], sc_abs[k]), "fpr95": fpr_at_tpr(sc[k], sc_abs[k]),
                   "auroc_correct_only": auroc(sc[k][correct], sc_abs[k])} for k in sc}

    # -- out of domain queries against the test gallery
    ood_res = None
    if ood is not None:
        Sood = zs[1] @ zte.T
        o_ood = np.argsort(-Sood, axis=1)
        S_gal = S.copy()
        sc_ood = confidence_scores(Sood, o_ood, args.topm, S_gallery=S_gal)
        ood_res = {k: {"auroc_vs_present": auroc(sc[k], sc_ood[k]),
                       "auroc_vs_absent": auroc(sc_abs[k], sc_ood[k]),
                       "fpr95": fpr_at_tpr(sc[k], sc_ood[k]),
                       "median": float(np.median(sc_ood[k]))} for k in sc}

    # -- page quality
    n_win = np.array([len(d.keypoints) if d.keypoints is not None else 0 for d in test_docs], dtype=float)
    ink = None
    if args.ink:
        cache = os.path.join(args.out_dir, "ink_test.npy")
        if os.path.exists(cache):
            ink = np.load(cache)
        else:
            ink = np.array(joblib.Parallel(n_jobs=args.workers)(
                joblib.delayed(ink_fraction)(d) for d in test_docs))
            np.save(cache, ink)
    dups = duplicate_groups(test_encs)
    quality = {"spearman_s1_nwin": float(spearmanr(sc["s1"], n_win).statistic),
               "spearman_z_nwin": float(spearmanr(sc["zscore"], n_win).statistic),
               "auroc_nwin_alone": auroc(n_win[correct], n_win[~correct]),
               "n_duplicate_groups": len(dups), "n_pages_in_duplicates": int(sum(len(g) for g in dups))}
    if ink is not None:
        quality.update({"spearman_s1_ink": float(spearmanr(sc["s1"], ink).statistic),
                        "spearman_z_ink": float(spearmanr(sc["zscore"], ink).statistic),
                        "auroc_ink_alone": auroc(ink[correct], ink[~correct])})

    # -- per-query table
    with open(os.path.join(out, "queries.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "writer", "top1_correct", "ap", "first_relevant_rank", "top1_filename",
                    "top1_writer", *SCORES, "s1_writer_absent", "p_correct_train_cal", "n_windows", "ink"])
        for i, d in enumerate(test_docs):
            j = order[i, 0]
            w.writerow([d.filename, d.writer_id, int(correct[i]), f"{ap[i]:.4f}", first_rel[i],
                        test_docs[j].filename, test_docs[j].writer_id,
                        *[f"{sc[k][i]:.4f}" for k in SCORES], f"{sc_abs['s1'][i]:.4f}",
                        f"{cal['s1']['p_train'][i]:.3f}", int(n_win[i]),
                        "" if ink is None else f"{ink[i]:.4f}"])

    # -- figures
    name = f"{method}, {'PCA-whitened ' + str(args.pca_dim) if args.pca_dim > 0 else 'PrePCA'}"
    fig_histograms(sc, correct, os.path.join(out, "hist_correct_vs_wrong.png"), name)
    fig_coverage(sel, correct, ap, os.path.join(out, "coverage_curves.png"), name)
    fig_reliability({"raw cosine (clipped)": (raw_prob, correct),
                     "isotonic, train-calibrated": (cal["s1"]["p_train"], correct),
                     "isotonic, test 2-fold": (cal["s1"]["p_2fold"], correct)},
                    os.path.join(out, "reliability_s1.png"), name)
    groups = {"writer in gallery": sc["s1"], "writer removed from gallery": sc_abs["s1"]}
    if ood is not None:
        groups[f"out of domain: {ood['name']}"] = sc_ood["s1"]
    fig_openset(groups, os.path.join(out, "openset_s1.png"), name)
    fig_quality(sc["s1"], correct, np.maximum(n_win, 1), "windows kept on the page",
                os.path.join(out, "s1_vs_windows.png"), name)
    if ink is not None:
        fig_quality(sc["s1"], correct, np.maximum(ink, 1e-4), "ink coverage (fraction of pixels)",
                    os.path.join(out, "s1_vs_ink.png"), name)
    worst = np.argsort(sc["s1"])[: args.n_worst]
    if args.figures_worst > 0:
        fig_worst(test_docs, order, sc, correct, worst[: args.figures_worst],
                  os.path.join(out, "lowest_confidence_queries.png"), name + ": lowest top-1 similarity")

    # -- markdown
    L = [f"## {method} ({'PCA ' + str(args.pca_dim) if args.pca_dim > 0 else 'PrePCA'})", "",
         f"Recomputed Top-1 {100 * float(top1):.2f} / mAP {100 * float(mAP):.2f} over {len(yte)} queries; "
         f"{int((~correct).sum())} Top-1 errors.", "",
         "### 1. Separability: does the score tell correct from wrong Top-1?", "",
         "| score | AUROC correct vs wrong | Spearman with AP | median (correct) | median (wrong) |",
         "|---|---|---|---|---|"]
    for k in SCORES:
        L.append(f"| {k} | {fmt(sep[k]['auroc'])} | {fmt(sep[k]['spearman_ap'])} | "
                 f"{fmt(float(np.median(sc[k][correct])))} | {fmt(float(np.median(sc[k][~correct])))} |")
    L += ["", "### 2. Selective retrieval: answer only the most confident queries", "",
          "Top-1 / mAP (%) on the answered queries. AURC = mean Top-1 error over all coverages "
          "(lower is better); E-AURC subtracts the oracle's.", "",
          "| score | " + " | ".join(f"{int(c * 100)}%" for c in COVERAGES) + " | AURC | E-AURC |",
          "|---|" + "---|" * (len(COVERAGES) + 2)]
    for k in SCORES:
        cells = [f"{100 * t:.1f} / {100 * m:.1f}" for t, m in (sel[k]["table"][c] for c in COVERAGES)]
        L.append(f"| {k} | " + " | ".join(cells) + f" | {fmt(sel[k]['aurc'])} | {fmt(sel[k]['eaurc'])} |")
    L += ["", "### 3. Calibration: score → P(Top-1 correct)", "",
          f"Raw cosine read as a probability: ECE {fmt(cal_raw['ece'])}, Brier {fmt(cal_raw['brier'])}.", "",
          "| score | calibrated on | ECE | Brier | τ for 95% → coverage / Top-1 | τ for 98% | τ for 99% |",
          "|---|---|---|---|---|---|---|"]
    for k in ("s1", "zscore"):
        for src, lab in (("train", "train split (LOO)"), ("test2fold", "other half of test writers")):
            r = cal[k][src]
            th = []
            for t in (0.95, 0.98, 0.99):
                v = r["thresholds"][t]
                th.append("—" if v is None else f"τ={v['tau']:.3f} → {100 * v['coverage']:.1f}% / {100 * v['top1']:.1f}%")
            L.append(f"| {k} | {lab} | {fmt(r['ece'])} | {fmt(r['brier'])} | " + " | ".join(th) + " |")
    L += ["", f"Train split: {len(ytr)} pages, {len(np.unique(ytr))} writers, Top-1 {100 * c_tr.mean():.2f} "
          f"({int(has_pos.sum())} with a same-writer page; PCA is fitted on train itself, so these rows are in-sample for the whitening; the gallery "
          f"is also {len(ytr)} instead of {len(yte)} pages).", "",
          "### 4. Open set: query's writer removed from the gallery", "",
          "| score | AUROC present vs absent | AUROC (correct queries only) | FPR@95%TPR | median present | median absent |",
          "|---|---|---|---|---|---|"]
    for k in SCORES:
        L.append(f"| {k} | {fmt(openset[k]['auroc'])} | {fmt(openset[k]['auroc_correct_only'])} | "
                 f"{fmt(openset[k]['fpr95'], True)}% | {fmt(float(np.median(sc[k])))} | {fmt(float(np.median(sc_abs[k])))} |")
    if ood_res is not None:
        L += ["", f"### 6. Out of domain: {ood['name']} queries ({len(ood['encs'])}) against this gallery", "",
              "| score | AUROC in-domain present vs OOD | AUROC in-domain absent vs OOD | FPR@95%TPR | median OOD |",
              "|---|---|---|---|---|"]
        for k in SCORES:
            r = ood_res[k]
            L.append(f"| {k} | {fmt(r['auroc_vs_present'])} | {fmt(r['auroc_vs_absent'])} | "
                     f"{fmt(r['fpr95'], True)}% | {fmt(r['median'])} |")
    L += ["", "### 5. Page quality", "",
          f"- Spearman(s1, windows kept) = {fmt(quality['spearman_s1_nwin'])}; "
          f"Spearman(z-score, windows) = {fmt(quality['spearman_z_nwin'])}; "
          f"windows alone as a correctness predictor: AUROC {fmt(quality['auroc_nwin_alone'])}"]
    if ink is not None:
        L.append(f"- Spearman(s1, ink) = {fmt(quality['spearman_s1_ink'])}; "
                 f"Spearman(z-score, ink) = {fmt(quality['spearman_z_ink'])}; "
                 f"ink alone: AUROC {fmt(quality['auroc_ink_alone'])}")
    L.append(f"- Bit-identical encodings: {quality['n_duplicate_groups']} groups, "
             f"{quality['n_pages_in_duplicates']} pages")
    L += ["", f"Lowest-confidence queries (s1 ascending, {args.n_worst} shown; full table in queries.csv):", "",
          "| query | writer | s1 | z | Top-1 | AP | first rel. rank | top-1 page (writer) | windows | ink |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for i in worst:
        j = order[i, 0]
        L.append(f"| {test_docs[i].filename} | {test_docs[i].writer_id} | {sc['s1'][i]:.3f} | {sc['zscore'][i]:.2f} | "
                 f"{'✓' if correct[i] else '✗'} | {ap[i]:.2f} | {first_rel[i]} | {test_docs[j].filename} "
                 f"({test_docs[j].writer_id}) | {int(n_win[i])} | {'' if ink is None else f'{ink[i]:.3f}'} |")
    L.append("")

    js = {"top1": float(top1), "map": float(mAP), "n_errors": int((~correct).sum()),
          "separability": sep,
          "selective": {k: {"table": {str(c): v for c, v in s["table"].items()}, "aurc": s["aurc"],
                            "eaurc": s["eaurc"]} for k, s in sel.items()},
          "calibration": {k: {src: {kk: vv for kk, vv in cal[k][src].items() if kk != "iso"}
                              for src in ("train", "test2fold")} for k in cal},
          "calibration_raw_cosine": cal_raw, "openset": openset, "ood": ood_res, "quality": quality}
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(L))
    return L, js


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", help="Run directory with docsets/{train,test}/<method>.")
    p.add_argument("--encodings_npz", default=None,
                   help="Instead of --run_dir docsets: npz from build_ood_encodings.py holding train/test "
                        "(and out-of-domain) encodings for --methods; documents come from its docs pickle.")
    p.add_argument("--methods", nargs="+", default=["fg_VLAD", "fg_SuperVLAD"])
    p.add_argument("--pca_dim", type=int, default=384, help="0 = PrePCA.")
    p.add_argument("--topm", type=int, default=4, help="Neighbourhood size for the topm score.")
    p.add_argument("--ink", action="store_true", help="Also measure ink coverage of each test page.")
    p.add_argument("--n_worst", type=int, default=30)
    p.add_argument("--figures_worst", type=int, default=8)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    lines = ["# Retrieval confidence analysis", "",
             f"Source: `{args.encodings_npz or args.run_dir}`", "",
             "Similarities are cosine after PCA-whitening fitted on train (as in Retrieval.evaluate). "
             "Higher score = more confident everywhere (cosine *distance* would be 1 − s1).", ""]
    summary = {"args": vars(args)}
    for method in args.methods:
        ood = None
        if args.encodings_npz:
            data = np.load(args.encodings_npz, allow_pickle=True)
            meta = joblib.load(args.encodings_npz.replace(".npz", "_docs.pkl"))
            train_docs, test_docs = meta["train"], meta["test"]
            train_encs, test_encs = data[f"{method}_train"], data[f"{method}_test"]
            if f"{method}_ood" in data:
                ood = {"encs": data[f"{method}_ood"], "name": str(data["ood_name"])}
        else:
            train_docs, test_docs = load_docsets(args.run_dir, method)
            train_encs, test_encs = stack(train_docs), stack(test_docs)
        tag = f"{method}_{'pca' + str(args.pca_dim) if args.pca_dim > 0 else 'prepca'}"
        L, js = analyze(method, tag, train_docs, test_docs, train_encs, test_encs, args, ood=ood)
        lines += L
        summary[tag] = js
    with open(os.path.join(args.out_dir, "report.md"), "w") as f:
        f.write("\n".join(lines))
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
