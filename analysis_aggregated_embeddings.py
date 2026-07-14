import argparse
import csv
import json
import random
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import pairwise_distances, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize


DEFAULT_RUNS = {
    "baseline_s224": "/home/woody/iwi5/iwi5390h/SSL_ViT_WR_runs/icdar17/attmask_vitsmall_e100_bs64",
    "baseline_s56": "/home/woody/iwi5/iwi5390h/SSL_ViT_WR_runs/icdar17/attmask2_vitsmall_e100_bs128_stride56",
    "cls_sigreg_s224": "/home/woody/iwi5/iwi5390h/SSL_ViT_WR_runs/icdar17/attmask_sigreg_vitsmall_e100_bs128_lam001_s128_stride224",
    "patch_sigreg_s224": "/home/woody/iwi5/iwi5390h/SSL_ViT_WR_runs/icdar17/attmask_sigregpatch_vitsmall_e100_bs128_lam001_s128_stride224",
    "rawfg_sigreg_s224": "/home/woody/iwi5/iwi5390h/SSL_ViT_WR_runs/icdar17/attmask_rawfgsigreg_vitsmall_e100_bs128_lam001_s128_stride224",
}


def parse_run_specs(items):
    if not items:
        return DEFAULT_RUNS
    runs = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected NAME=PATH, got: {item}")
        name, path = item.split("=", 1)
        runs[name] = path
    return runs


def as_vector(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    x = np.asarray(x, dtype=np.float32)
    return x.reshape(-1)


def load_docset_vectors(run_dir, split, docset_name):
    docset_path = Path(run_dir) / "docsets" / split / docset_name
    if not docset_path.exists():
        raise FileNotFoundError(f"Missing docset: {docset_path}")
    docset = joblib.load(docset_path)
    docs = list(docset.values()) if hasattr(docset, "values") else list(docset)

    xs, ys, names, page_ids = [], [], [], []
    for doc in docs:
        enc = getattr(doc, "encoding", None)
        if enc is None:
            continue
        enc = as_vector(enc)
        if len(enc) == 0 or not np.isfinite(enc).all():
            continue
        xs.append(enc)
        ys.append(str(doc.filename).split("-")[0])
        names.append(str(doc.filename))
        page_ids.append(int(getattr(doc, "page_id", len(page_ids))))
    if not xs:
        raise RuntimeError(f"No valid encodings found in {docset_path}")
    return np.vstack(xs), np.asarray(ys), np.asarray(names), np.asarray(page_ids)


def sample_by_writer(x, y, names, page_ids, max_writers, docs_per_writer, seed):
    if max_writers <= 0 and docs_per_writer <= 0:
        return x, y, names, page_ids
    rng = np.random.default_rng(seed)
    by_writer = {}
    for idx, writer in enumerate(y):
        by_writer.setdefault(writer, []).append(idx)

    writers = sorted(by_writer)
    if max_writers > 0 and len(writers) > max_writers:
        writers = sorted(rng.choice(writers, size=max_writers, replace=False).tolist())

    keep = []
    for writer in writers:
        idxs = np.asarray(by_writer[writer])
        if docs_per_writer > 0 and len(idxs) > docs_per_writer:
            idxs = rng.choice(idxs, size=docs_per_writer, replace=False)
        keep.extend(idxs.tolist())
    keep = np.asarray(sorted(keep))
    return x[keep], y[keep], names[keep], page_ids[keep]


def train_fitted_pca(train_x, split_x, dim, whiten, seed):
    n_components = min(dim, train_x.shape[1], len(train_x) - 1)
    if n_components < 1:
        return split_x, None
    pca = PCA(n_components=n_components, whiten=whiten, random_state=seed)
    pca.fit(train_x)
    return pca.transform(split_x), pca


def nn_writer_purity(x, y, k):
    k = min(k, len(x) - 1)
    if k <= 0:
        return float("nan")
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine")
    nn.fit(x)
    idx = nn.kneighbors(x, return_distance=False)[:, 1:]
    return float((y[idx] == y[:, None]).mean())


def writer_separation(x, y, max_pairs, seed):
    rng = np.random.default_rng(seed)
    n = len(x)
    if n < 2:
        return {"same_cosine_distance": float("nan"), "diff_cosine_distance": float("nan"), "separation_margin": float("nan")}
    pairs = rng.integers(0, n, size=(max_pairs, 2))
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    sims = np.sum(x[pairs[:, 0]] * x[pairs[:, 1]], axis=1)
    dists = 1.0 - sims
    same = y[pairs[:, 0]] == y[pairs[:, 1]]
    same_mean = float(dists[same].mean()) if same.any() else float("nan")
    diff_mean = float(dists[~same].mean()) if (~same).any() else float("nan")
    return {
        "same_cosine_distance": same_mean,
        "diff_cosine_distance": diff_mean,
        "separation_margin": diff_mean - same_mean,
    }


def self_retrieval_metrics(x, y):
    if len(x) < 2:
        return float("nan"), float("nan")
    dists = pairwise_distances(x, metric="cosine")
    np.fill_diagonal(dists, np.inf)
    order = np.argsort(dists, axis=1)
    top1 = float((y[order[:, 0]] == y).mean())

    aps = []
    for i in range(len(x)):
        ranked = order[i]
        relevant = y[ranked] == y[i]
        n_rel = int(relevant.sum())
        if n_rel == 0:
            continue
        hits = np.cumsum(relevant)
        ranks = np.arange(1, len(relevant) + 1)
        aps.append(float((hits[relevant] / ranks[relevant]).mean()))
    return top1, float(np.mean(aps)) if aps else float("nan")


def plot_embedding(emb, y, title, out_path, max_legend=30):
    unique = np.unique(y)
    cmap = plt.get_cmap("tab20", max(1, min(len(unique), 20)))
    writer_to_color = {writer: i for i, writer in enumerate(unique)}
    colors = [writer_to_color[v] % 20 for v in y]

    fig, ax = plt.subplots(figsize=(9, 7), dpi=170)
    ax.scatter(emb[:, 0], emb[:, 1], c=colors, cmap=cmap, s=14, alpha=0.78, linewidths=0)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    if len(unique) <= max_legend:
        handles = [
            plt.Line2D(
                [0], [0], marker="o", color="w", label=str(writer),
                markerfacecolor=cmap(writer_to_color[writer] % 20), markersize=5,
            )
            for writer in unique
        ]
        ax.legend(handles=handles, title="writer", loc="best", fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def write_summary(out_dir, stem, rows):
    json_path = out_dir / f"{stem}.json"
    csv_path = out_dir / f"{stem}.csv"
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2, sort_keys=True)
    if rows:
        keys = sorted({key for row in rows for key in row})
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
    print(f"Wrote {json_path}")
    print(f"Wrote {csv_path}")


def import_umap():
    try:
        import umap  # type: ignore
        return umap
    except Exception as exc:
        print("UMAP unavailable. Install with: conda install -c conda-forge umap-learn")
        print(f"UMAP import error: {exc}")
        return None


def main():
    parser = argparse.ArgumentParser(description="Analyze aggregated page-level writer retrieval embeddings.")
    parser.add_argument("--run", action="append", default=[], help="Run spec NAME=PATH. Defaults to baseline/SIGReg runs.")
    parser.add_argument("--split", default="test", choices=["train", "test"])
    parser.add_argument("--docset_name", default="fg_VLAD", help="Aggregated docset name, e.g. fg_VLAD or fg_SumPooling.")
    parser.add_argument("--out_dir", default="/home/woody/iwi5/iwi5390h/SSL_ViT_WR_runs/icdar17/aggregated_embedding_analysis")
    parser.add_argument("--pca_dim", type=int, default=384, help="PCA dim fitted on train encodings, matching retrieval PCA^t when possible.")
    parser.add_argument("--no_whiten", action="store_true", help="Disable PCA whitening. Retrieval uses whitening.")
    parser.add_argument("--max_writers", type=int, default=30, help="Limit writers for readable plots. <=0 keeps all.")
    parser.add_argument("--docs_per_writer", type=int, default=0, help="Limit pages per writer. <=0 keeps all pages.")
    parser.add_argument("--methods", nargs="+", default=["pca", "tsne", "umap"], choices=["pca", "tsne", "umap"])
    parser.add_argument("--perplexities", nargs="+", type=float, default=[30.0, 80.0, 150.0])
    parser.add_argument("--early_exaggeration", type=float, default=12.0)
    parser.add_argument("--umap_neighbors", nargs="+", type=int, default=[15, 50, 100])
    parser.add_argument("--umap_min_dist", type=float, default=0.05)
    parser.add_argument("--max_pairs", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = parse_run_specs(args.run)
    umap_mod = import_umap() if "umap" in args.methods else None
    summary_rows = []

    for name, run_dir in runs.items():
        print(f"Loading {name}: {run_dir}", flush=True)
        train_x, _, _, _ = load_docset_vectors(run_dir, "train", args.docset_name)
        split_x, split_y, split_names, split_page_ids = load_docset_vectors(run_dir, args.split, args.docset_name)

        split_x, pca = train_fitted_pca(
            train_x,
            split_x,
            args.pca_dim,
            whiten=not args.no_whiten,
            seed=args.seed,
        )
        split_x = normalize(split_x, norm="l2")
        x, y, names, page_ids = sample_by_writer(
            split_x,
            split_y,
            split_names,
            split_page_ids,
            args.max_writers,
            args.docs_per_writer,
            args.seed,
        )
        x = normalize(x, norm="l2")

        sep = writer_separation(x, y, args.max_pairs, args.seed)
        top1, map_score = self_retrieval_metrics(x, y)
        row_base = {
            "run": name,
            "run_dir": run_dir,
            "split": args.split,
            "docset_name": args.docset_name,
            "space": f"PCA{args.pca_dim}_whiten={not args.no_whiten}",
            "n_pages": int(len(x)),
            "n_writers": int(len(np.unique(y))),
            "nn_writer_purity@1": nn_writer_purity(x, y, 1),
            "nn_writer_purity@5": nn_writer_purity(x, y, 5),
            "self_retrieval_top1": top1,
            "self_retrieval_mAP": map_score,
            "same_cosine_distance": sep["same_cosine_distance"],
            "diff_cosine_distance": sep["diff_cosine_distance"],
            "separation_margin": sep["separation_margin"],
        }
        if pca is not None:
            evr = pca.explained_variance_ratio_
            row_base["pca_top1_explained_var"] = float(evr[0])
            row_base["pca_top10_explained_var"] = float(evr[:min(10, len(evr))].sum())
        if len(np.unique(y)) > 1 and len(x) > len(np.unique(y)):
            row_base["silhouette_cosine"] = float(silhouette_score(x, y, metric="cosine"))
        else:
            row_base["silhouette_cosine"] = float("nan")

        if "pca" in args.methods:
            out_path = out_dir / f"{name}_{args.split}_{args.docset_name}_pca.png"
            plot_embedding(x[:, :2], y, f"{name} {args.docset_name} PCA^t-{args.pca_dim} ({args.split})", out_path)
            summary_rows.append({**row_base, "projection": "pca", "projection_param": "first2"})

        if "tsne" in args.methods:
            for perplexity in args.perplexities:
                effective = min(float(perplexity), max(5.0, (len(x) - 1) / 3.0))
                emb = TSNE(
                    n_components=2,
                    perplexity=effective,
                    init="pca",
                    learning_rate="auto",
                    early_exaggeration=args.early_exaggeration,
                    metric="cosine",
                    random_state=args.seed,
                ).fit_transform(x)
                tag = f"tsne_p{effective:g}_ee{args.early_exaggeration:g}"
                np.savez(out_dir / f"{name}_{args.split}_{args.docset_name}_{tag}.npz", emb=emb, y=y, names=names, page_ids=page_ids)
                plot_embedding(emb, y, f"{name} {args.docset_name} t-SNE p={effective:g} ({args.split})", out_dir / f"{name}_{args.split}_{args.docset_name}_{tag}.png")
                summary_rows.append({**row_base, "projection": "tsne", "projection_param": f"perplexity={effective:g}, early_exaggeration={args.early_exaggeration:g}"})

        if "umap" in args.methods and umap_mod is not None:
            for n_neighbors in args.umap_neighbors:
                n_neighbors = max(2, min(int(n_neighbors), len(x) - 1))
                reducer = umap_mod.UMAP(
                    n_components=2,
                    n_neighbors=n_neighbors,
                    min_dist=args.umap_min_dist,
                    metric="cosine",
                    random_state=args.seed,
                )
                emb = reducer.fit_transform(x)
                tag = f"umap_n{n_neighbors}_md{args.umap_min_dist:g}"
                np.savez(out_dir / f"{name}_{args.split}_{args.docset_name}_{tag}.npz", emb=emb, y=y, names=names, page_ids=page_ids)
                plot_embedding(emb, y, f"{name} {args.docset_name} UMAP n={n_neighbors} ({args.split})", out_dir / f"{name}_{args.split}_{args.docset_name}_{tag}.png")
                summary_rows.append({**row_base, "projection": "umap", "projection_param": f"n_neighbors={n_neighbors}, min_dist={args.umap_min_dist:g}"})

    write_summary(out_dir, f"summary_{args.split}_{args.docset_name}", summary_rows)


if __name__ == "__main__":
    main()
