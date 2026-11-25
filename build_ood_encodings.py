"""
Encode an in-domain run and pages from another dataset into ONE aggregation space, so that
analyze_retrieval_confidence.py can rank out-of-domain queries against the in-domain gallery.

The codebook is fitted on the in-domain train split's fg tokens (all of them, as the paper
protocol does with --codebook_ratio 1.0), then the in-domain train/test pages and a random
sample of out-of-domain pages are aggregated with it, using the repo's own VLAD / SuperVLAD
with the pipeline's settings. Both runs must have been extracted with the same checkpoint and
foreground threshold; only the aggregation is redone here, from the cached per-page features.

Output: <out>.npz with <method>_{train,test,ood} encodings and <out>_docs.pkl with the documents.
"""
import argparse
import copy
import os
import sys

import joblib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aggregators import VLAD, SuperVLAD  # noqa: E402
from features import FeatureLoaderFromDir  # noqa: E402
from helpers import EncToNone, clean_descriptors  # noqa: E402


def load_docset(run_dir, split, method="fg_VLAD"):
    ds = joblib.load(os.path.join(run_dir, "docsets", split, method))
    for d in ds.values():
        d.encoding = None
        d.descriptors = None
    return ds


def subset(ds, n, seed):
    """A copy of the DocumentSet holding n random documents (all if n <= 0)."""
    keys = sorted(ds.documents)
    if 0 < n < len(keys):
        keys = [keys[i] for i in sorted(np.random.default_rng(seed).choice(len(keys), n, replace=False))]
    out = copy.copy(ds)
    out.documents = {k: ds.documents[k] for k in keys}
    out.docs = list(out.documents.values())
    return out


def encode(encoding, ds, feature_dir):
    EncToNone()(ds)
    encoding.from_dir = feature_dir
    encoding(ds)
    return np.concatenate([d.encoding.reshape(1, -1) for d in ds.docs], axis=0).astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in_run", required=True, help="In-domain run dir with docsets/ and features_{train,test}/fg.")
    p.add_argument("--ood_run", required=True, help="Other dataset's run dir with docsets/test and features_test/fg.")
    p.add_argument("--ood_name", required=True)
    p.add_argument("--ood_n", type=int, default=2000, help="Random out-of-domain test pages to encode (<=0: all).")
    p.add_argument("--methods", nargs="+", default=["fg_VLAD", "fg_SuperVLAD"])
    p.add_argument("--n_clusters", type=int, default=100)
    p.add_argument("--supervlad_topk", type=int, default=5)
    p.add_argument("--supervlad_alpha", type=float, default=10.0)
    p.add_argument("--codebook_ratio", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True, help="Output path prefix (.npz is appended).")
    args = p.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    # VLAD._train_impl dumps cluster_centers.pkl into the cwd; keep it out of the repo.
    os.chdir(os.path.dirname(os.path.abspath(args.out)))
    np.random.seed(args.seed)

    train = load_docset(args.in_run, "train")
    test = load_docset(args.in_run, "test")
    ood = subset(load_docset(args.ood_run, "test"), args.ood_n, args.seed)
    print(f"in-domain train {len(train)}, test {len(test)}; {args.ood_name} {len(ood)} pages")

    vlad = VLAD(n_clusters=args.n_clusters, gmp=False)
    FeatureLoaderFromDir(os.path.join(args.in_run, "features_train", "fg"), ratio=args.codebook_ratio)(train)
    vlad.train(train)
    clean_descriptors(train)

    arrays = {"ood_name": np.array(args.ood_name)}
    for method in args.methods:
        if method == "fg_VLAD":
            enc = vlad
        elif method == "fg_SuperVLAD":
            # Same codebook as VLAD, exactly like the pipeline (SuperVLAD trains its own k-means
            # there; sharing it here keeps the two methods comparable and saves a fit).
            enc = SuperVLAD(n_clusters=args.n_clusters, top_k=args.supervlad_topk, alpha=args.supervlad_alpha)
            enc.kmeans, enc.kdt, enc.cluster_centers, enc.trained = vlad.kmeans, vlad.kdt, vlad.cluster_centers, True
        else:
            raise ValueError(f"unsupported method {method}")
        enc.n_workers = args.workers
        enc.max_descriptors = 0
        for split, ds, run, sub in (("train", train, args.in_run, "features_train"),
                                    ("test", test, args.in_run, "features_test"),
                                    ("ood", ood, args.ood_run, "features_test")):
            arrays[f"{method}_{split}"] = encode(enc, ds, os.path.join(run, sub, "fg"))
            print(method, split, arrays[f"{method}_{split}"].shape, flush=True)

    np.savez(args.out + ".npz", **arrays)
    for ds in (train, test, ood):
        EncToNone()(ds)
    joblib.dump({"train": train.docs, "test": test.docs, "ood": ood.docs}, args.out + "_docs.pkl")
    print("wrote", args.out + ".npz")


if __name__ == "__main__":
    main()
