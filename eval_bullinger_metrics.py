"""Score a finished BullingerDB run with the paper's full metric set.

arXiv 2605.30235 reports writer retrieval as page-level leave-one-out: each page
queries all remaining N-1 pages by cosine similarity, pages by the same writer are
relevant. It reports mAP, Top-1/5/10, and a temporal nDCG that replaces binary
relevance with a graded one, rel = 1 - |year_k - year_q| / T_max for same-writer
pages and 0 otherwise, so that retrieving a writer's page from the wrong decade
counts for less than one from the same year.

pipeline.py already computes mAP and Top-1, but not Top-5/10 and not nDCG, and it
prints rather than returns them. This reads the joblib-dumped docsets directly so a
completed run can be rescored without recomputing features.

Years come from letters.csv, joined on the letter_id embedded in each filename
(writerID_letterID_pageNo.png); coverage is 100% on both official splits.
"""
import argparse
import csv
import os

import joblib
import numpy as np
import torch
from sklearn.decomposition import PCA


def load_years(letters_csv):
    years = {}
    with open(letters_csv) as f:
        for row in csv.DictReader(f):
            y = (row.get('year') or '').strip()
            if y:
                years[row['letter_id']] = int(y)
    return years


def year_of(filename, years, sep='_'):
    parts = os.path.splitext(filename)[0].split(sep)
    return years.get(parts[1]) if len(parts) > 1 else None


def score(encs, writers, years, chunk=1024, device='cpu', verbose=False, gain='exp'):
    """Page-level leave-one-out retrieval scoring.

    encs    [N, D] document embeddings (normalized internally)
    writers [N]    writer id per document
    years   [N]    year per document, or -1 where unknown (those pages fall back to
                   binary relevance, so nDCG degrades gracefully rather than erroring)
    gain    'exp'  nDCG numerator 2**rel - 1, which is what arXiv 2605.30235 defines:
                   DCG_q = sum_k (2**rel_q(k) - 1) / log2(k+1).
            'lin'  numerator rel, the other common convention. Relevance here is
                   1 - |y_k - y_q| / T_max in [0, 1], where 2**rel - 1 is concave, so
                   the exponential form discounts partially-relevant hits harder and
                   the two are NOT interchangeable -- roughly 2 points apart on this
                   data. Default is 'exp' to match the paper.
    """
    dev = torch.device(device)
    X = torch.nn.functional.normalize(
        torch.tensor(np.asarray(encs), dtype=torch.float32, device=dev), p=2, dim=1)
    W = torch.tensor(np.asarray(writers), device=dev)
    Y = torch.tensor(np.asarray(years), dtype=torch.float32, device=dev)
    valid_year = Y >= 0
    if valid_year.any():
        t_max = float((Y[valid_year].max() - Y[valid_year].min()).item()) or 1.0
    else:
        t_max = 1.0
    if verbose:
        n_noyear = int((~valid_year).sum())
        print(f'{X.shape[0]} pages, {len(set(np.asarray(writers).tolist()))} writers, '
              f'{n_noyear} without a year')
        if valid_year.any():
            print(f'year span {int(Y[valid_year].min())}-{int(Y[valid_year].max())}, '
                  f'T_max={t_max:.0f}')

    N = X.shape[0]
    aps, ndcgs, top = [], [], {1: 0, 5: 0, 10: 0}
    n_scored = 0
    discount = 1.0 / torch.log2(torch.arange(2, N + 1, device=dev, dtype=torch.float32))
    ranks = torch.arange(1, N, device=dev, dtype=torch.float32)

    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        sims = X[s:e] @ X.T
        rows = torch.arange(s, e, device=dev)
        sims[torch.arange(e - s, device=dev), rows] = -float('inf')   # drop self
        order = torch.argsort(sims, dim=1, descending=True)[:, :N - 1]
        rel = (W[order] == W[rows].unsqueeze(1)).float()

        for i in range(e - s):
            r = rel[i]
            if r.sum() == 0:
                continue
            aps.append(((torch.cumsum(r, 0) / ranks)[r > 0]).mean().item())
            for k in top:
                top[k] += int(r[:k].sum() > 0)
            yq, yk = Y[rows[i]], Y[order[i]]
            ok = (yk >= 0) & (yq >= 0)
            grade = torch.where(ok, 1.0 - (yk - yq).abs() / t_max, torch.ones_like(yk))
            grade = grade.clamp(min=0.0) * r
            if gain == 'exp':
                # 2**rel - 1, applied before both DCG and IDCG. Monotonic in rel, so
                # sorting grade and then transforming is the same as transforming and
                # then sorting -- the ideal ranking is unchanged.
                grade = torch.pow(2.0, grade) - 1.0
                grade = grade * r          # keep non-matching writers at exactly 0
            dcg = (grade * discount).sum()
            idcg = (torch.sort(grade, descending=True).values * discount).sum()
            ndcgs.append((dcg / idcg).item() if idcg > 0 else 0.0)
            n_scored += 1
        del sims, order, rel

    return {'mAP': float(np.mean(aps)), 'nDCG': float(np.mean(ndcgs)),
            'n_scored': n_scored,
            **{f'top{k}': top[k] / n_scored for k in top}}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('docset', help='joblib docset, e.g. <dump_run>/docsets/test/fg_VLAD')
    ap.add_argument('--letters_csv', default='/home/atuin/b292dc/b292dc24/SSL_ViT_WR_data/'
                                             'bullingerdb/letters.csv')
    ap.add_argument('--sep', default='_')
    ap.add_argument('--chunk', type=int, default=1024,
                    help='Query rows scored at a time; the full 16502x16502 ranking would '
                         'be ~2.2 GB as int64 on top of the similarity matrix.')
    ap.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    ap.add_argument('--gain', default='exp', choices=['exp', 'lin'],
                    help="nDCG gain. 'exp' is 2**rel - 1, the form arXiv 2605.30235 "
                         "defines and the default here; 'lin' is plain rel. Everything "
                         "else about the metric already matches the paper: the relevance "
                         "grading, T_max read from the data (51 on BullingerDB, as the "
                         "paper states), IDCG by sorting, the sum to N-1, and the mean "
                         "over queries.")
    ap.add_argument('--pca', type=int, default=None, metavar='D',
                    help='Also score after fitting PCA(n_components=D, whiten=True) on the '
                         'TRAIN docset and applying it to test, which is what '
                         'retrieval.py does for its PCA^t_<D> rows. Needs --train_docset.')
    ap.add_argument('--train_docset', default=None,
                    help='Train-side docset the PCA is fitted on; defaults to the test path '
                         'with /test/ swapped for /train/.')
    args = ap.parse_args()

    docset = joblib.load(args.docset)
    docs = list(docset.values())
    encs = np.vstack([np.asarray(d.encoding).reshape(1, -1) for d in docs])
    writers = np.array([d.writer_id for d in docs])
    years_map = load_years(args.letters_csv)
    years = np.array([year_of(d.filename, years_map, args.sep) or -1 for d in docs])

    res = score(encs, writers, years, chunk=args.chunk, device=args.device,
                verbose=True, gain=args.gain)
    print()
    print('--- PrePCA ---')
    print(f"scored {res['n_scored']} queries "
          f"(queries with no same-writer page are skipped)")
    print(f"  mAP     {100 * res['mAP']:6.2f}")
    print(f"  nDCG    {100 * res['nDCG']:6.2f}   (temporal, gain={args.gain})")
    for k in (1, 5, 10):
        print(f"  Top-{k:<2}  {100 * res[f'top{k}']:6.2f}")

    if args.pca:
        train_path = args.train_docset or args.docset.replace('/test/', '/train/')
        train_docs = list(joblib.load(train_path).values())
        train_encs = np.vstack([np.asarray(d.encoding).reshape(1, -1) for d in train_docs])
        print()
        print(f'--- PCA^t_{args.pca} (fitted on {train_encs.shape[0]} train pages, whiten=True) ---')
        # Guard the degenerate case. Asking for as many components as the data has
        # dimensions can include directions whose variance is exactly 0 -- the
        # cls_SumPooling train matrix here is 384-dimensional but has numerical rank
        # 376. Whitening divides by sqrt(variance), so those directions get amplified
        # by ~1e7 and swamp the cosine similarity: scoring cls_SumPooling at
        # n_components=384 gives mAP 4.40, against 75.18 once the zero-variance
        # direction is dropped (and 75.20 from the pipeline's own run, whose LAPACK
        # build evidently discarded it). The value at full rank is not meaningful,
        # and it is reproducible, so it looks like a result rather than an artifact.
        pca = PCA(n_components=args.pca, whiten=True)
        pca.fit(train_encs)
        keep = int((pca.explained_variance_ > 1e-9).sum())
        if keep < args.pca:
            print(f'  NOTE: only {keep} of {args.pca} components have non-zero variance; '
                  f'refitting with {keep} to avoid whitening a null direction')
            pca = PCA(n_components=keep, whiten=True).fit(train_encs)
        res_p = score(pca.transform(encs), writers, years,
                      chunk=args.chunk, device=args.device, gain=args.gain)
        print(f"  mAP     {100 * res_p['mAP']:6.2f}   ({100 * (res_p['mAP'] - res['mAP']):+.2f} vs PrePCA)")
        print(f"  nDCG    {100 * res_p['nDCG']:6.2f}   ({100 * (res_p['nDCG'] - res['nDCG']):+.2f})")
        for k in (1, 5, 10):
            print(f"  Top-{k:<2}  {100 * res_p[f'top{k}']:6.2f}   "
                  f"({100 * (res_p[f'top{k}'] - res[f'top{k}']):+.2f})")


if __name__ == '__main__':
    main()
