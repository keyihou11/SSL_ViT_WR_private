"""Build a writer-disjoint train/val re-split of BullingerDB for supervised training.

Why not the official split: its training half is 164 writers of which 100 have a
single page and five have 412-1131, so there is no usable middle. Capping at K pages
per writer leaves either 64 writers x 2 pages or 5 writers -- neither can train a
metric-learning model. The official TEST half is far healthier: 632 writers, no
singletons, top-10 writers hold 35.4% of pages rather than 95.3%.

So this re-splits the official test half by writer. Results from it are NOT comparable
to the paper's 78.3 mAP, which is defined on the official split; the official split is
still the one to use for that comparison (see run_infer_bullinger_paperstride32.sh).

Pages are symlinked, not copied.
"""
import argparse
import os
import random
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', default='/home/atuin/b292dc/b292dc24/SSL_ViT_WR_data/'
                                     'bullingerdb/bullingerdb-wr-binary/test')
    ap.add_argument('--out', default='/home/atuin/b292dc/b292dc24/SSL_ViT_WR_data/'
                                     'bullingerdb/bullingerdb-wr-binary-resplit')
    ap.add_argument('--min_pages', type=int, default=6,
                    help='Drop writers with fewer pages than this. 6 keeps 337 of 632 '
                         'writers, each with at least twice ICDAR17\'s 3 pages per writer.')
    ap.add_argument('--val_frac', type=float, default=0.2)
    ap.add_argument('--sep', default='_', help='Writer-ID separator in filenames.')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    by_writer = defaultdict(list)
    for fn in sorted(os.listdir(args.src)):
        by_writer[fn.split(args.sep)[0]].append(fn)

    kept = {w: fs for w, fs in by_writer.items() if len(fs) >= args.min_pages}
    dropped_pages = sum(len(fs) for w, fs in by_writer.items() if w not in kept)
    print(f'source: {len(by_writer)} writers, {sum(len(v) for v in by_writer.values())} pages')
    print(f'min_pages={args.min_pages}: keep {len(kept)} writers, '
          f'{sum(len(v) for v in kept.values())} pages '
          f'(dropped {len(by_writer) - len(kept)} writers / {dropped_pages} pages)')

    writers = sorted(kept)
    random.Random(args.seed).shuffle(writers)
    n_val = int(round(len(writers) * args.val_frac))
    split = {'val': writers[:n_val], 'train': writers[n_val:]}

    for name, ws in split.items():
        d = os.path.join(args.out, name)
        os.makedirs(d, exist_ok=True)
        n = 0
        for w in ws:
            for fn in kept[w]:
                link = os.path.join(d, fn)
                if not os.path.islink(link):
                    os.symlink(os.path.join(args.src, fn), link)
                n += 1
        counts = [len(kept[w]) for w in ws]
        print(f'{name:5s}: {len(ws):3d} writers, {n:5d} pages '
              f'(per writer min {min(counts)} / median {sorted(counts)[len(counts)//2]} '
              f'/ max {max(counts)})')

    assert not (set(split['train']) & set(split['val'])), 'splits share a writer'
    print('writer-disjoint: confirmed')


if __name__ == '__main__':
    main()
