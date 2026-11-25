"""
Score the fg_VLAD and fg_SuperVLAD docsets of one BullingerDB run dir by running
eval_bullinger_metrics.py on each (PrePCA, then PCA-whitening fitted on the train
docset). All metric code lives there; this only loops over the aggregations.

Usage: python score_bullinger_run.py RUN_DIR [--pca 512] [--aggs fg_VLAD fg_SuperVLAD]
"""
import argparse
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument('run_dir')
parser.add_argument('--pca', type=int, default=512)
parser.add_argument('--aggs', nargs='+', default=['fg_VLAD', 'fg_SuperVLAD'])
args = parser.parse_args()

for agg in args.aggs:
    print(f"========== {agg}", flush=True)
    subprocess.run([sys.executable, '-u', 'eval_bullinger_metrics.py',
                    f"{args.run_dir}/docsets/test/{agg}", '--pca', str(args.pca)], check=True)
