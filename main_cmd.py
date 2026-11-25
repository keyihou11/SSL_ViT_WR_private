import argparse
from pathlib import Path
from pipeline import run_experiment
import datetime
import petname

def bool_flag(s):
    """
    Parse boolean arguments from the command line.
    """
    FALSY_STRINGS = {"off", "false", "0"}
    TRUTHY_STRINGS = {"on", "true", "1"}
    if s.lower() in FALSY_STRINGS:
        return False
    elif s.lower() in TRUTHY_STRINGS:
        return True
    else:
        raise argparse.ArgumentTypeError("invalid value for a boolean flag")

def get_args_parser():
    parser = argparse.ArgumentParser('AttMask', add_help=False)
    
    parser.add_argument('--ssl_method', default="dino", type=str, 
                        choices=['dino', 'attmask'],
                        help="Which SSL method to run")
    
    parser.add_argument('--incremental_pca_batchsize', default=-1, type=int, help="Used during Retrieval")
    parser.add_argument('--stride_factor_eval', default=1, type=float, help="Used during Retrieval")
    parser.add_argument('--force_keypoints', default=False, type=bool_flag, help="Force new keypoints to be created. Set this to true if something changed about keypoint creation and run directory already exists.")
    parser.add_argument('--aggregate_cls', type=bool_flag, default=True, help="what to aggregate?")
    parser.add_argument('--aggregate_fg', type=bool_flag, default=True, help="what to aggregate?")
    parser.add_argument('--aggregate_vlad', type=bool_flag, default=True, help="what to aggregate?")
    parser.add_argument('--aggregate_bvlad', type=bool_flag, default=False, help="what to aggregate?")
    parser.add_argument('--aggregate_supervlad', type=bool_flag, default=False, help="Aggregate with soft top-k SuperVLAD-style encoding?")
    parser.add_argument('--aggregate_supervised', type=bool_flag, default=False, help="Aggregate with an already-trained GatedVLADAggregator (see train_supervised_aggregator.py). Loads both the aggregator and its architecture hyperparameters from --checkpoint; only meaningful with --aggregate_fg true (the aggregator was trained on foreground patch tokens).")
    parser.add_argument('--aggregate_sum', type=bool_flag, default=True, help="what to aggregate?")
    parser.add_argument('--aggregate_all', type=bool_flag, default=False, help="Aggregate all features?")

    parser.add_argument('--aggregate_vlad_centroids', default=100, type=int, help="How many centroids to use for VLAD?")
    parser.add_argument('--aggregate_max_descriptors', default=0, type=int,
                        help="Cap on local descriptors pooled per page (0 = no cap, the "
                             "previous behaviour). arXiv 2605.30235 uses 2000; this repo "
                             "pools every foreground token, a median of ~5700 per page on "
                             "BullingerDB at stride 224, so set 2000 to match the paper.")
    parser.add_argument('--aggregate_supervlad_topk', default=5, type=int, help="How many nearest centroids receive each descriptor in SuperVLAD.")
    parser.add_argument('--aggregate_supervlad_alpha', default=10.0, type=float, help="Soft assignment sharpness for SuperVLAD. Larger values approach hard VLAD.")
    parser.add_argument('--extract_threshold_foreground', default=1, type=int, help="How many foreground pixels to consider a patch as FG patch?")
    parser.add_argument('--extract_train', type=bool_flag, default=True, help="what to extract?")
    parser.add_argument('--extract_test', type=bool_flag, default=True, help="what to extract?")
    parser.add_argument('--extract_all', type=bool_flag, default=False, help="Extract all features?")
    
    # params for window extraction
    parser.add_argument('--dataset_window_size', default=256, type=int, help="Window size for dataset patches.")
    parser.add_argument('--model_image_size', default=224, type=int, help="Image size for the model.")
    parser.add_argument('--dataset_stride', default=224, type=int, help="Stride for dataset patches.")
    parser.add_argument('--keypoint_mode', default='grid', type=str,
                        choices=['grid', 'sift', 'sift_cluster'],
                        help="How patch centres are chosen. 'grid' walks a uniform lattice at "
                             "model_image_size*stride_factor_eval. 'sift' puts them at SIFT keypoints, "
                             "which is what the BullingerDB paper's baselines use and what suits a "
                             "sparse corpus: on BullingerDB only ~10%% of grid windows clear the "
                             "foreground test, against ~42%% on ICDAR17, so a lattice spends most of "
                             "its windows on blank paper. Ignored when --force_single_shot is set.")
    parser.add_argument('--n_per_page', default=2000, type=int,
                        help="Keypoints kept per page for the sift modes (the paper uses 2000).")
    parser.add_argument('--d_min_distance', default=15, type=int,
                        help="Minimum pixel distance between kept keypoints for the sift modes.")
    # Paper-protocol switches (Raven et al., ICDAR 2024, Sec. 3.2/4.3). All off by default
    # so earlier scripts reproduce unchanged.
    parser.add_argument('--window_min_fg', default=0.0, type=float,
                        help="Grid mode: keep a window only if more than this fraction of its pixels "
                             "is foreground (paper: 0.025). 0 keeps every window.")
    parser.add_argument('--stride_factor_train', default=-1, type=float,
                        help="Stride factor for the TRAIN set (codebook + PCA), independent of "
                             "--stride_factor_eval (paper: 1.0, i.e. non-overlapping 224 windows). "
                             "<=0 reuses the eval stride.")
    parser.add_argument('--codebook_ratio', default=0.2, type=float,
                        help="Fraction of each train page's descriptors used to fit the k-means "
                             "codebook (paper does not subsample: 1.0).")
    
    # what folder structure
    parser.add_argument('--train_images', type=str, default="/data/traven/iam/binary", help="Path to training images.")
    parser.add_argument('--test_images', type=str, default="/data/traven/iam/binary", help="Path to test images.")
    parser.add_argument('--dump_run', type=str, default="/data/traven/runs/iam/004", help="Path to dump training data.")
    parser.add_argument('--checkpoint', type=str, default="/data/amatei/experiments/004.pth", help="checkpoint to use for eval")

    # eval params
    parser.add_argument('--eval_pca_dims', nargs='+', type=int, default=[384],
        help="PCA-whitening dims for retrieval. Default 384 = what every run got before this "
             "flag was actually passed to Retrieval (it used to be ignored).")
    parser.add_argument('--label_authorid_stopchar', type=str, default="-", help="Separator character in image filenames before which everything is the writer ID (e.g. '-' for ICDAR17's '1000-IMG_MAX_....png', '_' for BullingerDB's '8055_3521_0002.png').")
    parser.add_argument('--model_checkpoint_loadmode', type=str, default="dinov2", help="Path to training images.")
    parser.add_argument('--force_single_shot', type=bool_flag, default=False, help="only use 1 patch per document?")

    # what parts to run
    parser.add_argument('--train', type=bool_flag, default=False, help="Whether to train the model.")
    parser.add_argument('--extract', type=bool_flag, default=True, help="Whether to run inference.")
    parser.add_argument('--aggregate', type=bool_flag, default=True, help="Whether to aggregate results.")
    parser.add_argument('--retrieval', type=bool_flag, default=True, help="Whether to run prediction.")

    parser.add_argument('--arch', default='vit_small', type=str,
        choices=['vit_tiny', 'vit_small', 'vit_base', 'vit_large'],
        help="""Name of architecture to train. For quick experiments with ViTs,
        we recommend using vit_tiny or vit_small.""")
    
    parser.add_argument('--patch_size', default=16, type=int, help="""Size in pixels
        of input square patches - default 16 (for 16x16 patches). Using smaller
        values leads to better performance but requires more memory. Applies only
        for ViTs (vit_tiny, vit_small and vit_base). If <16, we recommend disabling
        mixed precision training (--use_fp16 false) to avoid unstabilities.""")
    
    return parser

if __name__ == '__main__':
    parser = argparse.ArgumentParser('WR', parents=[get_args_parser()])
    args = parser.parse_args()
    
    print(args)
    run_experiment(args)