# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Based on DINO and iBOT libraries:
https://github.com/facebookresearch/dino
https://github.com/bytedance/ibot
"""

import argparse
from collections import defaultdict
import os
import sys
import datetime
import time
import math
import json
import petname

import numpy as np
from tqdm import tqdm
from docloader import icdar2017patcher
import utils
from attmask import AttMask
import models
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.backends.cudnn as cudnn
import torch.nn.functional as F

from pathlib import Path

from PIL import Image

# OSError: image file is truncated (45 bytes not processed)
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

from torchvision import transforms, datasets
from torchvision.transforms import functional as TF
from kornia import morphology as morph

from torch.utils.tensorboard import SummaryWriter
from models.head import iBOTHead
from loader import ImageFolderMask, ImageFolderInstance
# from evaluation.unsupervised.unsup_cls import eval_pred
# from evaluation.eval_knn import extract_features, knn_classifier

def get_args_parser():
    parser = argparse.ArgumentParser('AttMask', add_help=False)

    parser.add_argument('--sanity_check', default=False, type=utils.bool_flag)


    # Model parameters
    parser.add_argument('--arch', default='vit_small', type=str,
        choices=['vit_tiny', 'vit_small', 'vit_base', 'vit_large'],
        help="""Name of architecture to train. For quick experiments with ViTs,
        we recommend using vit_tiny or vit_small.""")
    parser.add_argument('--patch_size', default=16, type=int, help="""Size in pixels
        of input square patches - default 16 (for 16x16 patches). Using smaller
        values leads to better performance but requires more memory. Applies only
        for ViTs (vit_tiny, vit_small and vit_base). If <16, we recommend disabling
        mixed precision training (--use_fp16 false) to avoid unstabilities.""")
    parser.add_argument('--num_class_tokens', default=1, type=int, help="""Number of class tokens to 
                        be used. The final output is the concatenation of the class tokens.""")
    parser.add_argument('--out_dim', default=256, type=int, help="""Dimensionality of
        output for [CLS] token.""")
    parser.add_argument('--patch_out_dim', default=256, type=int, help="""Dimensionality of
        output for patch tokens.""")
    parser.add_argument('--shared_head', default=False, type=utils.bool_flag, help="""Wether to share 
        the same head for [CLS] token output and patch tokens output. When set to false, patch_out_dim
        is ignored and enforced to be same with out_dim. (Default: False)""")
    parser.add_argument('--shared_head_teacher', default=True, type=utils.bool_flag, help="""See above.
        Only works for teacher model. (Defeault: True)""")
    parser.add_argument('--norm_last_layer', default=True, type=utils.bool_flag,
        help="""Whether or not to weight normalize the last layer of the head.
        Not normalizing leads to better performance but can make the training unstable.
        In our experiments, we typically set this paramater to False with vit_small and True with vit_base.""")
    parser.add_argument('--momentum_teacher', default=0.996, type=float, help="""Base EMA
        parameter for teacher update. The value is increased to 1 during training with cosine schedule.
        We recommend setting a higher value with small batches: for example use 0.9995 with batch size of 256.""")
    parser.add_argument('--norm_in_head', default=None,
        help="Whether to use batch normalizations in projection head (Default: None)")
    parser.add_argument('--act_in_head', default='gelu',
        help="Whether to use batch normalizations in projection head (Default: gelu)")
    parser.add_argument('--use_masked_im_modeling', default=True, type=utils.bool_flag,
        help="Whether to use masked image modeling (mim) in backbone (Default: True)")
    parser.add_argument('--pred_ratio', default=0.3, type=float, nargs='+', help="""Ratio of partial prediction.
        If a list of ratio is specified, one of them will be randomly choosed for each patch.""")
    parser.add_argument('--pred_ratio_var', default=0, type=float, nargs='+', help="""Variance of partial prediction
        ratio. Length should be indentical to the length of pred_ratio. 0 for disabling. """)
    parser.add_argument('--pred_shape', default='attmask_high', type=str, help="""Shape of partial prediction. 
                        Select between attmask_high, attmask_hint, attmask_low, rand or block""")
    parser.add_argument('--pred_start_epoch', default=0, type=int, help="""Start epoch to perform masked
        image prediction. We typically set this to 50 for swin transformer. (Default: 0)""")
    parser.add_argument('--lambda1', default=1.0, type=float, help="""loss weight for dino
        loss over [CLS] tokens (Default: 1.0)""")
    parser.add_argument('--lambda2', default=1.0, type=float, help="""loss weight for beit 
        loss over masked patch tokens (Default: 1.0)""")
    parser.add_argument('--use_crop_consistency', default=False, type=utils.bool_flag,
        help='Add self-supervised same-page multi-crop consistency regularization.')
    parser.add_argument('--crop_consistency_lambda', default=0.01, type=float,
        help='Weight for same-page crop consistency loss.')
    parser.add_argument('--crop_consistency_target', default='patch', type=str,
        choices=['cls', 'patch', 'both'],
        help='Backbone feature target for crop consistency.')
    parser.add_argument('--crop_consistency_fg_pixels', default=1, type=int,
        help='Minimum foreground pixels for patch-summary crop consistency.')
    parser.add_argument('--crop_consistency_inv_weight', default=1.0, type=float,
        help='VICReg invariance weight for crop consistency.')
    parser.add_argument('--crop_consistency_var_weight', default=1.0, type=float,
        help='VICReg variance weight for crop consistency.')
    parser.add_argument('--crop_consistency_cov_weight', default=0.04, type=float,
        help='VICReg covariance weight for crop consistency.')
    parser.add_argument('--use_local_vicreg', default=False, type=utils.bool_flag,
        help='Add foreground patch-level VICReg with mutual-nearest-neighbor matching.')
    parser.add_argument('--local_vicreg_lambda', default=0.01, type=float,
        help='Weight for foreground patch-level VICReg loss.')
    parser.add_argument('--local_vicreg_fg_pixels', default=1, type=int,
        help='Minimum foreground pixels for local VICReg patch matching.')
    parser.add_argument('--local_vicreg_max_matches', default=32, type=int,
        help='Maximum mutual-nearest-neighbor pairs retained per image and crop pair.')
    parser.add_argument('--local_vicreg_min_similarity', default=0.0, type=float,
        help='Minimum cosine similarity for local VICReg patch pairs.')
    parser.add_argument('--local_vicreg_inv_weight', default=1.0, type=float,
        help='VICReg invariance weight for local patch pairs.')
    parser.add_argument('--local_vicreg_var_weight', default=1.0, type=float,
        help='VICReg variance weight for local patch pairs.')
    parser.add_argument('--local_vicreg_cov_weight', default=0.04, type=float,
        help='VICReg covariance weight for local patch pairs.')
    parser.add_argument('--use_cluster_vicreg', default=False, type=utils.bool_flag,
        help='Add VLAD-aligned cluster-wise VICReg on foreground patch residuals.')
    parser.add_argument('--cluster_vicreg_lambda', default=0.01, type=float,
        help='Weight for cluster-wise VICReg loss.')
    parser.add_argument('--cluster_vicreg_clusters', default=100, type=int,
        help='Number of online clusters used by cluster-wise VICReg.')
    parser.add_argument('--cluster_vicreg_topk', default=5, type=int,
        help='Number of nearest clusters receiving each patch token.')
    parser.add_argument('--cluster_vicreg_alpha', default=10.0, type=float,
        help='Soft assignment sharpness. Larger values approach hard VLAD.')
    parser.add_argument('--cluster_vicreg_fg_pixels', default=1, type=int,
        help='Minimum foreground pixels for tokens used by cluster-wise VICReg.')
    parser.add_argument('--cluster_vicreg_momentum', default=0.99, type=float,
        help='EMA momentum for online cluster-center updates.')
    parser.add_argument('--cluster_vicreg_overlap_only', default=False, type=utils.bool_flag,
        help="Restrict the cluster-VICReg invariance term to patch tokens whose crops cover "
             "the SAME part of the page. The two global crops are independent "
             "RandomResizedCrops of one window, so by default the term asks each cluster's "
             "aggregate to be identical across two different pieces of handwriting -- i.e. "
             "it asks the patch tokens to discard exactly the local detail that writer "
             "retrieval reads. That matches what was measured: on ICDAR17 the variants "
             "improve the CLS-token proxy (0.797 -> 0.805-0.809) while the full "
             "patch-token pipeline falls from 80.9 to 73. With this on, invariance is "
             "asked only of the shared region, so it constrains appearance (blur, "
             "erosion/dilation) rather than content.")
    parser.add_argument('--cluster_vicreg_min_mass', default=1e-3, type=float,
        help='Minimum assignment mass for a cluster to be compared across views.')
    parser.add_argument('--cluster_vicreg_weight_power', default=0.0, type=float,
        help='Exponent p for per-cluster invariance weights n_k^p; 0 is uniform, '
             '0.5 is square-root occupancy, and 1 is sample-count weighting.')
    parser.add_argument('--cluster_vicreg_learnable_weights', default=False, type=utils.bool_flag,
        help='Learn a regularized softmax weight for each cluster.')
    parser.add_argument('--cluster_vicreg_learnable_ratio', default=0.5, type=float,
        help='Fraction of cluster weight controlled by learned logits; the rest stays uniform.')
    parser.add_argument('--cluster_vicreg_weight_temperature', default=1.0, type=float,
        help='Softmax temperature for learnable cluster weights.')
    parser.add_argument('--cluster_vicreg_weight_reg', default=0.01, type=float,
        help='KL-to-uniform regularization applied to learnable cluster weights.')
    parser.add_argument('--cluster_vicreg_weight_lr_scale', default=1.0, type=float,
        help='Learning-rate multiplier for learnable cluster logits.')
    parser.add_argument('--cluster_vicreg_inv_weight', default=1.0, type=float,
        help='VICReg invariance weight for cluster-wise residuals.')
    parser.add_argument('--cluster_vicreg_var_weight', default=1.0, type=float,
        help='VICReg variance weight for cluster-wise residuals.')
    parser.add_argument('--cluster_vicreg_cov_weight', default=0.04, type=float,
        help='VICReg covariance weight for cluster-wise residuals.')
    parser.add_argument('--cluster_vicreg_use_gate', default=False, type=utils.bool_flag,
        help='Gate each foreground patch\'s cluster-assignment weight by a learned '
             'keep-vs-discard probability before it contributes to cluster residuals.')
    parser.add_argument('--cluster_vicreg_gate_discard_modes', default=1, type=int,
        help='Number of discard modes g for the keep/discard gate classifier '
             '(the classifier outputs 1+g softmax logits; index 0 is "keep"). '
             'g=0 makes the gate a no-op (keep probability always 1).')
    parser.add_argument('--cluster_vicreg_gate_lr_scale', default=1.0, type=float,
        help='Learning-rate multiplier for the keep/discard gate parameters.')
    parser.add_argument('--cluster_vicreg_gate_init_bias', default=2.0, type=float,
        help='Initial bias on the gate\'s keep-mode logit (discard-mode biases stay '
             'at 0), so training starts close to but not exactly always-keep behavior.')

    # Temperature teacher parameters
    parser.add_argument('--warmup_teacher_temp', default=0.04, type=float,
        help="""Initial value for the teacher temperature: 0.04 works well in most cases.
        Try decreasing it if the training loss does not decrease.""")
    parser.add_argument('--teacher_temp', default=0.04, type=float, help="""Final value (after linear warmup)
        of the teacher temperature. For most experiments, anything above 0.07 is unstable. We recommend
        starting with the default value of 0.04 and increase this slightly if needed.""")
    parser.add_argument('--warmup_teacher_patch_temp', default=0.04, type=float, help="""See 
        `--warmup_teacher_temp`""")
    parser.add_argument('--teacher_patch_temp', default=0.07, type=float, help=""""See 
        `--teacher_temp`""")
    parser.add_argument('--warmup_teacher_temp_epochs', default=0, type=int,
        help='Number of warmup epochs for the teacher temperature (Default: 0).')

    # Training/Optimization parameters
    parser.add_argument('--use_fp16', type=utils.bool_flag, default=True, help="""Whether or not
        to use half precision for training. Improves training time and memory requirements,
        but can provoke instability and slight decay of performance. We recommend disabling
        mixed precision if the loss is unstable, if reducing the patch size or if training with bigger ViTs.""")
    parser.add_argument('--weight_decay', type=float, default=0.04, help="""Initial value of the
        weight decay. With ViT, a smaller value at the beginning of training works well.""")
    parser.add_argument('--weight_decay_end', type=float, default=0.4, help="""Final value of the
        weight decay. We use a cosine schedule for WD and using a larger decay by
        the end of training improves performance for ViTs.""")
    parser.add_argument('--clip_grad', type=float, default=3.0, help="""Maximal parameter
        gradient norm if using gradient clipping. Clipping with norm .3 ~ 1.0 can
        help optimization for larger ViT architectures. 0 for disabling.""")
    parser.add_argument('--batch_size_per_gpu', default=128, type=int,
        help='Per-GPU batch-size : number of distinct images loaded on one GPU.')
    parser.add_argument('--epochs', default=100, type=int, help='Number of epochs of training.')
    parser.add_argument('--freeze_last_layer', default=1, type=int, help="""Number of epochs
        during which we keep the output layer fixed. Typically doing so during
        the first epoch helps training. Try increasing this value if the loss does not decrease.""")
    parser.add_argument("--lr", default=0.001, type=float, help="""Learning rate at the end of
        linear warmup (highest LR used during training). The learning rate is linearly scaled
        with the batch size, and specified here for a reference batch size of 256.""")
    parser.add_argument("--warmup_epochs", default=10, type=int,
        help="Number of epochs for the linear learning-rate warm up.")
    parser.add_argument('--min_lr', type=float, default=1e-6, help="""Target LR at the
        end of optimization. We use a cosine LR schedule with linear warmup.""")
    parser.add_argument('--optimizer', default='adamw', type=str,
        choices=['adamw', 'sgd', 'lars'], help="""Type of optimizer. We recommend using adamw with ViTs.""")
    parser.add_argument('--load_from', default=None, help="""Path to load checkpoints to resume training.""")
    parser.add_argument('--drop_path', type=float, default=0.1, help="""Drop path rate for student network.""")

    # Eval parameters
    parser.add_argument('--n_last_blocks', default=1, type=int, help="""Concatenate [CLS] tokens
        for the `n` last blocks. We use `n=1` all the time for k-NN evaluation.""")
    parser.add_argument('--avgpool_patchtokens', default=0, choices=[0, 1, 2], type=int,
        help="""Whether or not to use global average pooled features or the [CLS] token.
        We typically set this to 1 for BEiT and 0 for models with [CLS] token (e.g., DINO).
        we set this to 2 for base-size models with [CLS] token when doing linear classification.""")
    parser.add_argument('--use_cuda', default=True, type=utils.bool_flag,
        help="Should we store the features on GPU? We recommend setting this to False if you encounter OOM")

    # Augmentation
    parser.add_argument('--augmentation', default='morph', type=str, choices=['ibot', 'morph'],
        help="""Set augmentation strategy (default: %(default)s)""")

    # Multi-crop parameters
    parser.add_argument('--global_crops_number', type=int, default=2, help="""Number of global
        views to generate. Default is to use two global crops. """)
    parser.add_argument('--global_crops_scale', type=float, nargs='+', default=(0.4, 1.),
        help="""Scale range of the cropped image before resizing, relatively to the origin image.
        Used for large global view cropping. When disabling multi-crop (--local_crops_number 0), we
        recommand using a wider range of scale ("--global_crops_scale 0.14 1." for example)""")
    parser.add_argument('--local_crops_number', type=int, default=8, help="""Number of small
        local views to generate. Set this parameter to 0 to disable multi-crop training.
        When disabling multi-crop we recommend to use "--global_crops_scale 0.14 1." """)
    parser.add_argument('--local_crops_scale', type=float, nargs='+', default=(0.05, 0.4),
        help="""Scale range of the cropped image before resizing, relatively to the origin image.
        Used for small local view cropping of multi-crop.""")

    # Attention parameters
    parser.add_argument('--masking_prob', type=float, default=0.5, help=""""Perform token masking 
                        based on attention with specific probability, works only for --pred_shape attmask_high, attmask_hint, attmask_low""")
    parser.add_argument('--show_max', type=float, default=0.1, help="The top salient tokens from which a random sample will be revealed")
    
    # Misc
    parser.add_argument('--backend', default='nccl', choices=['nccl', 'gloo'], type=str, help='Specify backend nccl or gloo')
    parser.add_argument('--data_path', default='/data/traven/icdar17/train_binary', type=str,
        help='Please specify path to the ImageNet training data.')
    parser.add_argument('--overlap', default=0.5, type=float, help='Percent of overlap.')
    parser.add_argument('--at_least_white', default=0.00, type=float, help='Minimum amount of white pixels.')
    parser.add_argument('--window_size', default=256, type=int, help='Size of windows that are extracted from document images')
    parser.add_argument('--output_dir', default=".", type=str, help='Path to save logs and checkpoints into generated subdiretory. See --folder_name')
    parser.add_argument('--folder_name', default=None, type=str, help='Subdirectory to save checkpoints and logs. If None, defaults so <timestap>-<rnd_adjective>-<rnd_petname>')
    parser.add_argument('--saveckp_freq', default=3, type=int, help='Save checkpoint every x epochs.')
    parser.add_argument('--seed', default=0, type=int, help='Random seed.')
    parser.add_argument('--num_workers', default=10, type=int, help='Number of data loading workers per GPU.')
    parser.add_argument("--dist_url", default="env://", type=str, help="""url used to set up
        distributed training; see https://pytorch.org/docs/stable/distributed.html""")
    parser.add_argument("--local_rank", default=0, type=int, help="Please ignore and do not set this argument.")
    parser.add_argument("--subset", default=-1, type=int, help="The number of images per class that they would be use for "
                        "training (default -1). If -1, then all the availabe images are used.")
    parser.add_argument("--eval_every", default=1, type=int, help="How frequently to run evaluation (epochs)")
    parser.add_argument("--nb_knn", default=[10, 20, 100, 200], nargs='+', type=int,
                        help="Number of NN to use. 20 is usually working the best.")


    return parser


def compute_top1_and_map(tens, labels):
        tens = torch.nn.functional.normalize(tens, p=2, dim=1)
        cosine_sim = tens @ tens.T
        cosine_sim.diagonal().fill_(-float('inf'))
        ranking = torch.argsort(cosine_sim, descending=True)
        ranking = labels[ranking]
        ranking = ranking[:, :-1] # remove self from ranking
        
        aps = []
        correct = 0
        for i in range(len(ranking)):
            relevant = (ranking[i] == labels[i])
            if relevant.sum() == 0:
                continue
            
            correct += relevant[0]
            precision_at_k = torch.cumsum(relevant.float(), dim=0) / torch.arange(1, len(relevant) + 1, device=relevant.device)
            aps.append(torch.mean(precision_at_k[relevant]))
        
        if len(aps) == 0:
            raise RuntimeWarning("No matching labels found. Returning 0 for mAP and Top1")
            
        return correct / len(aps), sum(aps) / len(aps)

@torch.no_grad()
def eval_writerretrieval(model, dataloader, log_as=""):
    model.eval()
    features_per_page = defaultdict(list)
    writer_of_page = {}
    page_descriptors = torch.zeros((1182, 384)).cuda()
    for batch in tqdm(dataloader, total=len(dataloader), desc="Validation"):
        
        images, writers, pages = batch
        writers = writers.cuda()
        pages = pages.cuda()
        images = images.cuda()
        features = model(images, return_all_tokens=False, return_attention=False)  
        
        for feat, page, writer in zip(features, pages, writers):
            page_descriptors[page] += feat
            #features_per_page[page.item()].append(feat)
            writer_of_page[page.item()] = writer
            
    
    # page_descriptors = torch.zeros((len(features_per_page), feat.shape[-1])).cuda()
    # for k,v in features_per_page.items():
    #     page_descriptors[k] = torch.mean(torch.stack(v, dim=0), dim=0)
    # page_descriptors = torch.stack([
    #     torch.mean(torch.stack(feature_list, dim=0), dim=0)
    #     for page, feature_list in features_per_page.items()]).cuda()
    
    # page_writerids = torch.stack(list(writer_of_page.values())).cuda()
    page_writerids = torch.stack([writer_of_page[i] for i in range(len(writer_of_page))]).cuda()
    
    top1, mAP = compute_top1_and_map(page_descriptors, page_writerids)
    model.train()
    return {f'{log_as}_mAP': mAP.item(), f'{log_as}_Top1': top1.item()}
              


def train_attmask(args):
    utils.init_distributed_mode(args)
    utils.fix_random_seeds(args.seed)
    print("git:\n  {}\n".format(utils.get_sha()))
    print("\n".join("%s: %s" % (k, str(v)) for k, v in sorted(dict(vars(args)).items())))
    cudnn.benchmark = True


    # ============ preparing data ... ============
    match args.augmentation:
        case 'ibot':
            transform_train = DataAugmentationiBOT(
                args.global_crops_scale,
                args.local_crops_scale,
                args.global_crops_number,
                args.local_crops_number,
            )
        case 'morph':
            transform_train = DataAugmentationMorph(
                args.global_crops_scale,
                args.local_crops_scale,
                # args.global_crops_number,
                args.local_crops_number,
                patch_size=args.patch_size,
                drop_rate= 0 #0.5 if args.patch_size==16 else 0.75,
            )

    pred_size = args.patch_size

    


    dataset_train = ImageFolderMask(
        args.data_path, # here we use the path of the train split of imagenet
        transform=transform_train,
        patch_size=pred_size,
        pred_ratio=args.pred_ratio,
        pred_ratio_var=args.pred_ratio_var,
        pred_aspect_ratio=(0.3, 1/0.3),
        pred_shape=args.pred_shape,
        pred_start_epoch=args.pred_start_epoch,
        at_least_white=args.at_least_white,
        overlap=args.overlap
    )
    dataset_val = icdar2017patcher(
        os.path.join(args.data_path), # here we use the path of the train split of imagenet
        window_size=224,
        transform=transforms.ToTensor(),
        at_least_white=0,
        overlap=0,
    )
    print(f"There are {len(dataset_val)} Validation Images.")

    if (args.subset is not None) and (args.subset >= 1):
        dataset_train = utils.subset_of_Imagenet_train_split(dataset_train, args.subset)

    sampler_train = torch.utils.data.DistributedSampler(dataset_train, shuffle=True)
    sampler_val = torch.utils.data.DistributedSampler(dataset_val, shuffle=False)


    data_loader_train = torch.utils.data.DataLoader(
        dataset_train,
        sampler=sampler_train,
        batch_size=args.batch_size_per_gpu,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    data_loader_val = torch.utils.data.DataLoader(
        dataset_val,
        sampler=sampler_val,
        batch_size=args.batch_size_per_gpu,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False
    ) 

    # For Online k-NN evaluation
    transform_knn = transforms.Compose([
        transforms.Resize(256, interpolation=3),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    traindir = os.path.join(args.data_path)
    # valdir = os.path.join(args.data_path, "val")

    # dataset_train_knn = ImageFolderInstance(traindir, transform=transform_knn)
    # dataset_val_knn = ImageFolderInstance(valdir, transform=transform_knn)

    # if (args.subset is not None) and (args.subset >= 1):
    #     dataset_train_knn = utils.subset_of_Imagenet_train_split(dataset_train_knn, args.subset)

    # sampler_knn = torch.utils.data.DistributedSampler(dataset_train_knn, shuffle=False)
    
    # data_loader_train_knn = torch.utils.data.DataLoader(
    #     dataset_train_knn,
    #     sampler=sampler_knn,
    #     batch_size=args.batch_size_per_gpu,
    #     num_workers=args.num_workers,
    #     pin_memory=True,
    #     drop_last=False,
    # )

    # data_loader_val_knn = torch.utils.data.DataLoader(
    #     dataset_val_knn,
    #     batch_size=args.batch_size_per_gpu,
    #     num_workers=args.num_workers,
    #     pin_memory=True,
    #     drop_last=False,
    # )

    args.dataset_train_len = len(dataset_train)
    print(f"Data loaded for training: there are {args.dataset_train_len} images.")
    # print(f"Data loaded for K-NN training: there are {len(dataset_train_knn)} images.")
    # print(f"Data loaded for K-NN validation: there are {len(dataset_val_knn)} images.")

    # ============ building student and teacher networks ... ============
    # we changed the name DeiT-S for ViT-S to avoid confusions
    args.arch = args.arch.replace("deit", "vit")
    if args.arch in models.__dict__.keys():
        student = models.__dict__[args.arch](
            patch_size=args.patch_size,
            drop_path_rate=args.drop_path,
            return_all_tokens=True,
            masked_im_modeling=args.use_masked_im_modeling,
            num_class_tokens=args.num_class_tokens,
        )
        teacher = models.__dict__[args.arch](
            patch_size=args.patch_size,
            return_all_tokens=True,
            num_class_tokens=args.num_class_tokens,
        )
        embed_dim = student.embed_dim
    else:
        print(f"Unknow architecture: {args.arch}")

    # multi-crop wrapper handles forward with inputs of different resolutions
    student = utils.MultiCropWrapper(student, iBOTHead(
        embed_dim,
        args.out_dim,
        patch_out_dim=args.patch_out_dim,
        norm=args.norm_in_head,
        act=args.act_in_head,
        norm_last_layer=args.norm_last_layer,
        shared_head=args.shared_head,
        num_class_tokens=args.num_class_tokens,
    ))
    teacher = utils.MultiCropWrapper(
        teacher,
        iBOTHead(
            embed_dim, 
            args.out_dim,
            patch_out_dim=args.patch_out_dim,
            norm=args.norm_in_head,
            act=args.act_in_head,
            shared_head=args.shared_head_teacher,            
            num_class_tokens=args.num_class_tokens,
        ),
    )
    # move networks to gpu
    student, teacher = student.cuda(), teacher.cuda()
    # synchronize batch norms (if any)
    if utils.has_batchnorms(student):
        student = nn.SyncBatchNorm.convert_sync_batchnorm(student)
        teacher = nn.SyncBatchNorm.convert_sync_batchnorm(teacher)

        # we need DDP wrapper to have synchro batch norms working...
        teacher = nn.parallel.DistributedDataParallel(teacher, device_ids=[args.gpu])
        teacher_without_ddp = teacher.module
    else:
        # teacher_without_ddp and teacher are the same thing
        teacher_without_ddp = teacher
    student = nn.parallel.DistributedDataParallel(student, device_ids=[args.gpu])
    # teacher and student start with the same weights
    teacher_without_ddp.load_state_dict(student.module.state_dict(), strict=False)
    # there is no backpropagation through the teacher, so no need for gradients
    for p in teacher.parameters():
        p.requires_grad = False
    print(f"Student and Teacher are built: they are both {args.arch} network.")

    # ============ preparing loss ... ============
    same_dim = args.shared_head or args.shared_head_teacher
    ibot_loss = iBOTLoss(
        args.out_dim,
        args.out_dim if same_dim else args.patch_out_dim,
        args.global_crops_number,
        args.local_crops_number,
        args.warmup_teacher_temp,
        args.teacher_temp,
        args.warmup_teacher_patch_temp,
        args.teacher_patch_temp,
        args.warmup_teacher_temp_epochs,
        args.epochs,
        lambda1=args.lambda1,
        lambda2=args.lambda2,
        mim_start_epoch=args.pred_start_epoch,
    ).cuda()
    cluster_vicreg_loss = None
    if args.use_cluster_vicreg:
        cluster_vicreg_loss = ClusterWiseVICRegLoss(embed_dim, args).cuda()

    if utils.is_main_process(): # Tensorboard configuration
        local_runs = os.path.join(args.output_dir, 'tf_logs')
        writer = SummaryWriter(log_dir=local_runs)
        
    # ============ preparing optimizer ... ============
    params_groups = utils.get_params_groups(student)
    if cluster_vicreg_loss is not None and args.cluster_vicreg_learnable_weights:
        if args.cluster_vicreg_weight_lr_scale <= 0.0:
            raise ValueError('cluster_vicreg_weight_lr_scale must be positive')
        params_groups.append({
            'params': [cluster_vicreg_loss.cluster_weight_logits],
            'weight_decay': 0.0,
            'lr_scale': float(args.cluster_vicreg_weight_lr_scale),
        })
    if cluster_vicreg_loss is not None and args.cluster_vicreg_use_gate:
        if args.cluster_vicreg_gate_lr_scale <= 0.0:
            raise ValueError('cluster_vicreg_gate_lr_scale must be positive')
        params_groups.append({
            'params': list(cluster_vicreg_loss.gate.parameters()),
            'weight_decay': 0.0,
            'lr_scale': float(args.cluster_vicreg_gate_lr_scale),
        })
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(params_groups)  # to use with ViTs
    elif args.optimizer == "sgd":
        optimizer = torch.optim.SGD(params_groups, lr=0, momentum=0.9)  # lr is set by scheduler
    elif args.optimizer == "lars":
        optimizer = utils.LARS(params_groups)  # to use with convnet and large batches
    # for mixed precision training
    fp16_scaler = None
    if args.use_fp16:
        fp16_scaler = torch.cuda.amp.GradScaler()

    # ============ init schedulers ... ============
    lr_schedule = utils.cosine_scheduler(
        args.lr * (args.batch_size_per_gpu * utils.get_world_size()) / 256.,  # linear scaling rule
        args.min_lr,
        args.epochs, len(data_loader_train),
        warmup_epochs=args.warmup_epochs,
    )
    wd_schedule = utils.cosine_scheduler(
        args.weight_decay,
        args.weight_decay_end,
        args.epochs, len(data_loader_train),
    )
    # momentum parameter is increased to 1. during training with a cosine schedule
    momentum_schedule = utils.cosine_scheduler(args.momentum_teacher, 1,
                                            args.epochs, len(data_loader_train))
                  
    print("Loss, optimizer and schedulers ready.")

    # ============ optionally resume training ... ============
    to_restore = {"epoch": 0}
    if args.load_from:
        utils.restart_from_checkpoint(
            os.path.join(args.output_dir, args.load_from),
            run_variables=to_restore,
            student=student,
            teacher=teacher,
            optimizer=optimizer,
            fp16_scaler=fp16_scaler,
            ibot_loss=ibot_loss,
            cluster_vicreg_loss=cluster_vicreg_loss,
        )
    start_epoch = to_restore["epoch"]
 
    start_time = time.time()

    with (Path(args.output_dir) / "config.json").open("w") as f:
        f.write(json.dumps(vars(args) | {'command' : str(sys.argv), 'git': utils.get_sha(), 'start_time': start_time}, sort_keys=True, indent=2))

    print("Starting AttMask training!")
    if args.sanity_check:
            # ========= eval student ============
            retrieval_results_student = eval_writerretrieval(student.module.backbone, data_loader_val, log_as="student")
            print(retrieval_results_student)
            
            # # ========= eval teacher ============
            # retrieval_results_teacher = eval_writerretrieval(teacher_without_ddp.backbone, data_loader_val, log_as="teacher")
            # print(retrieval_results_teacher) 

    for epoch in range(start_epoch, args.epochs):
        data_loader_train.sampler.set_epoch(epoch)
        data_loader_train.dataset.set_epoch(epoch)



        # ============ training one epoch of iBOT ... ============
        train_stats = train_one_epoch(student, teacher, teacher_without_ddp, ibot_loss, cluster_vicreg_loss,
            data_loader_train, optimizer, lr_schedule, wd_schedule, momentum_schedule,
            epoch, fp16_scaler, args)

        # ============ writing logs ... ============
        save_dict = {
            'student': student.state_dict(),
            'teacher': teacher.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch + 1,
            'args': args,
            'ibot_loss': ibot_loss.state_dict(),
        }
        if fp16_scaler is not None:
            save_dict['fp16_scaler'] = fp16_scaler.state_dict()
        if cluster_vicreg_loss is not None:
            save_dict['cluster_vicreg_loss'] = cluster_vicreg_loss.state_dict()
        utils.save_on_master(save_dict, os.path.join(args.output_dir, 'checkpoint.pth'))
        if args.saveckp_freq and (epoch % args.saveckp_freq == 0) and epoch:
            utils.save_on_master(save_dict, os.path.join(args.output_dir, f'checkpoint{epoch:04}.pth'))
        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                     'epoch': epoch}
        
        # if epoch % args.eval_every == 0 or epoch == args.epochs - 1:

        #     knn_results = knn_evaluation_pipeline(
        #         teacher, data_loader_train_knn,
        #         data_loader_val_knn, args)
        #     log_stats.update(knn_results)
        
        if epoch % args.eval_every == 0 or epoch == args.epochs - 1:
            # ========= eval student ============
            retrieval_results_student = eval_writerretrieval(student.module.backbone, data_loader_val, log_as="student")
            log_stats.update(retrieval_results_student)
            
            # ========= eval teacher ============
            retrieval_results_teacher = eval_writerretrieval(teacher_without_ddp.backbone, data_loader_val, log_as="teacher")
            log_stats.update(retrieval_results_teacher)   
        
        

        if utils.is_main_process():
            with (Path(args.output_dir) / "log.txt").open("a") as f:
                f.write(json.dumps(log_stats) + "\n")
                for k, v in log_stats.items():
                    writer.add_scalar(k, v, epoch)
        
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))



def off_diagonal(x):
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def vicreg_pair_loss(z1, z2, inv_weight, var_weight, cov_weight, eps=1e-4):
    z1 = F.layer_norm(z1.float(), (z1.shape[-1],))
    z2 = F.layer_norm(z2.float(), (z2.shape[-1],))

    inv_loss = F.mse_loss(z1, z2)

    std_z1 = torch.sqrt(z1.var(dim=0, unbiased=False) + eps)
    std_z2 = torch.sqrt(z2.var(dim=0, unbiased=False) + eps)
    var_loss = 0.5 * (F.relu(1.0 - std_z1).mean() + F.relu(1.0 - std_z2).mean())

    if z1.shape[0] <= 1:
        cov_loss = z1.new_tensor(0.0)
    else:
        z1 = z1 - z1.mean(dim=0)
        z2 = z2 - z2.mean(dim=0)
        cov_z1 = (z1.T @ z1) / (z1.shape[0] - 1)
        cov_z2 = (z2.T @ z2) / (z2.shape[0] - 1)
        cov_loss = (off_diagonal(cov_z1).pow(2).sum() + off_diagonal(cov_z2).pow(2).sum()) / z1.shape[1]

    loss = inv_weight * inv_loss + var_weight * var_loss + cov_weight * cov_loss
    return loss, inv_loss.detach(), var_loss.detach(), cov_loss.detach()



def same_page_vicreg_loss(features, num_crops, args):
    if num_crops < 2:
        zero = features.new_tensor(0.0)
        return zero, zero, zero, zero

    crop_features = features.chunk(num_crops, dim=0)
    losses, invs, vars_, covs = [], [], [], []
    for i in range(num_crops):
        for j in range(i + 1, num_crops):
            pair_loss, inv_loss, var_loss, cov_loss = vicreg_pair_loss(
                crop_features[i],
                crop_features[j],
                args.crop_consistency_inv_weight,
                args.crop_consistency_var_weight,
                args.crop_consistency_cov_weight,
            )
            losses.append(pair_loss)
            invs.append(inv_loss)
            vars_.append(var_loss)
            covs.append(cov_loss)

    return (
        torch.stack(losses).mean(),
        torch.stack(invs).mean(),
        torch.stack(vars_).mean(),
        torch.stack(covs).mean(),
    )


def foreground_patch_summaries(backbone_tokens, images, args):
    patch_tokens = backbone_tokens[:, args.num_class_tokens:]
    fg_threshold = args.crop_consistency_fg_pixels / float(args.patch_size * args.patch_size)
    foreground_masks = []
    for im in images[:args.global_crops_number]:
        fg_mask = F.avg_pool2d(
            im,
            kernel_size=args.patch_size,
            stride=args.patch_size,
        ).mean(dim=1).flatten(1) >= fg_threshold
        empty = fg_mask.sum(dim=1) == 0
        if empty.any():
            fg_mask[empty] = True
        foreground_masks.append(fg_mask)
    foreground_mask = torch.cat(foreground_masks, dim=0)

    if (
        foreground_mask.ndim != 2
        or foreground_mask.shape[0] != patch_tokens.shape[0]
        or foreground_mask.shape[1] != patch_tokens.shape[1]
    ):
        return patch_tokens.mean(dim=1)

    weights = foreground_mask.float()
    denom = weights.sum(dim=1).clamp(min=1.0).unsqueeze(1)
    return (patch_tokens * weights.unsqueeze(-1)).sum(dim=1) / denom


def local_foreground_vicreg_loss(backbone_tokens, images, args):
    zero = backbone_tokens.sum() * 0.0
    num_crops = args.global_crops_number
    if num_crops < 2 or backbone_tokens.shape[0] % num_crops != 0:
        return zero, zero.detach(), zero.detach(), zero.detach(), zero.detach(), zero.detach()

    patch_tokens = backbone_tokens[:, args.num_class_tokens:]
    fg_threshold = args.local_vicreg_fg_pixels / float(args.patch_size * args.patch_size)
    foreground_masks = [
        F.avg_pool2d(im, kernel_size=args.patch_size, stride=args.patch_size)
        .mean(dim=1)
        .flatten(1) >= fg_threshold
        for im in images[:num_crops]
    ]
    foreground_mask = torch.cat(foreground_masks, dim=0)
    if foreground_mask.shape[:2] != patch_tokens.shape[:2]:
        return zero, zero.detach(), zero.detach(), zero.detach(), zero.detach(), zero.detach()

    crop_tokens = patch_tokens.chunk(num_crops, dim=0)
    crop_masks = foreground_mask.chunk(num_crops, dim=0)
    matched_1, matched_2, match_scores = [], [], []

    for crop_i in range(num_crops):
        for crop_j in range(crop_i + 1, num_crops):
            tokens_1, tokens_2 = crop_tokens[crop_i], crop_tokens[crop_j]
            mask_1, mask_2 = crop_masks[crop_i], crop_masks[crop_j]

            with torch.no_grad():
                normalized_1 = F.normalize(tokens_1.detach().float(), dim=-1)
                normalized_2 = F.normalize(tokens_2.detach().float(), dim=-1)
                similarities = torch.bmm(normalized_1, normalized_2.transpose(1, 2))
                valid_pairs = mask_1.unsqueeze(2) & mask_2.unsqueeze(1)
                similarities.masked_fill_(~valid_pairs, -torch.inf)

                nearest_12 = similarities.argmax(dim=2)
                nearest_21 = similarities.argmax(dim=1)
                row_ids = torch.arange(tokens_1.shape[1], device=tokens_1.device)
                row_ids = row_ids.unsqueeze(0).expand(tokens_1.shape[0], -1)
                reverse_rows = nearest_21.gather(1, nearest_12)
                scores = similarities.gather(2, nearest_12.unsqueeze(2)).squeeze(2)
                valid = (
                    mask_1
                    & mask_2.gather(1, nearest_12)
                    & (reverse_rows == row_ids)
                    & torch.isfinite(scores)
                    & (scores >= args.local_vicreg_min_similarity)
                )

                if args.local_vicreg_max_matches > 0:
                    max_matches = min(args.local_vicreg_max_matches, tokens_1.shape[1])
                    ranked_scores = scores.masked_fill(~valid, -torch.inf)
                    selected_scores, selected_rows = torch.topk(ranked_scores, max_matches, dim=1)
                    selected_valid = torch.isfinite(selected_scores)
                else:
                    selected_rows = row_ids
                    selected_scores = scores
                    selected_valid = valid
                selected_cols = nearest_12.gather(1, selected_rows)

            feature_dim = tokens_1.shape[-1]
            selected_1 = tokens_1.gather(
                1, selected_rows.unsqueeze(2).expand(-1, -1, feature_dim)
            )
            selected_2 = tokens_2.gather(
                1, selected_cols.unsqueeze(2).expand(-1, -1, feature_dim)
            )
            if selected_valid.any():
                matched_1.append(selected_1[selected_valid])
                matched_2.append(selected_2[selected_valid])
                match_scores.append(selected_scores[selected_valid])

    if not matched_1:
        return zero, zero.detach(), zero.detach(), zero.detach(), zero.detach(), zero.detach()

    matched_1 = torch.cat(matched_1, dim=0)
    matched_2 = torch.cat(matched_2, dim=0)
    match_scores = torch.cat(match_scores, dim=0)
    loss, inv_loss, var_loss, cov_loss = vicreg_pair_loss(
        matched_1,
        matched_2,
        args.local_vicreg_inv_weight,
        args.local_vicreg_var_weight,
        args.local_vicreg_cov_weight,
    )
    match_count = loss.new_tensor(float(matched_1.shape[0])).detach()
    return loss, inv_loss, var_loss, cov_loss, match_count, match_scores.mean().detach()


def unmasked_student_backbone_tokens(student, images, args):
    old_masked_im_modeling = student.module.backbone.masked_im_modeling
    student.module.backbone.masked_im_modeling = False
    try:
        backbone_tokens, _ = student(
            images[:args.global_crops_number],
            return_backbone_feat=True,
        )
    finally:
        student.module.backbone.masked_im_modeling = old_masked_im_modeling
    return backbone_tokens




class ClusterWiseVICRegLoss(nn.Module):
    """Online VLAD-aligned VICReg over per-cluster patch residuals."""

    def __init__(self, embed_dim, args):
        super().__init__()
        self.n_clusters = int(args.cluster_vicreg_clusters)
        self.topk = int(args.cluster_vicreg_topk)
        self.alpha = float(args.cluster_vicreg_alpha)
        self.momentum = float(args.cluster_vicreg_momentum)
        self.min_mass = float(args.cluster_vicreg_min_mass)
        self.weight_power = float(args.cluster_vicreg_weight_power)
        if self.weight_power < 0.0:
            raise ValueError('cluster_vicreg_weight_power must be non-negative')
        self.learnable_weights = bool(args.cluster_vicreg_learnable_weights)
        self.learnable_ratio = float(args.cluster_vicreg_learnable_ratio)
        self.weight_temperature = float(args.cluster_vicreg_weight_temperature)
        self.weight_reg = float(args.cluster_vicreg_weight_reg)
        if not 0.0 <= self.learnable_ratio <= 1.0:
            raise ValueError('cluster_vicreg_learnable_ratio must be in [0, 1]')
        if self.weight_temperature <= 0.0:
            raise ValueError('cluster_vicreg_weight_temperature must be positive')
        if self.weight_reg < 0.0:
            raise ValueError('cluster_vicreg_weight_reg must be non-negative')
        self.cluster_weight_logits = nn.Parameter(
            torch.zeros(self.n_clusters), requires_grad=self.learnable_weights)
        self.register_buffer('centroids', torch.zeros(self.n_clusters, embed_dim))
        self.register_buffer('initialized', torch.tensor(0, dtype=torch.uint8))

        self.use_gate = bool(args.cluster_vicreg_use_gate)
        self.gate_discard_modes = int(args.cluster_vicreg_gate_discard_modes)
        if self.gate_discard_modes < 0:
            raise ValueError('cluster_vicreg_gate_discard_modes must be non-negative')
        self.gate_init_bias = float(args.cluster_vicreg_gate_init_bias)
        gate_modes = 1 + self.gate_discard_modes
        self.gate = nn.Linear(embed_dim, gate_modes)
        with torch.no_grad():
            self.gate.bias.zero_()
            self.gate.bias[0] = self.gate_init_bias
        for p in self.gate.parameters():
            p.requires_grad = self.use_gate

    def _sync_initialized_centroids(self):
        if dist.is_available() and dist.is_initialized():
            dist.broadcast(self.centroids, src=0)
            dist.broadcast(self.initialized, src=0)

    @torch.no_grad()
    def _initialize(self, tokens):
        if tokens.numel() == 0:
            return False
        tokens = tokens.detach().float()
        if tokens.shape[0] >= self.n_clusters:
            idx = torch.randperm(tokens.shape[0], device=tokens.device)[:self.n_clusters]
        else:
            idx = torch.arange(self.n_clusters, device=tokens.device) % tokens.shape[0]
        self.centroids.copy_(tokens[idx])
        self.initialized.fill_(1)
        self._sync_initialized_centroids()
        return bool(self.initialized.item())

    @torch.no_grad()
    def _update_centroids(self, tokens):
        if tokens.numel() == 0 or not bool(self.initialized.item()):
            return tokens.new_tensor(0.0)
        tokens = tokens.detach().float()
        dist2 = self._squared_distances(tokens.unsqueeze(0), self.centroids).squeeze(0)
        nearest = dist2.argmin(dim=1)
        sums = torch.zeros_like(self.centroids)
        counts = torch.zeros(self.n_clusters, device=tokens.device, dtype=tokens.dtype)
        sums.index_add_(0, nearest, tokens)
        counts.index_add_(0, nearest, torch.ones_like(nearest, dtype=tokens.dtype))
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(sums)
            dist.all_reduce(counts)
        active = counts > 0
        if not active.any():
            return tokens.new_tensor(0.0)
        new_centroids = sums[active] / counts[active].unsqueeze(1).clamp(min=1.0)
        old_centroids = self.centroids[active].clone()
        self.centroids[active] = self.momentum * self.centroids[active] + (1.0 - self.momentum) * new_centroids
        return (self.centroids[active] - old_centroids).norm(dim=1).mean()

    @staticmethod
    def _squared_distances(tokens, centroids):
        token_norm = tokens.pow(2).sum(dim=-1, keepdim=True)
        centroid_norm = centroids.pow(2).sum(dim=-1).view(1, 1, -1)
        dist2 = token_norm + centroid_norm - 2.0 * torch.matmul(tokens, centroids.t())
        return dist2.clamp_min_(0.0)

    def _foreground_masks(self, images, patch_tokens, args):
        num_crops = args.global_crops_number
        fg_threshold = args.cluster_vicreg_fg_pixels / float(args.patch_size * args.patch_size)
        masks = [
            F.avg_pool2d(im, kernel_size=args.patch_size, stride=args.patch_size)
            .mean(dim=1)
            .flatten(1) >= fg_threshold
            for im in images[:num_crops]
        ]
        foreground_mask = torch.cat(masks, dim=0)
        if foreground_mask.shape[:2] != patch_tokens.shape[:2]:
            foreground_mask = torch.ones(patch_tokens.shape[:2], dtype=torch.bool, device=patch_tokens.device)
        empty = foreground_mask.sum(dim=1) == 0
        if empty.any():
            foreground_mask[empty] = True
        return foreground_mask

    @staticmethod
    def _overlap_masks(crop_boxes, n_tokens, num_crops, device):
        """Which patch tokens of each global crop fall inside the region both crops share.

        crop_boxes is [B, num_crops, 4] holding each crop's (i, j, h, w) on the source
        window. A crop is resized to a square and split into a g x g patch grid, so patch
        (r, c) of crop k has its centre at i_k + (r + 0.5) / g * h_k on the source window,
        and likewise in x. A token counts as shared when that centre lies in the
        intersection of the two crop rectangles. Returns one boolean mask per crop, or
        None if the grid is not square (nothing to map).
        """
        if crop_boxes is None or crop_boxes.dim() != 3 or crop_boxes.shape[1] < 2:
            return None
        g = int(round(math.sqrt(n_tokens)))
        if g * g != n_tokens:
            return None

        boxes = crop_boxes[:, :num_crops].float().to(device)        # [B, C, 4]
        i, j, h, w = boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]

        # intersection of all the crop rectangles, per sample
        top = i.max(dim=1).values
        left = j.max(dim=1).values
        bottom = (i + h).min(dim=1).values
        right = (j + w).min(dim=1).values

        steps = (torch.arange(g, device=device, dtype=torch.float32) + 0.5) / g
        rows = steps.view(g, 1).expand(g, g).reshape(-1)          # [n_tokens]
        cols = steps.view(1, g).expand(g, g).reshape(-1)

        masks = []
        for c in range(num_crops):
            y = i[:, c].unsqueeze(1) + rows.unsqueeze(0) * h[:, c].unsqueeze(1)
            x = j[:, c].unsqueeze(1) + cols.unsqueeze(0) * w[:, c].unsqueeze(1)
            inside = ((y >= top.unsqueeze(1)) & (y < bottom.unsqueeze(1)) &
                      (x >= left.unsqueeze(1)) & (x < right.unsqueeze(1)))
            # a sample whose crops barely intersect would contribute no tokens at all;
            # fall back to the unrestricted mask for those rather than dropping them
            empty = inside.sum(dim=1) == 0
            if empty.any():
                inside[empty] = True
            masks.append(inside)
        return masks

    def _cluster_residuals(self, tokens, mask):
        bsz, n_tokens, dim = tokens.shape
        topk = min(max(1, self.topk), self.n_clusters)
        dist2 = self._squared_distances(tokens, self.centroids.float())
        dist2 = dist2.masked_fill(~mask.unsqueeze(-1), torch.inf)
        selected_dist2, selected_idx = torch.topk(dist2, k=topk, dim=-1, largest=False)
        logits = -self.alpha * selected_dist2
        logits = logits.masked_fill(~torch.isfinite(logits), -1e4)
        logits = logits - logits.max(dim=-1, keepdim=True).values
        weights = torch.softmax(logits, dim=-1) * mask.unsqueeze(-1).float()

        if self.use_gate:
            gate_logits = self.gate(tokens)                        # [B, N, 1+g]
            keep_prob = torch.softmax(gate_logits, dim=-1)[..., 0]  # [B, N]
            weights = weights * keep_prob.unsqueeze(-1)
        else:
            keep_prob = torch.ones(bsz, n_tokens, device=tokens.device, dtype=tokens.dtype)

        residuals = torch.zeros(bsz, self.n_clusters, dim, device=tokens.device, dtype=tokens.dtype)
        mass = torch.zeros(bsz, self.n_clusters, device=tokens.device, dtype=tokens.dtype)
        for j in range(topk):
            idx = selected_idx[:, :, j]
            weight = weights[:, :, j]
            centroids = self.centroids.float()[idx].to(tokens.dtype)
            res = (tokens - centroids) * weight.unsqueeze(-1)
            residuals.scatter_add_(1, idx.unsqueeze(-1).expand(-1, -1, dim), res)
            mass.scatter_add_(1, idx, weight)

        residuals = F.normalize(residuals, p=2, dim=-1)
        active = mass >= self.min_mass
        return residuals, active, keep_prob

    def forward(self, backbone_tokens, images, args, crop_boxes=None):
        zero = backbone_tokens.sum() * 0.0
        num_crops = args.global_crops_number
        if num_crops < 2 or backbone_tokens.shape[0] % num_crops != 0:
            return (zero,) + (zero.detach(),) * 8

        patch_tokens = backbone_tokens[:, args.num_class_tokens:].float()
        patch_tokens = F.layer_norm(patch_tokens, (patch_tokens.shape[-1],))
        foreground_mask = self._foreground_masks(images, patch_tokens, args)
        foreground_tokens = patch_tokens[foreground_mask]
        if not bool(self.initialized.item()) and not self._initialize(foreground_tokens):
            return (zero,) + (zero.detach(),) * 8

        crop_tokens = patch_tokens.chunk(num_crops, dim=0)
        crop_masks = foreground_mask.chunk(num_crops, dim=0)
        if getattr(args, 'cluster_vicreg_overlap_only', False) and crop_boxes is not None:
            overlap = self._overlap_masks(crop_boxes, patch_tokens.shape[1], num_crops,
                                          patch_tokens.device)
            if overlap is not None:
                crop_masks = tuple(m & o for m, o in zip(crop_masks, overlap))
        cluster_repr, cluster_active = [], []
        gate_keep_sum = zero.new_tensor(0.0)
        gate_keep_count = zero.new_tensor(0.0)
        for tokens, mask in zip(crop_tokens, crop_masks):
            reps, active, keep_prob = self._cluster_residuals(tokens, mask)
            cluster_repr.append(reps)
            cluster_active.append(active)
            if self.use_gate:
                mask_f = mask.float()
                gate_keep_sum = gate_keep_sum + (keep_prob.detach() * mask_f).sum()
                gate_keep_count = gate_keep_count + mask_f.sum()
        gate_keep_mean = (gate_keep_sum / gate_keep_count.clamp_min(1.0)).detach()

        losses, invs, vars_, covs, active_counts = [], [], [], [], []
        weight_maxes, weight_entropies = [], []
        for i in range(num_crops):
            for j in range(i + 1, num_crops):
                valid = cluster_active[i] & cluster_active[j]
                valid_clusters = torch.nonzero(valid.sum(dim=0) > 1, as_tuple=False).flatten()
                if valid_clusters.numel() == 0:
                    continue

                cluster_invs = []
                cluster_sample_counts = []
                for cluster_idx in valid_clusters:
                    sample_mask = valid[:, cluster_idx]
                    z1 = cluster_repr[i][sample_mask, cluster_idx]
                    z2 = cluster_repr[j][sample_mask, cluster_idx]
                    z1 = F.layer_norm(z1.float(), (z1.shape[-1],))
                    z2 = F.layer_norm(z2.float(), (z2.shape[-1],))
                    cluster_invs.append(F.mse_loss(z1, z2))
                    cluster_sample_counts.append(z1.new_tensor(float(sample_mask.sum())))

                # Invariance remains cluster-independent. Variance and covariance
                # need substantially more samples than a single cluster provides,
                # so estimate them globally over the contributing clusters.
                cluster_sample_counts = torch.stack(cluster_sample_counts)
                if self.learnable_weights:
                    learned_weights = torch.softmax(
                        self.cluster_weight_logits[valid_clusters] / self.weight_temperature, dim=0)
                    uniform_weights = torch.full_like(
                        learned_weights, 1.0 / learned_weights.numel())
                    cluster_weights = (
                        (1.0 - self.learnable_ratio) * uniform_weights
                        + self.learnable_ratio * learned_weights)
                    weight_kl = (
                        cluster_weights * (cluster_weights.clamp_min(1e-12).log()
                                           - uniform_weights.log())).sum()
                else:
                    cluster_weights = cluster_sample_counts.pow(self.weight_power)
                    cluster_weights = cluster_weights / cluster_weights.sum().clamp_min(1e-12)
                    weight_kl = cluster_weights.new_tensor(0.0)
                cluster_inv = (torch.stack(cluster_invs) * cluster_weights).sum()
                contributing = valid.clone()
                contributing[:, valid.sum(dim=0) <= 1] = False
                global_loss, _, global_var, global_cov = vicreg_pair_loss(
                    cluster_repr[i][contributing],
                    cluster_repr[j][contributing],
                    0.0,
                    args.cluster_vicreg_var_weight,
                    args.cluster_vicreg_cov_weight,
                )
                pair_loss = (
                    args.cluster_vicreg_inv_weight * cluster_inv
                    + global_loss
                    + self.weight_reg * weight_kl)
                losses.append(pair_loss)
                weight_maxes.append(cluster_weights.max().detach())
                if cluster_weights.numel() > 1:
                    entropy = -(cluster_weights * cluster_weights.clamp_min(1e-12).log()).sum()
                    entropy = entropy / math.log(cluster_weights.numel())
                else:
                    entropy = cluster_weights.new_tensor(1.0)
                weight_entropies.append(entropy.detach())
                invs.append(cluster_inv.detach())
                vars_.append(global_var)
                covs.append(global_cov)
                active_counts.append(cluster_sample_counts.mean())

        center_shift = self._update_centroids(foreground_tokens)
        if not losses:
            return (zero,) + (zero.detach(),) * 6 + (center_shift.detach(), gate_keep_mean)

        return (
            torch.stack(losses).mean(),
            torch.stack(invs).mean(),
            torch.stack(vars_).mean(),
            torch.stack(covs).mean(),
            torch.stack(active_counts).mean().detach(),
            torch.stack(weight_maxes).mean(),
            torch.stack(weight_entropies).mean(),
            center_shift.detach(),
            gate_keep_mean,
        )

def train_one_epoch(student, teacher, teacher_without_ddp, ibot_loss, cluster_vicreg_loss, data_loader,
                    optimizer, lr_schedule, wd_schedule, momentum_schedule,epoch,
                    fp16_scaler, args):
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Epoch: [{}/{}]'.format(epoch, args.epochs)
    real_labels, pred_labels = [], []
    
    
    
    # ps = student.module.backbone.patch_embed.patch_size
    # avg2d = torch.nn.AvgPool2d(ps, ps)
    # n_fg = 1
    # n_fg /= ps**2
    # drop_rate=0.5
        
        
         
    
    for it, batch in enumerate(metric_logger.log_every(data_loader, 10, header)):
        images, crop_boxes, labels = (batch if len(batch) == 3 else (batch[0], None, batch[1]))
        # update weight decay and learning rate according to their schedule
        it = len(data_loader) * epoch + it  # global training iteration
        for i, param_group in enumerate(optimizer.param_groups):
            param_group["lr"] = lr_schedule[it] * param_group.get("lr_scale", 1.0)
            if i == 0:  # only the first group is regularized
                param_group["weight_decay"] = wd_schedule[it]


        # move images to gpu
        images = [im.cuda(non_blocking=True) for im in images]
        if crop_boxes is not None:
            crop_boxes = crop_boxes.cuda(non_blocking=True)
        # masks = [msk.cuda(non_blocking=True) for msk in masks]   
        
         

        with torch.cuda.amp.autocast(fp16_scaler is not None):
            # get global views
            if args.pred_shape == 'rand' or args.pred_shape == 'block':
                teacher_output = teacher(images[:args.global_crops_number])
                masks = masks[:args.global_crops_number]
            elif args.pred_shape in ['attmask_high', 'attmask_hint', 'attmask_low']:
                
                
                #teacher_output, teacher_attention = teacher(images[:args.global_crops_number], return_attention = True)

                teacher_output, teacher_attention = teacher(images[:args.global_crops_number], return_attention = True)#, keep_ids=ids[:args.global_crops_number])


                # Get mean [CLS] token attention
                cls_attention = teacher_attention[:, :, :args.num_class_tokens, args.num_class_tokens:].mean((1,2)).detach().clone()

                # Get AttMask. cls_attention should be in shape (batch_size, number_of_tokens)
                masks = AttMask(cls_attention,
                                args.masking_prob,
                                args.pred_shape,
                                data_loader.dataset.get_pred_ratio(), # For each sample in the batch we perform the same masking ratio
                                args.show_max*data_loader.dataset.get_pred_ratio(),
                                args.show_max
                                )
                
                masks = [mask for mask in masks.chunk(args.global_crops_number, 0)]

            else:
                # no implementation
                assert False

            student_output = student(images[:args.global_crops_number], mask=masks)#, keep_ids=ids)
            
            
            # get local views
            student.module.backbone.masked_im_modeling = False
            student_local_cls = student(images[args.global_crops_number:])[0] if len(images) > args.global_crops_number else None #keep_ids=ids[args.global_crops_number]: <- inside the forward
            student.module.backbone.masked_im_modeling = args.use_masked_im_modeling

            all_loss = ibot_loss(student_output, teacher_output, student_local_cls, masks, epoch)
            loss = all_loss.pop('loss')

            crop_backbone_tokens = None
            if args.use_crop_consistency or args.use_local_vicreg or args.use_cluster_vicreg:
                crop_backbone_tokens = unmasked_student_backbone_tokens(student, images, args)

            if args.use_crop_consistency:
                crop_terms, crop_invs, crop_vars, crop_covs = [], [], [], []

                if args.crop_consistency_target in ['cls', 'both']:
                    z_cls = crop_backbone_tokens[:, :args.num_class_tokens].mean(dim=1)
                    loss_cls, inv_cls, var_cls, cov_cls = same_page_vicreg_loss(
                        z_cls,
                        args.global_crops_number,
                        args,
                    )
                    crop_terms.append(loss_cls)
                    crop_invs.append(inv_cls)
                    crop_vars.append(var_cls)
                    crop_covs.append(cov_cls)
                    all_loss['crop_consistency_cls'] = loss_cls.detach()

                if args.crop_consistency_target in ['patch', 'both']:
                    z_patch = foreground_patch_summaries(crop_backbone_tokens, images, args)
                    loss_patch, inv_patch, var_patch, cov_patch = same_page_vicreg_loss(
                        z_patch,
                        args.global_crops_number,
                        args,
                    )
                    crop_terms.append(loss_patch)
                    crop_invs.append(inv_patch)
                    crop_vars.append(var_patch)
                    crop_covs.append(cov_patch)
                    all_loss['crop_consistency_patch'] = loss_patch.detach()

                if crop_terms:
                    loss_crop_consistency = torch.stack(crop_terms).mean()
                    loss = loss + args.crop_consistency_lambda * loss_crop_consistency
                    all_loss['crop_consistency'] = loss_crop_consistency.detach()
                    all_loss['crop_consistency_inv'] = torch.stack(crop_invs).mean().detach()
                    all_loss['crop_consistency_var'] = torch.stack(crop_vars).mean().detach()
                    all_loss['crop_consistency_cov'] = torch.stack(crop_covs).mean().detach()

            if args.use_local_vicreg:
                (
                    loss_local_vicreg,
                    local_inv,
                    local_var,
                    local_cov,
                    local_matches,
                    local_similarity,
                ) = local_foreground_vicreg_loss(crop_backbone_tokens, images, args)
                loss = loss + args.local_vicreg_lambda * loss_local_vicreg
                all_loss['local_vicreg'] = loss_local_vicreg.detach()
                all_loss['local_vicreg_inv'] = local_inv
                all_loss['local_vicreg_var'] = local_var
                all_loss['local_vicreg_cov'] = local_cov
                all_loss['local_vicreg_matches'] = local_matches
                all_loss['local_vicreg_similarity'] = local_similarity

            if args.use_cluster_vicreg:
                if cluster_vicreg_loss is None:
                    raise RuntimeError('cluster_vicreg_loss is required when --use_cluster_vicreg true')
                (
                    loss_cluster_vicreg,
                    cluster_inv,
                    cluster_var,
                    cluster_cov,
                    cluster_active,
                    cluster_weight_max,
                    cluster_weight_entropy,
                    cluster_center_shift,
                    cluster_gate_keep_mean,
                ) = cluster_vicreg_loss(crop_backbone_tokens, images, args, crop_boxes)
                loss = loss + args.cluster_vicreg_lambda * loss_cluster_vicreg
                all_loss['cluster_vicreg'] = loss_cluster_vicreg.detach()
                all_loss['cluster_vicreg_inv'] = cluster_inv
                all_loss['cluster_vicreg_var'] = cluster_var
                all_loss['cluster_vicreg_cov'] = cluster_cov
                all_loss['cluster_vicreg_active'] = cluster_active
                all_loss['cluster_vicreg_weight_max'] = cluster_weight_max
                all_loss['cluster_vicreg_weight_entropy'] = cluster_weight_entropy
                all_loss['cluster_vicreg_center_shift'] = cluster_center_shift
                if args.cluster_vicreg_use_gate:
                    all_loss['cluster_vicreg_gate_keep_mean'] = cluster_gate_keep_mean

        if not math.isfinite(loss.item()):
            print("Loss is {}, stopping training".format(loss.item()), force=True)
            sys.exit(1)

        # log statistics
        probs1 = teacher_output[0].chunk(args.global_crops_number)
        probs2 = student_output[0].chunk(args.global_crops_number)
        pred1 = utils.concat_all_gather(probs1[0].max(dim=1)[1]) 
        pred2 = utils.concat_all_gather(probs2[1].max(dim=1)[1])
        acc = (pred1 == pred2).sum() / pred1.size(0)
        pred_labels.append(pred1)
        real_labels.append(utils.concat_all_gather(labels.to(pred1.device)))

        # student update
        optimizer.zero_grad()
        param_norms = None
        if fp16_scaler is None:
            loss.backward()
            if args.clip_grad:
                param_norms = utils.clip_gradients(student, args.clip_grad)
            utils.cancel_gradients_last_layer(epoch, student,
                                              args.freeze_last_layer)
            optimizer.step()
        else:
            fp16_scaler.scale(loss).backward()
            if args.clip_grad:
                fp16_scaler.unscale_(optimizer)  # unscale the gradients of optimizer's assigned params in-place
                param_norms = utils.clip_gradients(student, args.clip_grad)
            utils.cancel_gradients_last_layer(epoch, student,
                                              args.freeze_last_layer)
            fp16_scaler.step(optimizer)
            fp16_scaler.update()

        # EMA update for the teacher
        with torch.no_grad():
            m = momentum_schedule[it]  # momentum parameter
            names_q, params_q, names_k, params_k = [], [], [], []
            for name_q, param_q in student.module.named_parameters():
                names_q.append(name_q)
                params_q.append(param_q)
            for name_k, param_k in teacher_without_ddp.named_parameters():
                names_k.append(name_k)
                params_k.append(param_k)
            names_common = list(set(names_q) & set(names_k))
            params_q = [param_q for name_q, param_q in zip(names_q, params_q) if name_q in names_common]
            params_k = [param_k for name_k, param_k in zip(names_k, params_k) if name_k in names_common]
            for param_q, param_k in zip(params_q, params_k):
                param_k.data.mul_(m).add_((1 - m) * param_q.detach().data)

        # logging
        torch.cuda.synchronize()
        metric_logger.update(loss=loss.item())
        for key, value in all_loss.items():
            metric_logger.update(**{key: value.item()})
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
        metric_logger.update(wd=optimizer.param_groups[0]["weight_decay"])
        metric_logger.update(acc=acc)

    # pred_labels = torch.cat(pred_labels).cpu().detach().numpy()
    # real_labels = torch.cat(real_labels).cpu().detach().numpy()
    # nmi, ari, fscore, adjacc = eval_pred(real_labels, pred_labels, calc_acc=False)
    # # gather the stats from all processes
    # metric_logger.synchronize_between_processes()
    # print("NMI: {}, ARI: {}, F: {}, ACC: {}".format(nmi, ari, fscore, adjacc))
    print("Averaged stats:", metric_logger)
    return_dict = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    #return_dict.update({"nmi": nmi, "ari": ari, "fscore": fscore, "adjacc": adjacc})
    return return_dict


def knn_evaluation_pipeline(teacher, data_loader_train_knn, data_loader_val_knn, args):
    teacher.eval()
    # ============ extract features... ============
    print("Extracting features for train set...")
    train_features, train_labels = extract_features(teacher.backbone, data_loader_train_knn, args.n_last_blocks, args.avgpool_patchtokens, args.use_cuda)
    print("Extracting features for val set...")
    test_features, test_labels = extract_features(teacher.backbone, data_loader_val_knn, args.n_last_blocks, args.avgpool_patchtokens, args.use_cuda)

    if utils.get_rank() == 0:
        train_features = nn.functional.normalize(train_features, dim=1, p=2)
        test_features = nn.functional.normalize(test_features, dim=1, p=2)

    print("Features are ready!\nStart the k-NN classification.")
    knn_results = {'k-NN':{}}
    if utils.get_rank() == 0:
        train_features = train_features.cuda()
        test_features = test_features.cuda()
        train_labels = train_labels.cuda()
        test_labels = test_labels.cuda()

        for k in args.nb_knn:
            top1, top5 = knn_classifier(train_features, train_labels,
                test_features, test_labels, k, args.teacher_temp, args.use_cuda)
            print(f"{k}-NN classifier result: Top1: {top1}, Top5: {top5}")
            knn_results['k-NN'].update({k:{'top1':top1, 'top5':top5}})
    dist.barrier()
    return knn_results

class iBOTLoss(nn.Module):
    def __init__(self, out_dim, patch_out_dim, ngcrops, nlcrops, warmup_teacher_temp, 
                 teacher_temp, warmup_teacher_temp2, teacher_temp2, 
                 warmup_teacher_temp_epochs, nepochs, student_temp=0.1, 
                 center_momentum=0.9, center_momentum2=0.9,
                 lambda1=1.0, lambda2=1.0, mim_start_epoch=0):
        super().__init__()
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.center_momentum2 = center_momentum2
        self.ngcrops = ngcrops
        self.nlcrops = nlcrops
        self.ncrops = ngcrops + nlcrops
        # Registered 3-D to match what update_center actually produces and what every
        # saved checkpoint already contains. teacher_cls is [B, n_cls_tokens, out_dim],
        # so cls_center = sum(teacher_cls, dim=0, keepdim=True) is [1, 1, out_dim], and
        # update_center REASSIGNS self.center rather than writing into it -- so after the
        # very first step the buffer silently became [1, 1, out_dim] while __init__ still
        # declared [1, out_dim]. Nothing noticed until a resume: load_state_dict raises on
        # a size mismatch even with strict=False, so every --load_from in this repo failed
        # at the first attempt (jobs 4432343, 4432344). Broadcasting makes the two shapes
        # numerically identical in the forward pass, so this only fixes the bookkeeping.
        self.register_buffer("center", torch.zeros(1, 1, out_dim))
        self.register_buffer("center2", torch.zeros(1, 1, patch_out_dim))
        self.lambda1 = lambda1
        self.lambda2 = lambda2

        # we apply a warm up for the teacher temperature because
        # a too high temperature makes the training instable at the beginning
        self.teacher_temp_schedule = np.concatenate((
            np.linspace(warmup_teacher_temp,
                        teacher_temp, warmup_teacher_temp_epochs),
            np.ones(nepochs - warmup_teacher_temp_epochs) * teacher_temp
        ))
        self.teacher_temp2_schedule = np.concatenate((
            np.linspace(warmup_teacher_temp2,
                        teacher_temp2, warmup_teacher_temp_epochs),
            np.ones(nepochs - warmup_teacher_temp_epochs) * teacher_temp2
        )) if mim_start_epoch == 0 else np.concatenate((
            np.ones(mim_start_epoch) * warmup_teacher_temp2,
            np.linspace(warmup_teacher_temp2,
                        teacher_temp2, warmup_teacher_temp_epochs),
            np.ones(nepochs - warmup_teacher_temp_epochs - mim_start_epoch) * teacher_temp2
        ))

    def forward(self, student_output, teacher_output, student_local_cls, student_mask, epoch):
        """
        Cross-entropy between softmax outputs of the teacher and student networks.
        """
        student_cls, student_patch = student_output
        teacher_cls, teacher_patch = teacher_output
        
        if student_local_cls is not None:
            student_cls = torch.cat([student_cls, student_local_cls])

        # [CLS] and patch for global patches
        student_cls = student_cls / self.student_temp
        student_cls_c = student_cls.chunk(self.ncrops)
        student_patch = student_patch / self.student_temp
        student_patch_c = student_patch.chunk(self.ngcrops)
        
        # teacher centering and sharpening
        temp = self.teacher_temp_schedule[epoch]
        temp2 = self.teacher_temp2_schedule[epoch]
        teacher_cls_c = F.softmax((teacher_cls - self.center) / temp, dim=-1)
        teacher_cls_c = teacher_cls_c.detach().chunk(self.ngcrops)
        teacher_patch_c = F.softmax((teacher_patch - self.center2) / temp2, dim=-1)
        teacher_patch_c = teacher_patch_c.detach().chunk(self.ngcrops)

        total_loss1, n_loss_terms1 = 0, 0
        total_loss2, n_loss_terms2 = 0, 0
        for q in range(len(teacher_cls_c)):
            for v in range(len(student_cls_c)):
                if v == q:
                    loss2 = torch.sum(-teacher_patch_c[q] * F.log_softmax(student_patch_c[v], dim=-1), dim=-1)
                    #mask = student_mask[v].flatten(-2, -1)
                    mask = student_mask[v]
                    loss2 = torch.sum(loss2 * mask.float(), dim=-1) / mask.sum(dim=-1).clamp(min=1.0)
                    total_loss2 += loss2.mean()
                    n_loss_terms2 += 1
                else:
                    loss1 = torch.sum(-teacher_cls_c[q] * F.log_softmax(student_cls_c[v], dim=-1), dim=-1)
                    total_loss1 += loss1.mean()
                    n_loss_terms1 += 1
            
        total_loss1 = total_loss1 / n_loss_terms1 * self.lambda1
        total_loss2 = total_loss2 / n_loss_terms2 * self.lambda2
        total_loss = dict(cls=total_loss1, patch=total_loss2, loss=total_loss1 + total_loss2)
        self.update_center(teacher_cls, teacher_patch)                  
        return total_loss

    @torch.no_grad()
    def update_center(self, teacher_cls, teacher_patch):
        """
        Update center used for teacher output.
        """
        cls_center = torch.sum(teacher_cls, dim=0, keepdim=True)
        dist.all_reduce(cls_center)
        cls_center = cls_center / (len(teacher_cls) * dist.get_world_size())
        self.center = self.center * self.center_momentum + cls_center * (1 - self.center_momentum)

        patch_center = torch.sum(teacher_patch.mean(1), dim=0, keepdim=True)
        dist.all_reduce(patch_center)
        patch_center = patch_center / (len(teacher_patch) * dist.get_world_size())
        self.center2 = self.center2 * self.center_momentum2 + patch_center * (1 - self.center_momentum2)

class DataAugmentationiBOT(object):
    def __init__(self, global_crops_scale, local_crops_scale, global_crops_number, local_crops_number):
        flip_and_color_jitter = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply(
                [transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)],
                p=0.8
            ),
            transforms.RandomGrayscale(p=0.2),
        ])
        normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

        self.global_crops_number = global_crops_number
        # transformation for the first global crop
        self.global_transfo1 = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=global_crops_scale, interpolation=Image.BICUBIC),
            flip_and_color_jitter,
            utils.GaussianBlur(1.0),
            normalize,
        ])
        # transformation for the rest of global crops
        self.global_transfo2 = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=global_crops_scale, interpolation=Image.BICUBIC),
            flip_and_color_jitter,
            utils.GaussianBlur(0.1),
            utils.Solarization(0.2),
            normalize,
        ])
        # transformation for the local crops
        self.local_crops_number = local_crops_number
        self.local_transfo = transforms.Compose([
            transforms.RandomResizedCrop(96, scale=local_crops_scale, interpolation=Image.BICUBIC),
            flip_and_color_jitter,
            utils.GaussianBlur(p=0.5),
            normalize,
        ])

    def __call__(self, image):
        crops = []
        crops.append(self.global_transfo1(image))
        for _ in range(self.global_crops_number - 1):
            crops.append(self.global_transfo2(image))
        for _ in range(self.local_crops_number):
            crops.append(self.local_transfo(image))
        return crops

def get_random_kernel():
    k = torch.rand(3,3)
    k -= 0.2
    k = k.round()
    k[1,1] = 1
    return k

class Erosion:
    def __init__(self):
        self.fn = morph.erosion

    def __call__(self, img):
        kernel = get_random_kernel()
        return self.fn(img.unsqueeze(0), kernel)[0]

class Dilation:
    def __init__(self):
        self.fn = morph.dilation

    def __call__(self, img):
        kernel = get_random_kernel()
        return self.fn(img.unsqueeze(0), kernel)[0]

class DataAugmentationMorph(object):
    def __init__(self, global_crops_scale, local_crops_scale, local_crops_number, patch_size=16, drop_rate=0.5):
        
        self.patch_size = patch_size
        self.avg2d = torch.nn.AvgPool2d(self.patch_size, self.patch_size)
        self.n_fg = 1 / (patch_size ** 2)
        
        self.drop_rate = drop_rate
        
        normalize = transforms.Compose([
            transforms.ToTensor(),
            #transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

        # The two global crops are cropped explicitly in __call__ rather than inside these
        # Compose pipelines, so the crop rectangle can be recorded. ClusterWiseVICRegLoss
        # needs it to tell which patch tokens of crop 1 and crop 2 cover the same part of
        # the page; see --cluster_vicreg_overlap_only.
        self.global_crop_size = 224
        self.global_crops_scale = global_crops_scale

        # first global crop (everything after the crop itself)
        self.global_transfo1 = transforms.Compose([
            #flip_and_color_jitter,
            #utils.GaussianBlur(1.0),
            utils.GaussianBlur(0.25),
            normalize,
            transforms.RandomApply([Erosion()], p=0.5),
            transforms.RandomApply([Dilation()], p=0.5),
        ])
        # second global crop (everything after the crop itself)
        self.global_transfo2 = transforms.Compose([
            #flip_and_color_jitter,
            utils.GaussianBlur(0.1),
            #utils.Solarization(0.2),
            normalize,
            transforms.RandomApply([Dilation()], p=0.5),
            transforms.RandomApply([Erosion()], p=0.5),
        ])
        # transformation for the local small crops
        self.local_crops_number = local_crops_number
        self.local_transfo = transforms.Compose([
            transforms.RandomResizedCrop(96, scale=local_crops_scale, interpolation=Image.BICUBIC),
            #flip_and_color_jitter,
            
            utils.GaussianBlur(p=0.5),
            normalize,
            transforms.RandomApply([Erosion()], p=0.5),
            transforms.RandomApply([Dilation()], p=0.5),
        ])

    def _global_crop(self, image, transfo):
        """Crop as RandomResizedCrop would, but return the rectangle alongside."""
        i, j, h, w = transforms.RandomResizedCrop.get_params(
            image, scale=self.global_crops_scale, ratio=(3. / 4., 4. / 3.))
        cropped = TF.resized_crop(image, i, j, h, w,
                                  [self.global_crop_size, self.global_crop_size],
                                  interpolation=TF.InterpolationMode.BICUBIC)
        return transfo(cropped), (i, j, h, w)

    def __call__(self, image):
        crops = []
        boxes = []
        for transfo in (self.global_transfo1, self.global_transfo2):
            crop, box = self._global_crop(image, transfo)
            crops.append(crop)
            boxes.append(box)
        for _ in range(self.local_crops_number):
            crops.append(self.local_transfo(image))
            
        
        # Drop empty patches
        
        avgs = [(self.avg2d(im).mean(0)>=self.n_fg).float().flatten() for im in crops]
             
        return crops, torch.tensor(boxes, dtype=torch.int32)


if __name__ == '__main__':
    print('Command: ', str(sys.argv))
    parser = argparse.ArgumentParser('AttMask', parents=[get_args_parser()])
    args = parser.parse_args()
    # if not args.folder_name:
    #     args.folder_name = datetime.datetime.now().strftime(f'%Y%m%d-%H-%M-%S-{petname.Generate()}')
    #args.output_dir = str(Path(args.output_dir) / args.folder_name)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    train_attmask(args)
