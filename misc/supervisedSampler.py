"""
Dataset/sampler machinery for the supervised (ArcFace+triplet) aggregator
fine-tuning script. One training example = one page (`Document`); its "bag"
is a stack of 224x224 windows to be run through the backbone and pooled by
`GatedVLADAggregator`. Two curriculum stages differ only in which windows
get sampled per page (see `train_supervised_aggregator.py`), both precomputed
once per Document and stashed as `doc.stage1_keypoints`/`doc.stage2_keypoints`.
"""
import math

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


class WriterPageBagDataset(Dataset):
    def __init__(self, document_set, mode, stage1_num_samples, stage2_max_windows):
        self.docs = document_set.docs  # fixed order list; index is stable for the sampler
        self.mode = mode
        self.stage1_num_samples = stage1_num_samples
        self.stage2_max_windows = stage2_max_windows

    def __len__(self):
        return len(self.docs)

    def __getitem__(self, idx):
        doc = self.docs[idx]
        if self.mode == 'stage1':
            doc.keypoints = doc.stage1_keypoints
            patches = doc.get_samples(self.stage1_num_samples)
        else:
            # 'stage2' and 'eval' both use the dense-grid-then-cap policy,
            # each reading its own precomputed keypoint attribute
            # (doc.stage2_keypoints / doc.eval_keypoints).
            doc.keypoints = getattr(doc, f'{self.mode}_keypoints')
            # Subsample the KEYPOINTS, not the materialized patches. This used to call
            # get_samples(-1), building a 3x224x224 float tensor for every keypoint --
            # 602 KB each -- and only then discard all but stage2_max_windows of them.
            # On ICDAR17 a page carries ~470 eval keypoints at stride 56, so ~280 MB was
            # wasted per page; a BullingerDB page carries ~3200, i.e. ~1.9 GB built and
            # thrown away, multiplied by however many DataLoader workers are in flight.
            # get_samples(n) already draws n indices uniformly without replacement, which
            # is the same distribution as drawing all of them and then keeping n
            # (verified empirically), so this is a pure cost saving.
            patches = doc.get_samples(self.stage2_max_windows)
        bag = torch.stack(patches)  # [N_i, 3, 224, 224]
        # Drop the decoded page. Document.load_img_pil caches it in doc.img and nothing
        # clears it, so each DataLoader worker would hold every page it ever touched.
        # One __getitem__ reads all of this page's windows, so the cache buys nothing
        # across calls and costs everything: the eval pass walks 12768 pages, ~1600 per
        # worker at 8 workers, and a BullingerDB page is ~11 MB as PIL mode "1" -- about
        # 140 GB against a 117 GiB limit, which is how job 4261477 was OOM-killed.
        # ICDAR17's 1182 pages at ~2.5 MB total ~3 GB, so this never surfaced there.
        # ConcatDocumentDataset has the same fix for the inference-side path.
        doc.img = None
        return bag, doc.writer_id, doc.page_id


def bag_collate_fn(batch):
    bags, writer_ids, page_ids = zip(*batch)
    return list(bags), torch.tensor(writer_ids, dtype=torch.long), torch.tensor(page_ids, dtype=torch.long)


class WriterPKBatchSampler(Sampler):
    """Every batch = pages from `writers_per_batch` randomly chosen writers.

    With `pages_per_writer=None` (the default) a batch takes ALL pages of each chosen
    writer. That is only safe when every writer has the same small number of pages --
    true for ICDAR17's training split, which is exactly 394 writers x 3 pages.

    It is catastrophic on a skewed corpus. BullingerDB's official training split has
    164 writers of which 100 have a single page while five have 412-1131, so a batch
    that happens to draw the largest writer would be 1131 pages x 16 windows = 18k
    224x224 crops through the backbone, while another batch is 32 pages. Batch size
    would vary by three orders of magnitude and the large draws cannot fit in memory.

    Set `pages_per_writer=K` to draw K pages per writer per epoch instead (all of them
    if the writer has fewer). Batches are then a fixed P*K pages, and a writer with
    many pages contributes a different random subset each epoch rather than swamping
    one batch."""

    def __init__(self, writer_to_indices, writers_per_batch, seed=0, drop_last=True,
                 pages_per_writer=None):
        self.writer_ids = sorted(writer_to_indices.keys())
        self.writer_to_indices = writer_to_indices
        self.P = writers_per_batch
        self.K = pages_per_writer
        self.seed = seed
        self.epoch = 0
        self.drop_last = drop_last

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        g = np.random.default_rng(self.seed + self.epoch)
        order = g.permutation(self.writer_ids)
        n_batches = len(order) // self.P if self.drop_last else math.ceil(len(order) / self.P)
        for b in range(n_batches):
            batch = []
            for w in order[b * self.P:(b + 1) * self.P]:
                idxs = self.writer_to_indices[int(w)]
                if self.K is not None and len(idxs) > self.K:
                    idxs = g.choice(idxs, size=self.K, replace=False).tolist()
                batch.extend(idxs)
            yield batch

    def __len__(self):
        return len(self.writer_ids) // self.P if self.drop_last else math.ceil(len(self.writer_ids) / self.P)


def build_writer_to_indices(document_set):
    writer_to_indices = {}
    for idx, doc in enumerate(document_set.docs):
        writer_to_indices.setdefault(doc.writer_id, []).append(idx)
    return writer_to_indices
