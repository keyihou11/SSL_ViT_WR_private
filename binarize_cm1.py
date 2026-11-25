#!/usr/bin/env python3
"""Paper-faithful Sauvola binarization for CM1/FormWR page scans.

Matches Raven et al. "Self-Supervised Vision Transformers for Writer Retrieval"
(arXiv:2409.00751): "we binarize them ... using Sauvola Binarization with a
window size of 51". Everything else (grayscale via channel mean, the
`image < local_threshold` -> ink=255/white, background=0/black convention,
skimage's default Sauvola k=0.2 / r=128) matches prepare_data.py::process_image_
exactly. Only difference vs that function: forces .png output so a 1-bit image
isn't re-saved through lossy JPEG.
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from skimage import io
from skimage.filters import threshold_sauvola
from tqdm.auto import tqdm

WINDOW_SIZE = 51  # paper value for color-only datasets (HisIR19); CM1 is the same case


def _one(in_dir, out_dir, filename, skip_existing):
    stem = os.path.splitext(filename)[0]
    out_path = os.path.join(out_dir, stem + ".png")
    if skip_existing and os.path.exists(out_path):
        return "skip"
    try:
        image = io.imread(os.path.join(in_dir, filename))
        if image.ndim == 3:
            image = np.mean(image, axis=2).astype(np.uint8)
        thr = threshold_sauvola(image, window_size=WINDOW_SIZE)
        binary = image < thr  # ink (dark) -> True
        io.imsave(out_path, (binary * 255).astype(np.uint8), check_contrast=False)
        return "ok"
    except Exception as e:  # noqa: BLE001
        return f"err {filename}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--no-skip-existing", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted(
        f for f in os.listdir(args.in_dir)
        if os.path.splitext(f)[1].lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff")
    )
    print(f"binarizing {len(files)} images  {args.in_dir} -> {args.out_dir}  (Sauvola w={WINDOW_SIZE})")

    ok = skip = err = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_one, args.in_dir, args.out_dir, f, not args.no_skip_existing) for f in files]
        for fut in tqdm(as_completed(futs), total=len(futs)):
            r = fut.result()
            if r == "ok":
                ok += 1
            elif r == "skip":
                skip += 1
            else:
                err += 1
                print(r)
    print(f"done: ok={ok} skip={skip} err={err}  -> {len(os.listdir(args.out_dir))} files in out_dir")


if __name__ == "__main__":
    main()
