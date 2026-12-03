#!/usr/bin/env python3
"""MRI-APP (MRI Automatic Preprocessing Pipeline) — T1w: N4 bias correction -> skull stripping -> intensity normalization -> MNI152 standardization.

Usage: python mri_preprocess.py sub-01_T1w.nii.gz -o output/ [--norm zscore|minmax]
"""
import argparse
import os
import urllib.request

import ants
import numpy as np

TEMPLATE_URL = "https://templateflow.s3.amazonaws.com/tpl-MNI152NLin2009cAsym/tpl-MNI152NLin2009cAsym_res-01_{}.nii.gz"
TEMPLATE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")


def load_template():
    """MNI152NLin2009cAsym 1mm head T1w + brain mask from TemplateFlow, cached next to this file."""
    os.makedirs(TEMPLATE_DIR, exist_ok=True)
    imgs = []
    for name in ("T1w", "desc-brain_mask"):
        path = os.path.join(TEMPLATE_DIR, f"MNI152NLin2009cAsym_res-01_{name}.nii.gz")
        if not os.path.exists(path):
            urllib.request.urlretrieve(TEMPLATE_URL.format(name), path + ".part")
            os.replace(path + ".part", path)  # never leave a half-downloaded file in the cache
        imgs.append(ants.image_read(path))
    return imgs


def normalize(img, mask, method):
    x, m = img.numpy(), mask.numpy() > 0
    v = x[m]
    if method == "zscore":
        y = (x - v.mean()) / v.std()
    else:  # minmax on 0.5/99.5 percentiles so a few hot voxels (vessels) don't squash the range
        lo, hi = np.percentile(v, [0.5, 99.5])
        y = np.clip((x - lo) / (hi - lo), 0, 1)
    return img.new_image_like(np.where(m, y, 0).astype("float32"))


def preprocess(t1_path, out_dir, norm="zscore"):
    template, template_mask = load_template()
    raw = ants.image_read(t1_path)

    # 1. Bias field correction (N4ITK)
    n4 = ants.n4_bias_field_correction(raw)

    # 2. Skull stripping: register the head to the MNI head template, pull the template brain mask back to native space.
    # shortcut: atlas-based mask is ~1-2 mm less precise at the edges than HD-BET/SynthStrip; swap in one of those if it matters.
    reg = ants.registration(fixed=template, moving=n4, type_of_transform="SyN")
    mask = ants.apply_transforms(fixed=n4, moving=template_mask, transformlist=reg["invtransforms"],
                                 interpolator="nearestNeighbor")
    brain = n4 * mask

    # 3. Intensity normalization inside the brain (background stays 0)
    normed = normalize(brain, mask, norm)

    # 4. Spatial standardization: same registration, resampled onto the MNI 1mm grid (193x229x193)
    mni = ants.apply_transforms(fixed=template, moving=normed, transformlist=reg["fwdtransforms"], interpolator="linear")

    results = {"n4": n4, "brainmask": mask, "brain": brain, "norm": normed, "mni": mni}
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.basename(t1_path).split(".nii")[0]
    for tag, img in results.items():
        ants.image_write(img, os.path.join(out_dir, f"{stem}_{tag}.nii.gz"))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("t1")
    p.add_argument("-o", "--out", default="output")
    p.add_argument("--norm", choices=["zscore", "minmax"], default="zscore")
    a = p.parse_args()
    preprocess(a.t1, a.out, a.norm)
