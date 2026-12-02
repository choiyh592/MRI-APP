#!/usr/bin/env python3
"""Run the pipeline on a public T1w (OpenNeuro ds000001 sub-01), sanity-check the outputs, save a QC figure."""
import os
import time
import urllib.request

import ants
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mri_preprocess import preprocess, load_template, normalize

URL = "https://s3.amazonaws.com/openneuro.org/ds000001/sub-01/anat/sub-01_T1w.nii.gz"
T1 = "data/sub-01_T1w.nii.gz"
OUT = "output"

if not os.path.exists(T1):
    os.makedirs("data", exist_ok=True)
    urllib.request.urlretrieve(URL, T1)

t0 = time.time()
r = preprocess(T1, OUT, norm="zscore")
print(f"pipeline: {time.time() - t0:.0f}s")

# --- sanity checks ---
template, template_mask = load_template()
m = r["brainmask"].numpy() > 0
vol_ml = m.sum() * np.prod(r["brainmask"].spacing) / 1000
v = r["norm"].numpy()[m]
mni_brain = r["mni"].numpy() != 0
dice = 2 * (mni_brain & (template_mask.numpy() > 0)).sum() / (mni_brain.sum() + (template_mask.numpy() > 0).sum())
print(f"brain volume {vol_ml:.0f} mL | z-score mean {v.mean():.2e} std {v.std():.3f} | "
      f"MNI shape {r['mni'].shape} spacing {r['mni'].spacing} | Dice vs MNI mask {dice:.3f}")
assert 900 < vol_ml < 2000, "brain mask volume implausible -> skull stripping failed"
assert abs(v.mean()) < 1e-3 and abs(v.std() - 1) < 1e-3
assert r["mni"].shape == template.shape and np.allclose(r["mni"].spacing, 1)
assert dice > 0.95, "subject brain does not land on the MNI brain -> registration failed"
mm = normalize(r["brain"], r["brainmask"], "minmax").numpy()[m]
assert mm.min() == 0 and mm.max() == 1

# --- QC figure: one row per stage, mid sagittal/coronal/axial ---
raw = ants.image_read(T1)
rows = [("raw", raw, None), ("N4 corrected", r["n4"], None), ("brain mask", r["n4"], r["brainmask"]),
        ("skull stripped", r["brain"], None), ("z-score", r["norm"], None), ("MNI152 1mm", r["mni"], template_mask)]
fig, ax = plt.subplots(len(rows), 3, figsize=(9, 3 * len(rows)))
for i, (title, img, overlay) in enumerate(rows):
    img = ants.reorient_image2(img, "LPI")  # same display orientation for native and MNI images
    a = img.numpy()
    o = ants.reorient_image2(overlay, "LPI").numpy() if overlay is not None else None
    for j in range(3):
        sl = [slice(None)] * 3
        sl[j] = a.shape[j] // 2
        p, q = [k for k in range(3) if k != j]
        ax[i, j].imshow(np.rot90(a[tuple(sl)]), cmap="gray", aspect=img.spacing[q] / img.spacing[p])  # true mm proportions
        if o is not None:
            ax[i, j].contour(np.rot90(o[tuple(sl)]), levels=[0.5], colors="r", linewidths=0.6)
        ax[i, j].axis("off")
    ax[i, 0].set_title(title, loc="left")
plt.tight_layout()
plt.savefig(f"{OUT}/qc.png", dpi=110)
print(f"saved {OUT}/qc.png")
