# Vesuvius Challenge Diagnostics: PHerc. Paris. 4 Inference & Blending (`ps64_v2`)

A lightweight, reproducible diagnostic report documenting single-GPU inference behavior (`RTX 5060 Ti 16GB`, WSL2 Ubuntu), `uint8` output range verification, and residual patch-boundary tiling behavior on **PHerc. Paris. 4 (Scroll 1)** segments using `phercparis4_w00_ps64_v2_final.pth`.

This repository is intended to help solo/single-GPU contributors avoid silent saturation issues, verify slice statistics without running out of system RAM on massive Zarr volumes, and inspect real-world overlap blending artifacts.

## Summary of Findings

1. **No `uint8` Saturation Clipping:** On an unseen `w09` pilot crop (`2240 × 2240`, active bbox `y=[10172:12412], x=[20416:22656]`), outputs remained well within a healthy dynamic range across `z=24, 32, 40` (max `243–245`, mean `~160.0–160.8`, std `~37.7–39.0`), confirming no clipping at `255`.
2. **Low-RAM Zarr Inspection Pattern:** Directly indexing a channel (`arr[0]`) on a full-segment `(1, 65, 31986, 75710)` Zarr array attempts to allocate **147 GiB** in RAM. Slicing directly with channel + `z` + stride (`arr[ch, z, ::4, ::4]`) locates the active bounding box using minimal memory before extracting full-resolution crops.
3. **Residual Tiling Seams at `--overlap 0.5`:** Even with `--overlap 0.5` and `scipy.ndimage.gaussian_filter(sigma=1.5)`, faint rectangular patch-boundary seams remain visible in the `w09` `z=32` crop.

## Environment & Parameters

* **GPU:** NVIDIA GeForce RTX 5060 Ti (16 GB VRAM)
* **OS:** WSL2 Ubuntu 24.04
* **Model Checkpoint:** `phercparis4_w00_ps64_v2_final.pth`
* **Inference Settings:** `--patch_size 64,128,128`, `--overlap 0.5`, `--batch_size 8`
* **Observed Throughput (`w09` pilot, 2,312 iterations):** ~1.45–1.87 s/it (~66–72 min for one targeted tile)

## `w09` Pilot Statistics (`outputs/pilot_w09_ps64_v2_ov50/blended.zarr`)

* **Full Array Shape:** `(1, 65, 31986, 75710)`, `dtype=uint8`
* **Active Bounding Box (full res):** `y=[10172:12412]` (2,240 px), `x=[20416:22656]` (2,240 px)

| Slice (`z`) | Min | Max | Mean | Std | Nonzero % |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `z=24` | 0.0 | 243.0 | 160.12 | 39.00 | 99.91% |
| `z=32` | 0.0 | 244.0 | 160.02 | 38.62 | 99.91% |
| `z=40` | 0.0 | 245.0 | 160.79 | 37.67 | 99.91% |

## Included Images

* `w09_crop_z24_raw.png` / `w09_crop_z24_sigma1.5.png`
* `w09_crop_z32_raw.png` / `w09_crop_z32_sigma1.5.png`
* `w09_crop_z40_raw.png` / `w09_crop_z40_sigma1.5.png`

## Reproduce Crop Extraction (Low-RAM)

```bash
python3 scripts/inspect_zarr_crop.py
```

*(See `scripts/inspect_zarr_crop.py` for the strided bounding-box finder and `sigma=1.5` PNG exporter.)*
