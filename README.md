# DEPTH_Recon3D_MASt3R

**Phase 2 item `MASt3R` - S-verification (works + converges on simple data) on FashionLetters36**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled FL36 data; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| MASt3R | M02 state_spatial.reconstruction_3d (depth output checked) | none here (public pretrained weights) | inference only | pass | 0.863 (1 seed) |

## Method

MASt3R (naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric) predicts depth for one image (the image paired with itself, depth = z of the view-1 point map); the prediction is resized to the full image and compared with the projected LiDAR depth after per-image median scaling (AbsRel, delta1 < 1.25); models that claim metric depth also report the unscaled AbsRel. Reference: a constant (median LiDAR) depth per image. Run in a separate environment (p2_3d) with torch 2.5.1 pinned.

Paper: Leroy et al., Grounding Image Matching in 3D with MASt3R, ECCV 2024 (arXiv:2406.09756)

## Results (KITTI Object image_2, 200 images of the KITTI_5k test split (seed 777); ground truth = LiDAR points projected with the KITTI calibration, 1-80 m)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| depth_mast3r | 777 | pass | delta1_medscaled_KITTI5k | 0.863 | - -> - | 0.09 | absrel=0.121, d1=0.863, const_d1=0.285, absrel_metric=0.604, inverted_images=0, sec_per_image=0.132, peak_vram_gb=2.810 |

S verdict rule (S-infer / S-run): loads, runs on every sample with finite output, and the value is at least the job's minimum (stored in `results/<run>/result.json`); nothing is trained.

## Weights (Release v1.0)

No trained weights: the public pretrained weights named under Method are downloaded at run time and are not redistributed here.

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code
$CONDA_PREFIX/../p2_3d/bin/python depth_infer.py --model mast3r --hf naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric --item MASt3R --name depth_mast3r
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. Detector, data, loss, post-processing and mAP50 come unchanged from Statera-Workshop/OD_Image_1-Stage_CenterNet (commit f323948); `code/` adds only the method and the per-step loss log.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- FL36 is synthetic and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
