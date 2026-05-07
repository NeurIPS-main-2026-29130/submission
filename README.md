# CycloFormer

Inference-only release of **CycloFormer**, a rotation-invariant Transformer
for 16-channel wrist sEMG → 20-DoF hand pose estimation. This repository
contains the model architecture, pretrained-weight loader, forward-kinematics
utility, and a metric suite that exactly reproduces the paper's evaluation
protocol on the public emg2pose benchmark.

> **Anonymous code release** for double-blind review. No author names,
> emails, GitHub URLs, or affiliations appear anywhere in this archive.

---

## What's in here

```
cycloformer/
├── cycloformer/
│   ├── arch.py              # CycloFormer architecture (single file, ~600 lines)
│   ├── inference.py         # Lightning-free ckpt loader + chunked forward pass
│   ├── kinematics.py        # joint-angles → 21-landmark FK
│   ├── evaluate.py          # joint-angle MAE / landmark distance / PA-MPJPE
│   └── umetrack/            # vendored UmeTrack FK subset (3 files; see THIRD_PARTY_NOTICES.md)
├── assets/
│   └── generic_hand_model.json   # UmeTrack hand template
├── configs/
│   ├── cycloformer_4M.yaml
│   └── cycloformer_48M.yaml
├── scripts/
│   ├── run_inference.py     # CLI: predict joint angles + landmarks for one HDF5 session
│   ├── evaluate_session.py  # CLI: score a session against GT
│   ├── download_ckpts.py    # gdown wrapper for the pretrained weights
│   └── smoke_test.sh        # end-to-end reproducibility check
├── tests/
│   └── test_smoke.py        # imports + random-init forward + FK
├── pyproject.toml
├── requirements.txt
├── LICENSE                  # MIT (the CycloFormer code itself)
├── THIRD_PARTY_NOTICES.md   # UmeTrack / PyTorch3D attribution
└── CHECKPOINTS.md           # how to fetch the 4M + 48M weights
```

What is **not** in here:

- Training code, dataloaders, Lightning modules, optimizer configs.
- Vision baselines (HaMeR), cross-modal evaluation, the renderer / MANO
  retargeter — those live in the companion benchmark repository
  referenced from the paper.
- The pretrained weights (~260 MB total). Download separately —
  see [`CHECKPOINTS.md`](CHECKPOINTS.md).
- The emg2pose dataset itself. The authors of that benchmark host it
  publicly; we do not redistribute it.

---

## Install

```bash
git clone <this-zip's-extraction-path> cycloformer
cd cycloformer

python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

That's it — no Lightning, no Hydra, no OmegaConf, no Blender, no MANO.
Just `torch`, `numpy`, `h5py`, `pyyaml`. Total dependency surface is
deliberately tiny so reviewers can spin up the runtime in under a minute.

For the `download_ckpts.py` script, also `pip install gdown`.

---

## Quickstart

### 1. Get the weights

```bash
mkdir -p ckpts
python scripts/download_ckpts.py --variant 48M --out ckpts/cycloformer_48M.ckpt
```

(See [`CHECKPOINTS.md`](CHECKPOINTS.md) for the manual-download URL.)

### 2. Run inference on one HDF5 session

```bash
python scripts/run_inference.py \
    --hdf5    path/to/<session>.hdf5 \
    --ckpt    ckpts/cycloformer_48M.ckpt \
    --config  configs/cycloformer_48M.yaml \
    --out_dir outputs/<session>/ \
    --device  cuda \
    --landmarks
```

Outputs:
- `outputs/<session>/pred_joint_angles.npy`  shape `(T, 20)`
- `outputs/<session>/pred_landmarks.npy`     shape `(T, 21, 3)` (cm)
- `outputs/<session>/run_summary.json`

### 3. Score against ground truth

```bash
python scripts/evaluate_session.py \
    --hdf5    path/to/<session>.hdf5 \
    --ckpt    ckpts/cycloformer_48M.ckpt \
    --config  configs/cycloformer_48M.yaml \
    --device  cuda \
    --out     metrics.json
```

Prints (and writes to `metrics.json`):

```
joint_angle_mae_rad   = 0.07xx       # raw angle error
landmark_distance_mm  = 21.x         # Euclidean per-landmark, no alignment
pa_mpjpe_mm           = 7.x          # Procrustes-aligned (paper's primary metric)
```

### 4. Programmatic API

```python
from cycloformer import (
    load_cycloformer,
    predict_joint_angles,
    predict_landmarks,
    forward_kinematics,
)

model = load_cycloformer(
    ckpt_path="ckpts/cycloformer_48M.ckpt",
    config_path="configs/cycloformer_48M.yaml",
    device="cuda",
)

# emg: (T, 16) float32 numpy at 2 kHz
pred_angles = predict_joint_angles(model, emg, device="cuda")    # (T, 20)
pred_xyz    = predict_landmarks(model, emg, device="cuda")        # (T, 21, 3)
```

---

## Architecture summary

CycloFormer is a single ~1.3 k-line file ([`cycloformer/arch.py`](cycloformer/arch.py)).
Pipeline:

```
(B, 16, T)
  → reshape (B*16, 1, T)
  → SharedTemporalCNN              (1 → 1 channel; same weights for all 16 → exactly equivariant)
  → LayerNorm
  → (B, T', 16, d) → Linear(d → h_dim)
  → N × [SpatialAttention with CircularRoPE | TemporalAttention with LinearRoPE]
  → AttentionPooling over channels  (permutation-equivariant)
  → MLP head → (B, 20, T')
```

Three properties hold by construction:

1. **Cross-user.** Channel-shared CNN + log-magnitude option remove
   per-subject amplitude bias.
2. **Cross-stage.** Factored design (primitives → synergies → dynamics)
   gives compositional generalisation to unseen gesture distributions.
3. **Rotation invariance** under cyclic shift of the 16-channel ring,
   thanks to (a) shared CNN, (b) CircularRoPE in the spatial attention,
   (c) attention-pooling over channels.

The legacy attention paths that earlier iterations of this code shipped
(pre-RoPE-bug-fix, pre-projection variants) have been **stripped** from
this release. Only the corrected `fixed` rope mode — the one actually
used in the paper's reported numbers — remains.

---

## Reproducibility

Reviewers wanting bit-identical paper numbers should:

1. Download the 4M and 48M checkpoints from [`CHECKPOINTS.md`](CHECKPOINTS.md).
2. Obtain the emg2pose dataset from its public mirror (the link is in
   the upstream emg2pose paper).
3. Run [`scripts/smoke_test.sh`](scripts/smoke_test.sh) on one session as
   a quick proof of life:
   ```bash
   export CYCLOFORMER_CKPT=ckpts/cycloformer_48M.ckpt
   export CYCLOFORMER_HDF5=path/to/<one-session>.hdf5
   bash scripts/smoke_test.sh
   ```
4. To match the paper's table, run `evaluate_session.py` over each of
   the 30 held-out validation sessions of the user×stage split and pool
   the per-frame metrics.

The companion benchmark repository (referenced in the paper) provides
the cross-modal HaMeR comparison + the bucketed-by-occlusion analysis;
this repository is intentionally narrower — it is the model + the
metrics needed to verify that the model produces what the paper claims
on its own.

---

## License

CycloFormer's own code (everything outside `cycloformer/umetrack/` and
`assets/generic_hand_model.json`) is released under the **MIT License**
([`LICENSE`](LICENSE)).

The vendored UmeTrack subset is under **CC BY-NC 4.0**; see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

---

## Citation

> Citation is omitted from the anonymous release. The bibliographic entry
> will appear in the camera-ready version after author disclosure.
