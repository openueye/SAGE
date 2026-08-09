# SAGE

SAGE (Structure-Anchored Gaussian Enhancement) is a research pipeline for
structure-anchored scene reconstruction and appearance refinement from finite,
calibrated ROS 2 recordings. It compiles an input bag into canonical frames,
builds a structure map, refines appearance, and evaluates the final map over
every accepted frame.

## Installation

The pinned environment is provisioned with conda-lock; the editable install
only registers the `sage` package.

```bash
conda-lock install --name sage conda-lock.yml
conda run -n sage pip install --no-deps --editable .
```

The first renderer invocation compiles the pinned `gsplat` CUDA extension, so
it needs the locked CUDA toolchain and is slower than later runs. Set
`TORCH_CUDA_ARCH_LIST` before training to fix the target architecture.

## Models

SAGE needs the SPNet source tree and two model weights (for dense geometry
priors and the appearance network):

```bash
git clone https://github.com/Wang-xjtu/SPNet.git third_party/SPNet
git -C third_party/SPNet checkout b836bd044517b33d3737094acd6a1f09c2362f04

export SAGE_MODEL_ROOT=/path/to/sage-models
python tools/download_models.py spnet-large-300 --source /path/to/Large_300.pth
python tools/download_models.py alexnet-imagenet --source /path/to/alexnet-owt-7be5be79.pth
```

SPNet supplies the dense geometry priors used by appearance refinement; it can
be disabled for the mapping stage (`spnet.enabled: false`), but refinement
requires it.

## Usage

All commands run from the repository root. `configs/sage.yaml` is the
reference config; a per-Scene config changes only the input identity (bag,
calibration, topics).

Dry-run preflight (does not start training):

```bash
conda run --no-capture-output -n sage python -m sage train \
  --config configs/sage.yaml --output /path/to/output --device cuda --preflight
```

Train — mapping, then refinement, then evaluation:

```bash
conda run --no-capture-output -n sage python -m sage train \
  --config configs/sage.yaml --output /path/to/output --device cuda
```

Republish evaluation from a finished run:

```bash
conda run --no-capture-output -n sage python -m sage evaluate \
  --checkpoint /path/to/output/final/appearance_checkpoint.pt \
  --config configs/sage.yaml --output /path/to/output/evaluation_republished --device cuda
```

The default input adapter is `input.type: rosbag2`. An optional Prepared Scene
is a persisted, replayable form of the same canonical input (`input.type:
prepared_scene`):

```bash
conda run --no-capture-output -n sage python -m sage prepare \
  --config configs/sage.yaml --output /path/to/prepared-scene
```

## Configuration

Configs are strict: unknown fields are rejected, required fields must be
present, and optional fields fall back to the code default — never to a
silently different value. Per-Scene configs should change only the input
identity and machine-local runtime paths.

Calibration belongs to the capture rig, not an individual Scene. Convert a
rig's `cam_in_ex.txt` once per rig:

```bash
conda run --no-capture-output -n sage python ../../02_Datasets/tools/convert_calibration.py \
  --source cam_in_ex.txt --output calibration.yaml \
  --reference-frame odom --pose-frame odin1_base_link \
  --lidar-frame odin1_base_link --camera-frame camera --output-size 800 648
```

## Output layout

```text
output/
├── structure/{checkpoint.pt, map.ply, spnet_dense.pt, run_manifest.json}
├── final/{appearance_checkpoint.pt, appearance_map.ply, run_manifest.json}
└── evaluation/{evaluation.json, run_manifest.json}
```

Existing complete outputs are never silently overwritten — use a new output
directory per experiment.

## Disclaimer

SAGE targets finite, calibrated research scenes. It is not a real-time ROS 2
or safety-critical navigation system.
