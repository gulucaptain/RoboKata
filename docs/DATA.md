# Data contract

## Franka recordings (demo or query)

An NPZ file must load with `numpy.load(path, allow_pickle=False)` and contain:

| Key | Shape | Type / meaning |
| --- | --- | --- |
| `rgb` | `[T,2,224,224,3]` | uint8 RGB; external camera first, left wrist second |
| `state` | `[T,10]` | finite float32, absolute world-hand10 representation |
| `action` | `[T,10]` | finite float32, same coordinate/channel convention |
| `timestamp_s` | `[T]` | 50 Hz time, interval 0.02 seconds |
| `observation_step` | `[T]` | physics-step counter, increments of 5 |

Timing must satisfy `timestamp_s == observation_step * 0.004`, within `1e-5`. At least two frames are required by the public manifest adapter. Both camera arrays remain present in an NPZ demo, although the released model consumes only its external view. Query actions are training targets; the raw inference entry point reads the initial RGB/state and never conditions on recorded future actions.

This representation has 10 task-space channels packed into native model channels `[0,1,2,3,4,5,6,7,8,28]`. It is not a generic joint-position vector. Converters must preserve the source world-hand pose/rotation convention, gripper convention, units and alignment. This repository does not infer those conventions from an arbitrary robot log. The tenth dimension has fixed normalization bounds `[-1,1]`.

## ALOHA demonstrations

ALOHA is accepted as a demonstration only, in `.hdf5` with:

- `timestamp`: `[T]`, seconds, 50 Hz.
- `physics_step`: `[T]`, increments of 5, consistent with timestamp × 250 Hz.
- `observation/head_camera/rgb`: `[T]`, each element containing JPEG bytes decoding to 224×224 RGB.

Only the head-camera images are read. ALOHA state/action arrays are not supervised by this recipe.

## Portable manifest

Create a JSON file outside the source checkout. Paths below are relative to the manifest's directory; absolute paths also work. Supply additional real training pairs as needed.

```json
{
  "schema": "robokata_manifest_v1",
  "action_representation": "roboicl_world_hand10_absolute",
  "seed": 1,
  "records": [
    {"id":"train_q","path":"records/train_q.npz","frames":200,"kind":"franka","task_id":"task_a","family":"train_initial_a"},
    {"id":"train_d","path":"records/train_d.npz","frames":220,"kind":"franka","task_id":"task_a","family":"train_initial_b"},
    {"id":"val_q","path":"records/val_q.npz","frames":200,"kind":"franka","task_id":"task_a","family":"heldout_initial_a"},
    {"id":"val_d","path":"records/val_d.npz","frames":220,"kind":"franka","task_id":"task_a","family":"heldout_initial_b"}
  ],
  "pairs": {
    "train": [{"query":"train_q","demo":"train_d"}],
    "validation": [{"query":"val_q","demo":"val_d"}]
  }
}
```

The example illustrates the schema; one pair is insufficient for training. The released 4×16 sampler needs at least four full per-GPU batches across its exact-length buckets for one optimizer update. Use enough same-shape directed pairs; `train.py` reports insufficient full batches rather than padding.

IDs must be unique filename-safe strings. Pair tasks must match. Demo/query physical families must be independent. Optional `lineage_family` identifies shared physical ancestry; optional `sha256` checks source identity. Training and validation must share neither physical families nor byte-identical recordings. Different copies/augmentations of the same physical trajectory must use the same family/lineage identifiers; hashes alone cannot establish independence.

```bash
python roboicl/plan_manifest.py --manifest /absolute/path/manifest.json --work "$WORK"
```

The converter computes recording SHA-256 values and creates `plan.json` in the existing backend schema. It rejects an incompatible existing plan. `check_data.py` subsequently verifies array shapes, finite values, timing and representative RGB decoding; cache creation rechecks source hashes. Paths and timestamps in generated caches are local and must be reverified after moving them.

## Original training data

`prepare.py plan --mixed-manifest` retains the exact original dataset checks: verified v2.1 bundle, 12k new + 13k old pairs, 1,200 evaluation pairs, independent family splits and source hashes. It expects the original `records.jsonl`, `pairs.jsonl`, `validation.json` plus the verified dataset release metadata. These files and the recordings are not bundled in this source release. Custom-manifest training uses the same model/objectives but does not reproduce the original data selection or its measured update count.

Original datasets must be distributed separately with their own access instructions and terms. This source package does not claim to include those materials. The custom-manifest path lets users train the complete architecture without depending on private server paths or the original selection files.
