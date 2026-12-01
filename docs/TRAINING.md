# Training and export

## Prepare inputs

Install the dependencies and download the base/DINO/empty-text assets as described in the root README. Source your edited `.env`. Keep model files, recordings, caches and run outputs outside the source checkout.

Create a plan from your manifest:

```bash
python roboicl/plan_manifest.py --manifest /absolute/path/manifest.json --work "$WORK"
bash scripts/prepare.sh
```

Preparation runs source validation, train-query statistics, VAE extraction/verification, Demo DINO extraction and Query DINO extraction/verification. `PREP_GPU` selects the device already allocated to extraction. It is independent of `TRAIN_GPUS`.

For the exact original mixed25k dataset layout, replace the first command with:

```bash
python roboicl/prepare.py plan --root /absolute/path/verified-v21-data \
  --mixed-manifest /absolute/path/verified-train25000-manifest \
  --work "$WORK" --dual-view --demo-top-view
```

The official path requires the original verified release metadata and manifests. The public custom-manifest path does not manufacture the original data selection.

For large datasets, the underlying VAE and DINO commands accept `--shards N --shard I`. Assign devices explicitly for each worker. Run VAE verification only after all shards complete. Merge DINO shards by rerunning with `--shards N` and no `--shard`, using the same encoder and precision.

## Check and launch

Review the exact argv without starting a process:

```bash
bash scripts/train.sh --print-command
```

Validate the full caches/configuration on CPU through the trainer:

```bash
bash scripts/train.sh --dry-run
```

This launches the trainer's dry-run path; it requires complete verified caches and imported training dependencies. A CPU dry run is not a CUDA memory or optimizer-step test.

Start the complete recipe:

```bash
bash scripts/train.sh
```

`configs/train.json` is read by `roboicl/launch.py`; pass `--config /absolute/path/recipe.json` to use an edited copy. `--dca-features` and `--sf-features` override the default DINOv2 cache paths. The earlier flags `--demo-features` and `--semantic-features` are aliases. The full model's architecture and LoRA scope/rank are inherited from the source implementation, not separately reconstructed by the shell wrapper. The original run used LoRA rank 106. GPU IDs are supplied explicitly and must match the configured rank count. The scripts never choose or stop other jobs.

The original recipe uses four ranks, batch 16 per GPU, no gradient accumulation in the exact-shape batching path, and an effective batch of 64. Each epoch shuffles and groups exact `(query_length,demo_length)` shapes, discarding incomplete batches. The original 25k split retained 23,552 pair presentations per epoch: 368 updates × 64, or 7,360 updates over 20 epochs. Custom datasets can have a different retained count or insufficient complete batches even when their total pair count exceeds 64.

The public launcher leaves the optional `--cuda-cache-gib` pool disabled. No smaller GPU memory requirement is claimed. BF16, activation checkpointing, FSDP2 and the unchanged full-length trajectories are retained. Training capacity must be measured on the intended CUDA hardware before asserting supported GPU sizes.

## Resume

```bash
bash scripts/train.sh --resume-from "$RUN/checkpoints/latest.pt"
```

Resume uses the same job's checkpoints, caches, source identity, batch topology and options. `--initialize-from` in the underlying train CLI is a warm start with separate compatibility rules; it is not interchangeable with resume. Logs, config, sampling contract, trainable parameter manifest, and checkpoints are written to `RUN`.

## Export one completed epoch locally

```bash
python roboicl/export_checkpoint.py --run "$RUN" \
  --checkpoint "$RUN/checkpoints/epoch_003.pt" --epoch 3 \
  --normalization "$WORK/stats.json" --output "$HOME/robokata-export/epoch-003"
```

The output contains `adapter.safetensors`, `adapter.json`, `adapter_config.json` and `normalization.json`. Export checks the epoch/update boundary, tensor names/shapes and model contract. The config binds the exported normalization by SHA-256. Use only your own/trusted `.pt` training checkpoints, which contain Python/optimizer state; public inference uses Safetensors.

For your exported adapter, pass all four artifacts to the raw inference workflow, including `--normalization /path/to/normalization.json`. Use the normalization exported with the adapter that you trained.

## Optional Hugging Face publishing

`roboicl/publish_epochs.py` retains the original continuous epoch publisher. It uploads to an explicitly supplied existing public model repository owned by the signed-in user. It is never invoked by the training or export launchers. Upload local exports with their normalization when distributing a custom-data model; the legacy continuous publisher's contract does not bundle custom normalization automatically.
