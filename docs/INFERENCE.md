# Inference

## Raw recordings with public weights

`roboicl/infer_pair.py` is the public entry point for new recordings. It does not require the private training cache, original dataset manifests, or Query DINO targets. Supply a Franka or ALOHA demonstration and a Franka query NPZ using the data contract.

```bash
CUDA_VISIBLE_DEVICES=0 python roboicl/infer_pair.py \
  --demo /absolute/path/demo.npz --query /absolute/path/query.npz \
  --model "$MODEL" --dino "$DINO" --empty-text "$EMPTY_TEXT" \
  --checkpoint "$ROBOKATA_ASSETS/adapter/adapter.safetensors" \
  --adapter-config "$ROBOKATA_ASSETS/adapter/adapter_config.json" \
  --normalization "$ROBOKATA_ASSETS/adapter/normalization.json" \
  --seed 1 --denoise-steps 50 \
  --output "$HOME/robokata-results/pair-0000.json"
```

The selected GPU must be allocated to this inference job. The script:

1. Verifies adapter size/SHA-256 against its sibling `adapter.json`.
2. Checks the released camera/attention/FI/action schema and normalization identity.
3. Encodes 8 sampled Demo frames with frozen DINOv2 and the complete Demo video with the Wan VAE.
4. Loads the base plus inference adapters, including DCA and FI.
5. Conditions on the first Query image/state, creates the video indices, then predicts one action chunk.
6. Saves 16×10 finite denormalized actions plus input/checkpoint hashes and inference settings in a new JSON file.

The full model requires CUDA. The entry point is intentionally restricted to the released architecture with an external-camera demo and a dual-view query. It does not load `.pt` files, change dataset normalization, or modify the strict-cache inference path. Query future RGB/actions are not model inputs, although the NPZ reader currently loads the complete recording into memory.

The official release includes its normalization file. For published configurations without a normalization checksum, the inference entry point verifies the file against the known release checksum. New local exports embed a checksum and must be used with their exported `normalization.json`:

```bash
CUDA_VISIBLE_DEVICES=0 python roboicl/infer_pair.py \
  --demo /absolute/path/demo.npz --query /absolute/path/query.npz \
  --model "$MODEL" --dino "$DINO" --empty-text "$EMPTY_TEXT" \
  --checkpoint /absolute/path/export/adapter.safetensors \
  --adapter-config /absolute/path/export/adapter_config.json \
  --normalization /absolute/path/export/normalization.json \
  --output "$HOME/robokata-results/custom-model.json"
```

Use the base revision declared by the adapter. The asset downloader pins the published base and records the resolved DINO revision. A local path/architecture match alone does not prove identical weight content; preserve the download provenance. The original experiment's exact DINO weight checksum was not recovered in the local release metadata, so bitwise reconstruction of its DINO cache is not claimed.

## Original verified cache inference

`roboicl/infer_checkpoint.py` retains strict plan/cache checks for the original experiment or a locally trained job:

```bash
CUDA_VISIBLE_DEVICES=0 python roboicl/infer_checkpoint.py \
  --work "$WORK" --model "$MODEL" --empty-text "$EMPTY_TEXT" \
  --demo-features "$WORK/demo-dino.pt" \
  --checkpoint "$RUN/checkpoints/epoch_003.pt" \
  --pair-index 0 --seed 1 --denoise-steps 50 \
  --output "$HOME/robokata-results/heldout-pair-0000.json"
```

For Safetensors, supply `--adapter-config` and keep the sibling `adapter.json`. `.pt` loading retains the original base-model path requirement. The original-cache route deliberately rejects regenerated/moved caches whose hashes or file stamps differ. Run preparation/verification for a new training job rather than editing receipts to bypass checks.

`--disable-demo-attention` is available on this strict-cache entry point. It disables DCA and FI while retaining VAE demo context. The noise seed is reset after model reconstruction for comparisons.

## What the output measures

One chunk is 16 action targets at 50 Hz, covering 0.32 seconds. Output is in `roboicl_world_hand10_absolute`, not native model channel30. The entry points do not execute commands in a simulator or on a robot. Offline action prediction and closed-loop task success are different measurements; this source release does not report new closed-loop results.

For comparisons with the original training run, use the same frozen 1,200 pairs, pair IDs, seeds and denoising settings, and report Franka-demo and ALOHA-demo subsets separately. The earlier validation split overlaps the new training set and must not be used as the held-out test set for this release. New raw recordings are not members of that frozen benchmark unless identified separately.
