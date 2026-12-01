# Release scope and provenance

## Source baseline

This release is derived from the original mixed25k source checkout at Git commit `81c6a72`. The official adapter is distributed through [RoboKata on Hugging Face](https://huggingface.co/gulucaptain/RoboKata). The public repository is `gulucaptain/robokata`.

The source subset includes the full model, VAE/data integration, training/checkpoint system and recorded-pair inference. Historical duplicate baselines, unrelated RoboTwin training, diagnostic logs, server launch records, datasets and model binaries are omitted from this working tree. The source ZIP omits Git metadata; the GitHub release branch retains the original public source ancestry.

## Third-party code and assets

The inherited integration layer retains its [MIT license and Xunzhe Zhou copyright notice](../backend/LICENSE). The vendored Zero-WAM/Wan subset comes from [upstream commit `08e2c4a`](https://github.com/robbyant-research/Zero-WAM/tree/08e2c4ae41e2b63573a299825cebe6753481407c). Its [Apache-2.0 license](../backend/examples/baselines/zero_wam/zero_wam/wan_va/LICENSE.txt), source notices, and [record of local modifications](../backend/examples/baselines/zero_wam/zero_wam/wan_va/UPSTREAM.md) accompany the code.

The official adapter requires the pinned [foundation checkpoint](https://huggingface.co/Robbyant-Research/zero-wam-pretrain). The foundation model, DINOv2 encoder, empty-text tensor, and RoboKata weights are downloaded separately and retain their own terms. Access and terms for RoboICL/RoboKata recordings and manifests are handled separately from this source release.

## Model behavior retained

- DCA uses blocks 7, 15 and 23, width 256, four heads and zero-initialized gates.
- SF predicts future frozen-DINO semantics instead of the old latent MCP objective.
- FI key layers 3, 11 and 19 guide the corresponding later A layers.
- Demo is external-only; query is external + left wrist.
- Original model settings and zero-initialized FI strength are retained. The separate B1-top-index02 initialization/freeze strategy is not included.
- The current local action-stream alignment correction is included. It changes the bias expansion for packed noisy/clean training streams and adds `demo_action_streams=2` at the call site. It preserves weight names/shapes and the single-stream inference layout. Thus this release is **not byte-identical to the original training snapshot**, and retraining can differ from the historical run.

The original implementation used the labels A for DCA and B1 for SF. The code uses paper terminology for Python classes and training options, with compatibility aliases for earlier imports and commands. Serialized adapter names, schema IDs, and checkpoint keys follow the format used by the original checkpoints.

## Public tooling added

- Portable reference config, environment example and launch scripts.
- A custom manifest converter with source hashing and family/content split checks.
- A raw-recording inference entry point that retains the same policy/model path without requiring original training caches.
- A one-epoch local Safetensors exporter with normalization checksum and bundled statistics.
- Export rejects non-finite tensors and stages the local bundle before making the output directory visible.
- Versioned asset download, English/Chinese docs, CPU tests and GitHub Actions checks.

Strict-cache inference remains available for historical experiments. The new raw-recording path is a separate protocol and does not claim membership in the original frozen evaluation split.

## Reproducibility limits

The original dataset release, 25k derived manifests, full training checkpoint/optimizer state and cached features are not bundled. The code can train the complete architecture on user manifests; exact original data reproduction additionally requires the original verified manifests and recordings. The historical DINO encoder's exact weight checksum is absent from the recovered local release metadata. The download helper records the resolved public encoder revision for new runs, but bitwise equivalence to historical features is not asserted.

Full model execution requires CUDA hardware and large model assets. Local release validation covers CPU structure/gradients, data-manifest and export integration, CLI imports, shell/Python syntax, local documentation links and publication-content checks. It does not establish full CUDA inference, official-data retraining, hardware memory capacity or closed-loop task success. The raw-recording inference entry point must be validated with real weights on the intended CUDA environment before being described as GPU-validated.

See [the validation report](../validation/REPORT.json) for the checks performed on this release. The raw inference orchestration test uses CPU stand-ins for the GPU policy and encoders; it validates data/config/output wiring without claiming numerical equivalence of a full-model CUDA forward.

## GitHub publication

The directory is a standalone repository payload. `scripts/check_release.py` checks for model/data binaries, oversized files, credential-like strings, private server/user paths and broken local Markdown links. `.gitignore` excludes common runtime artifacts. Source and public model adapters are distributed separately.

The included CI runs CPU checks on pushes and pull requests; it does not download large weights or start GPU jobs. Runtime identity/config checks remain part of the model entry points.
