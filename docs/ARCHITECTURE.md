# Code and model architecture

All block indices are zero-based. The paper calls the components Demo Cross-Attention (DCA), semantic foresight (SF), and Foresight Indexing (FI). This document describes the published RoboKata implementation. Earlier checkpoints use `demo_attention` and `semantic_ifp` as serialized names. Those names and the adapter contract remain supported.

## 1. Input paths

`prepare.py` creates/verifies VAE latents and fits action/state statistics on unique training queries only. `recording_io.py` reads either Franka NPZ RGB or ALOHA head-camera JPEGs in HDF5. The original VAE demonstration context is retained alongside the added DINO path.

`demo_features.py` uses a frozen DINOv2 ViT-B/14. RGB is normalized with ImageNet statistics and resized to 168×168 for DINO. Eight midpoint samples per demo are pooled to a 2×2 grid. An external-only demo has `[B,32,780]` tokens: 768 visual dimensions, 8 time one-hot dimensions and 4 spatial one-hot dimensions. These tokens describe the full demonstration, independently of its VAE frame count.

`semantic_features.py` encodes query frames at VAE latent anchors. The released dual-view target is `[B,F,8,768]`: two cameras and four cells per camera. A `[B,F]` validity mask excludes anchors beyond real recorded frames. No query DINO encoder is needed at inference.

## 2. Model construction

`roboicl/train.py::install_bridge()` installs the dataset, sampling, model adaptation and input hooks into the vendored trainer. Its `adapt_with_demo()` first applies the base adapters, then attaches DCA. With SF enabled, it removes `mcp_blocks` and `mcp_projections` and creates `SemanticForesightHead`. With FI enabled, it creates `ForesightIndexing` and per-attention index strengths. DCA and SF require the same DINO checkpoint identity.

`--dca-features`, `--sf-features`, and `--foresight-indexing` enable DCA, SF, and FI, respectively. The training CLI also accepts the earlier spellings `--demo-features` and `--semantic-features`. The complete-model launcher always enables all three. The backend handles [LoRA adaptation](../backend/examples/baselines/zero_wam/zero_wam/lora.py) and [state and action conditioning](../backend/examples/baselines/zero_wam/zero_wam/model.py).

## 3. Demo Cross-Attention (DCA)

`roboicl/demo_attention.py::DemoCrossAttention` is attached to blocks 7, 15 and 23. It normalizes action states, projects them into queries, and projects demo tokens into keys/values. Its attention width is 256, with four heads.

```python
Q = Wq(LayerNorm(action_hidden))
K, V = Wkv(demo_tokens)
residual = Wo(SDPA(Q, K, V, attn_mask=index_bias))
action_hidden = action_hidden + tanh(gate) * residual
```

The gate starts at zero. Dropping a demo zeros its entire token tensor; bias-free K/V projections then give a zero residual. Demo dropout is 0.3 in the released training recipe. `index_bias` is absent for DCA alone and supplied by FI in the complete model.

## 4. Semantic foresight (SF)

`backend/.../wan_va/semantic_ifp.py` pools video states per camera and spatial cell. `modules/icl_model.py::forward_train()` collects the **noisy video stream** at blocks 3, 11, 19 and 29, concatenates the pooled features and fuses them with `mcp_mlp_hidden`. A shared bottleneck and four prediction heads output future DINO features.

For head `h`, target offset in latent anchors is:

```python
shift = (1 + h * future_chunk_stride) * chunk_size
```

`future_chunk_stride=2`; training samples chunk sizes 1 through 4. Source and destination anchors must both be valid. Each head uses cosine regression averaged over valid cells. The four head weights are `[0.5,0.25,0.15,0.1]`, followed by the semantic weight 0.5. The legacy configuration key `enable_mcp=True` remains active to route these auxiliary outputs; it does not mean the removed latent MCP branches are trained with SF.

## 5. FI: frame-key regression and soft matching

`backend/.../wan_va/foresight_indexing.py::KEY_LAYERS` maps `{3:7,11:15,19:23}`. Each earlier video block supplies a key for a later action-to-demo read.

During training, FI reads the **clean video stream**. It pools states per camera/cell and predicts 768-dimensional DINO keys with three separate MLPs. `key_loss()` sums cosine regression over these three layers against corresponding-frame query targets. This differs from SF's future-shifted targets and uses separate parameters.

For matching, frame/cell one-hot dimensions are removed from demo tokens. Both keys and demo DINO cells pass through one shared projection and L2 normalization. Corresponding-cell similarities are averaged, divided by a learned temperature, then normalized with `log_softmax` over the eight demo frames. A top-only demo is matched against query external-camera cells; wrist cells still receive key and SF supervision.

The predicted query key is detached on the matching path. Thus the key-regression loss trains key heads/backbone; action-loss gradients through the index can train the matching projection, temperature and attention strength without flowing through that detached key. The learned strength multiplies the log distribution before attention.

## 6. Temporal alignment

Training packs action tokens as `[all noisy actions, all clean actions]`. Each index sequence must first expand across tokens within a frame, then repeat the entire sequence for the second stream. `DemoCrossAttention.forward(..., action_streams=2)` implements that layout. Inference uses one stream. The local release includes this correction; parameter names/shapes are compatible with the published adapter.

The FI recipe sets `noisy_img_prob=0` for clean video conditioning. Causal/temporal masks in `ICLAttentionBackend` prevent access to future clean video and same-chunk clean action targets. CPU tests cover these predicates and packed-stream alignment.

## 7. Training loss

The native trainer in `backend/.../wan_va/train.py` returns video and masked action MSE losses with the configured scheduler weights. The full step computes, before gradient-accumulation scaling:

```text
L = L_video + L_action
    + 0.5 × sum_h(head_weight[h] × L_future_semantics[h])
    + 0.5 × sum_layer(L_frame_key[layer])
```

The training model returns `(video_prediction, action_prediction, semantic_predictions, keys)`. The original trainer's noise schedule, optimizer/update logic and checkpoint path remain in place. Activation checkpointing is enabled; mixed-precision compute is BF16 with FP32 gradient reductions under FSDP2.

## 8. Inference

`RoboICLPolicy` extends the base policy to supply normalized 10D state and DINO demo features. The video stream generates FI indices when updating its cache. The following action stream reads those cached indices and verifies matching frame counts. Inference uses the FI key heads. The SF prediction heads are used during training.

`infer_checkpoint.py` verifies the original plan/cache identities. `infer_pair.py` instead encodes supplied raw demo recordings and uses the initial query image/state. It verifies adapter size/SHA-256 and fixed normalization, then calls the same model/policy integration. It predicts one action chunk and performs no environment interaction.
