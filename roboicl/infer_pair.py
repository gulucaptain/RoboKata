"""Predict one action chunk from raw recordings and a published indexed adapter."""

import argparse
import json
from pathlib import Path

from prepare import ACTION_CHANNELS, ACTION_REPRESENTATION, DUAL_ENCODING, read_json, sha256

ROOT = Path(__file__).resolve().parents[1]


def validate_bundle(checkpoint, config_path, stats_path):
    config = read_json(config_path)
    receipt = read_json(checkpoint.with_name("adapter.json"))
    if (checkpoint.stat().st_size, sha256(checkpoint)) != (receipt["size_bytes"], receipt["sha256"]):
        raise ValueError("Adapter size or SHA-256 does not match adapter.json")
    from demo_attention import SPEC

    if (config.get("action_representation") != ACTION_REPRESENTATION
            or config.get("base_model") != "Robbyant-Research/zero-wam-pretrain"
            or config.get("base_model_revision") != "7040c4195df216c900334ef62d5fdcf05c0601aa"
            or config.get("action_channels") != list(ACTION_CHANNELS)
            or config.get("actions_per_latent") != 16
            or config.get("video_encoding") != DUAL_ENCODING
            or config.get("demo_attention") != SPEC
            or config.get("foresight_indexing", {}).get("schema") != "dino_frame_index_v1"):
        raise ValueError("This entry point requires the released top-demo / dual-query indexed architecture")
    if config.get("lora_alpha") != 2 * config.get("lora_rank", 0) or config.get("lora_rank", 0) < 1:
        raise ValueError("Unsupported LoRA configuration")
    stats = read_json(stats_path)
    import numpy as np

    if stats.get("representation") != ACTION_REPRESENTATION or stats.get("clip") != 2.0:
        raise ValueError("Expected the adapter's fixed world-hand10 normalization")
    for field in ("action", "state"):
        lo, hi = (np.asarray(stats[field][name], dtype=float) for name in ("q01", "q99"))
        if lo.shape != (10,) or hi.shape != (10,) or not np.isfinite([lo, hi]).all() or (hi < lo).any():
            raise ValueError(f"Invalid {field} normalization bounds")
    # Some published configs do not embed a normalization checksum. Accept only
    # the known published statistics in that case; custom exports embed one.
    expected = config.get("normalization_sha256", "08675bafd28639ddad3d05cd73de755d1cd0bca80aec2be293395f074d1d6aff")
    if sha256(stats_path) != expected:
        raise ValueError("Normalization does not match this adapter; do not refit it on inference data")
    return config, receipt, stats


def recording_length(path):
    import numpy as np

    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return len(data["timestamp_s"])
    if path.suffix == ".hdf5":
        import h5py

        with h5py.File(path, "r") as data:
            return len(data["timestamp"])
    raise ValueError("Demo must be .npz or .hdf5; query must be .npz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("demo", "query", "model", "dino", "empty-text", "checkpoint", "adapter-config", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, default=ROOT / "configs/normalization.json")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--denoise-steps", type=int, default=50)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output already exists")
    if args.query.suffix != ".npz" or args.checkpoint.suffix != ".safetensors":
        parser.error("Use an NPZ query and a published Safetensors adapter")
    if args.denoise_steps < 1:
        parser.error("--denoise-steps must be positive")
    config, receipt, stats = validate_bundle(args.checkpoint, args.adapter_config, args.normalization)
    from check_data import check_record

    for name in ("demo", "query"):
        path = getattr(args, name).resolve()
        check_record((name, {"recording_path": str(path), "frames": recording_length(path)}, path.parent))
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from demo_features import encode as encode_dino, load_encoder, sampled_video
    from demo_attention import attach_demo_cross_attention, attach_foresight_indexing
    from infer_checkpoint import RoboICLPolicy
    from pilot import encode, recording
    from prepare import latent_plan
    from recording_io import read_rgb
    from examples.baselines.zero_wam.zero_wam import policy
    from examples.baselines.zero_wam.zero_wam.action_space import EpisodeActionSpace
    from examples.baselines.zero_wam.zero_wam.config import ZeroWAMConfig

    if not torch.cuda.is_available():
        raise RuntimeError("Full model inference requires a CUDA GPU")
    if config.get("base_model") != "Robbyant-Research/zero-wam-pretrain":
        raise ValueError("Unsupported base model; use the pinned asset download script")
    # Record inputs before encoding so the output identifies the exact assets.
    inputs = {name: sha256(path) for name, path in dict(demo=args.demo, query=args.query,
              dino=args.dino / "model.safetensors", empty_text=args.empty_text,
              normalization=args.normalization).items()}
    encoder = load_encoder(args.dino, "cuda")
    demo_frames = recording_length(args.demo)
    if demo_frames < 2:
        raise ValueError("Demo requires at least two recorded frames")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        demo_features = encode_dino(encoder, sampled_video(args.demo, demo_frames, 1), 1).cpu()
    del encoder
    torch.cuda.empty_cache()

    policy.unpack_actions = lambda tensor, _offset: tensor[..., list(ACTION_CHANNELS)]
    torch.manual_seed(args.seed)
    actor = RoboICLPolicy(ZeroWAMConfig(
        model_path=str(args.model.resolve()), empty_text_embedding=str(args.empty_text.resolve()),
        cache_dir=str(args.output.parent.resolve()), action_dim=10, adapter_rank=config["lora_rank"],
        video_snr_shift=config["video_snr_shift"], action_snr_shift=config["action_snr_shift"],
        icl_rope_h=config["icl_rope_h"], video_inference_steps=args.denoise_steps,
        action_inference_steps=args.denoise_steps, image_size=224, robot_width=448,
    ))
    actor.action_channel_ids = ACTION_CHANNELS
    actor.roboicl_space = EpisodeActionSpace(stats)
    attach_demo_cross_attention(actor.transformer, config["demo_attention"])
    attach_foresight_indexing(actor.transformer, config["foresight_indexing"]["schema"], query_views=2)
    actor.transformer.foresight_indexing.to(device=actor.device, dtype=actor.dtype)
    for layer in config["demo_attention"]["layers"]:
        actor.transformer.blocks[layer].demo_attention.to(device=actor.device, dtype=actor.dtype)
    adapter = load_file(args.checkpoint, device="cpu")
    expected = {n for n, p in actor.transformer.named_parameters() if p.requires_grad}
    missing = expected - adapter.keys()
    if missing:
        raise ValueError(f"Missing inference tensors: {sorted(missing)}")
    actor.load_adapter({name: adapter[name] for name in expected})
    del adapter

    sampling = latent_plan(demo_frames, "demo")
    pixels = read_rgb(args.demo, demo_frames, sampling["sampled_frame_indices"], 1)[:, 0]
    with torch.inference_mode():
        actor.streaming_vae.clear_cache()
        latent = encode(actor.streaming_vae, pixels, np.arange(len(pixels)), (224, 224))
        actor.streaming_vae.clear_cache()
    actor.preview_human_latent = latent[None]
    rgb, _, state = recording(args.query.parent, "query", views=2, record={"recording_path": str(args.query.resolve())})
    obs = {"rgb": torch.from_numpy(rgb[:1].copy()).float().div_(255).unsqueeze(0), "state": state[:1]}
    with torch.inference_mode():
        actor.prepare_for_eval(torch.empty(1), obs)
        actor.demo_features = demo_features.to(device=actor.device, dtype=actor.dtype)
        torch.manual_seed(args.seed)
        action = actor.roboicl_space.denormalize(actor.get_action(obs), "action")
    if action.shape != (1, 16, 10) or not torch.isfinite(action).all():
        raise RuntimeError(f"Invalid predicted action chunk: {action.shape}")
    result = dict(global_step=receipt["global_step"], checkpoint_sha256=receipt["sha256"],
                  input_sha256=inputs, base_identity=actor.base_identity,
                  seed=args.seed, denoise_steps=args.denoise_steps, control_hz=50,
                  action_representation=ACTION_REPRESENTATION,
                  protocol="raw_recording_first_action_chunk", actions=action[0].cpu().tolist())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Wrote 16 action targets to {args.output}")


if __name__ == "__main__":
    main()
