"""CPU integration tests for public manifests, adapter contracts and export."""

import copy
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "roboicl"))
from plan_manifest import build_plan
from infer_pair import validate_bundle
from prepare import read_json, sha256, ACTION_CHANNELS, ACTION_REPRESENTATION, DUAL_ENCODING
from demo_attention import SPEC


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def manifest(self):
        rows = []
        for i, name in enumerate(("train_q", "train_d", "val_q", "val_d")):
            (self.root / f"{name}.npz").write_bytes(f"test source {i}".encode())
            rows.append(dict(id=name, path=f"{name}.npz", frames=17, kind="franka", task_id="task",
                             family=f"physical_family_{i}"))
        return dict(schema="robokata_manifest_v1", action_representation=ACTION_REPRESENTATION,
                    records=rows, pairs=dict(train=[dict(query="train_q", demo="train_d")],
                                            validation=[dict(query="val_q", demo="val_d")]))

    def plan(self, source, work="work"):
        path = self.root / "manifest.json"
        path.write_text(json.dumps(source))
        return build_plan(path, self.root / work)

    def test_manifest_roundtrip_and_source_identity(self):
        source = self.manifest()
        plan = self.plan(source)
        self.assertEqual(plan, self.plan(source))
        self.assertEqual(plan["encoding"], DUAL_ENCODING)
        self.assertTrue(plan["demo_top_view"])
        self.assertEqual(plan["records"]["train_q"]["source_sha256"], sha256(self.root / "train_q.npz"))
        self.assertEqual(plan["pairs"]["train"][0]["demo_embodiment"], "franka-panda")

    def test_reject_self_duplicate_cross_task_and_unsafe_ids(self):
        source = self.manifest()
        cases = []
        bad = copy.deepcopy(source); bad["pairs"]["train"][0]["demo"] = "train_q"; cases.append(bad)
        bad = copy.deepcopy(source); bad["pairs"]["train"] *= 2; cases.append(bad)
        bad = copy.deepcopy(source); bad["records"][1]["task_id"] = "another_task"; cases.append(bad)
        bad = copy.deepcopy(source); bad["records"][0]["id"] = "../unsafe"; cases.append(bad)
        for bad in cases:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.plan(bad)

    def test_reject_family_lineage_and_content_leakage(self):
        source = self.manifest()
        for field in ("family", "lineage_family"):
            bad = copy.deepcopy(source)
            bad["records"][0][field] = "shared"
            bad["records"][2][field] = "shared"
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.plan(bad)
        (self.root / "val_q.npz").write_bytes((self.root / "train_q.npz").read_bytes())
        with self.assertRaises(ValueError):
            self.plan(source)

    def test_reject_changed_source_or_existing_plan(self):
        source = self.manifest()
        self.plan(source)
        source["records"][0]["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            self.plan(source)
        del source["records"][0]["sha256"]
        (self.root / "train_q.npz").write_bytes(b"changed source")
        with self.assertRaises(ValueError):
            self.plan(source)

    def bundle(self):
        checkpoint = self.root / "adapter.safetensors"
        save_file({"tiny": torch.ones(2, 3)}, checkpoint)
        config = dict(base_model="Robbyant-Research/zero-wam-pretrain",
                      base_model_revision="7040c4195df216c900334ef62d5fdcf05c0601aa",
                      action_representation=ACTION_REPRESENTATION, action_channels=list(ACTION_CHANNELS),
                      actions_per_latent=16, video_encoding=DUAL_ENCODING, demo_attention=SPEC,
                      foresight_indexing=dict(schema="dino_frame_index_v1", key_weight=0.5),
                      lora_rank=106, lora_alpha=212, video_snr_shift=5.0, action_snr_shift=1.0, icl_rope_h=24)
        receipt = dict(size_bytes=checkpoint.stat().st_size, sha256=sha256(checkpoint), global_step=368)
        (self.root / "adapter.json").write_text(json.dumps(receipt))
        path = self.root / "adapter_config.json"
        path.write_text(json.dumps(config))
        return checkpoint, path, ROOT / "configs/normalization.json", config

    def test_public_contract_accepts_original_stats_rejects_corruption(self):
        checkpoint, config_path, stats, _ = self.bundle()
        validate_bundle(checkpoint, config_path, stats)
        checkpoint.write_bytes(checkpoint.read_bytes() + b"corrupt")
        with self.assertRaises(ValueError):
            validate_bundle(checkpoint, config_path, stats)

    def test_public_contract_rejects_camera_action_and_normalization_mismatch(self):
        checkpoint, config_path, stats, config = self.bundle()
        for key, value in (("action_channels", [0]), ("video_encoding", "single-view"),
                           ("lora_alpha", 1), ("base_model_revision", "wrong")):
            bad = {**config, key: value}
            config_path.write_text(json.dumps(bad))
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_bundle(checkpoint, config_path, stats)
        config_path.write_text(json.dumps(config))
        changed = self.root / "stats.json"
        payload = read_json(stats); payload["action"]["q01"][0] += 0.1
        changed.write_text(json.dumps(payload))
        with self.assertRaises(ValueError):
            validate_bundle(checkpoint, config_path, changed)

    def test_local_export_roundtrip_and_custom_normalization(self):
        _, _, original_stats, _ = self.bundle()
        settings = dict(ig_lora_rank=106, ig_demo_attention=SPEC, ig_demo_dropout=0.3,
                        ig_action_representation=ACTION_REPRESENTATION, ig_roboicl_channels=list(ACTION_CHANNELS),
                        ig_action_per_frame=16, snr_shift=5.0, action_snr_shift=1.0, icl_rope_h=24,
                        enable_mcp=True, ig_effective_batch=64, ig_semantic_ifp=dict(weight=0.5),
                        ig_foresight_indexing=dict(schema="dino_frame_index_v1", key_weight=0.5),
                        ig_roboicl_encoding=DUAL_ENCODING, ig_roboicl_cache_sha256="latent",
                        ig_demo_cache_sha256="demo", ig_semantic_ifp_cache_sha256="query", ig_total_epochs=20)
        stats = read_json(original_stats); stats["action"]["q01"][0] += 0.1
        stats_path = self.root / "custom-stats.json"; stats_path.write_text(json.dumps(stats))
        settings["ig_normalization"] = stats
        run = self.root / "run"; run.mkdir()
        (run / "config.json").write_text(json.dumps(settings))
        (run / "sampling_contract.json").write_text(json.dumps(dict(updates_per_epoch=2)))
        tensors = {"tiny": torch.randn(2, 3)}
        checkpoint = self.root / "epoch_001.pt"
        torch.save(dict(global_step=2, progress=dict(epoch=1), native_config=settings,
                        adapter_state_dict=tensors, adaptation=dict(trainable_shapes={"tiny": [2, 3]})), checkpoint)
        output = self.root / "export"
        completed = subprocess.run([sys.executable, str(ROOT / "roboicl/export_checkpoint.py"),
                                   "--run", str(run), "--checkpoint", str(checkpoint), "--epoch", "1",
                                   "--normalization", str(stats_path), "--output", str(output)], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        config, receipt, exported_stats = validate_bundle(output / "adapter.safetensors", output / "adapter_config.json",
                                                         output / "normalization.json")
        self.assertEqual(receipt["global_step"], 2)
        self.assertEqual(exported_stats, stats)
        self.assertEqual(config["normalization_sha256"], sha256(stats_path))
        torch.testing.assert_close(load_file(output / "adapter.safetensors")["tiny"], tensors["tiny"])
        tensors["tiny"][0, 0] = float("nan")
        torch.save(dict(global_step=2, progress=dict(epoch=1), native_config=settings,
                        adapter_state_dict=tensors, adaptation=dict(trainable_shapes={"tiny": [2, 3]})), checkpoint)
        bad_output = self.root / "bad-export"
        failed = subprocess.run([*completed.args[:-1], str(bad_output)], capture_output=True, text=True)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("non-finite", failed.stderr)
        self.assertFalse(bad_output.exists())

    def test_raw_inference_orchestration_with_cpu_standins(self):
        # Exercise real recording/contract/output handling with stand-ins only
        # for DINO, VAE and the large GPU policy. This is not a CUDA model test.
        import infer_pair
        import infer_checkpoint
        import demo_features
        import demo_attention
        import pilot
        from examples.baselines.zero_wam.zero_wam import policy

        checkpoint, config_path, _, _ = self.bundle()
        frames = 17
        source = self.root / "source.npz"
        np.savez_compressed(source, rgb=np.zeros((frames, 2, 224, 224, 3), np.uint8),
                            state=np.zeros((frames, 10), np.float32), action=np.zeros((frames, 10), np.float32),
                            timestamp_s=np.arange(frames) * 0.02, observation_step=np.arange(frames) * 5)
        dino = self.root / "dino"; dino.mkdir(); (dino / "model.safetensors").write_bytes(b"test-encoder")
        empty = self.root / "empty.pt"; empty.write_bytes(b"test-empty-text")
        output = self.root / "prediction.json"
        captured = {}

        class Stream:
            def clear_cache(self):
                pass

        class Actor:
            def __init__(self, config):
                captured["config"] = config
                self.device, self.dtype, self.base_identity = torch.device("cpu"), torch.float32, "test-base"
                self.streaming_vae = Stream()
                self.transformer = torch.nn.Module()
                self.transformer.foresight_indexing = torch.nn.Identity()
                self.transformer.blocks = torch.nn.ModuleList([torch.nn.Module() for _ in range(24)])
                for block in self.transformer.blocks:
                    block.demo_attention = torch.nn.Identity()

            def load_adapter(self, state):
                captured["adapter"] = state

            def prepare_for_eval(self, unused, obs):
                captured["obs"] = obs
                self.demo_features = None  # Same reset semantics as real policy.

            def get_action(self, obs):
                captured["demo_shape"] = tuple(self.demo_features.shape)
                return torch.zeros(1, 16, 10)

        argv = ["infer_pair.py", "--demo", str(source), "--query", str(source), "--model", str(self.root / "base"),
                "--dino", str(dino), "--empty-text", str(empty), "--checkpoint", str(checkpoint),
                "--adapter-config", str(config_path), "--output", str(output)]
        with patch.object(sys, "argv", argv), patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "empty_cache"), patch.object(torch, "autocast", return_value=nullcontext()), \
             patch.object(demo_features, "load_encoder", return_value=torch.nn.Identity()), \
             patch.object(demo_features, "encode", return_value=torch.ones(1, 32, 780)), \
             patch.object(infer_checkpoint, "RoboICLPolicy", Actor), \
             patch.object(demo_attention, "attach_demo_cross_attention"), \
             patch.object(demo_attention, "attach_foresight_indexing") as attach_index, \
             patch.object(pilot, "encode", return_value=torch.zeros(48, 2, 14, 14)), \
             patch.object(policy, "unpack_actions", policy.unpack_actions):
            infer_pair.main()
        result = read_json(output)
        self.assertEqual(np.asarray(result["actions"]).shape, (16, 10))
        self.assertEqual(captured["demo_shape"], (1, 32, 780))
        self.assertEqual(tuple(captured["obs"]["rgb"].shape), (1, 1, 224, 448, 3))
        self.assertEqual(captured["config"].robot_width, 448)
        self.assertEqual(attach_index.call_args.kwargs["query_views"], 2)
        stats = read_json(ROOT / "configs/normalization.json")
        midpoint = (np.asarray(stats["action"]["q01"]) + np.asarray(stats["action"]["q99"]) + 1e-6) / 2
        np.testing.assert_allclose(result["actions"][0], midpoint, atol=1e-6)
        self.assertEqual(result["checkpoint_sha256"], sha256(checkpoint))

    def test_launcher_print_only_contains_full_recipe(self):
        completed = subprocess.run([sys.executable, str(ROOT / "roboicl/launch.py"), "--gpu-ids", "4,5,6,7",
                                   "--work", str(self.root / "work"), "--model", str(self.root / "model"),
                                   "--empty-text", str(self.root / "empty.pt"), "--run-dir", str(self.root / "run"),
                                   "--print-command"], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        cmd = json.loads(completed.stdout)
        self.assertIn("--foresight-indexing", cmd)
        for name in ("--dca-features", "--sf-features"):
            self.assertIn(name, cmd)
        self.assertEqual(cmd[cmd.index("--batch-per-gpu") + 1], "16")
        self.assertNotIn("--cuda-cache-gib", cmd)

    def test_recording_decoder_and_source_validation(self):
        from check_data import check_record
        from recording_io import read_rgb

        path = self.root / "recording.npz"
        frames = 3
        rgb = np.zeros((frames, 2, 224, 224, 3), dtype=np.uint8)
        rgb[:, 1] = 123
        payload = dict(rgb=rgb, state=np.zeros((frames, 10), np.float32), action=np.zeros((frames, 10), np.float32),
                       timestamp_s=np.arange(frames) * 0.02, observation_step=np.arange(frames) * 5)
        np.savez_compressed(path, **payload)
        self.assertEqual(check_record(("sample", dict(recording_path=str(path), frames=frames), self.root)), "sample")
        decoded = read_rgb(path, frames, [0, 2], 2)
        self.assertTrue((decoded[:, 0] == 0).all())
        self.assertTrue((decoded[:, 1] == 123).all())
        payload["timestamp_s"] *= 2
        np.savez_compressed(path, **payload)
        with self.assertRaises(ValueError):
            check_record(("sample", dict(recording_path=str(path), frames=frames), self.root))


if __name__ == "__main__":
    unittest.main()
