"""Small CPU checks for the indexed model; no weights, data, or GPU needed.

Run with the existing training Python: python -m unittest discover -s validation -v
"""

import ast
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.nn.attention.flex_attention import and_masks, or_masks, create_block_mask

ROOT = Path(__file__).resolve().parents[1]
WAN = ROOT / "backend/examples/baselines/zero_wam/zero_wam/wan_va"
sys.path.insert(0, str(ROOT / "roboicl"))
from demo_attention import DemoCrossAttention


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Only these two small modules are required; do not import the VAE/backbone.
package = "_structure_audit_wan"
parent = types.ModuleType(package)
parent.__path__ = [str(WAN)]
sys.modules[package] = parent
semantic = load_module(package + ".semantic_ifp", WAN / "semantic_ifp.py")
foresight = load_module(package + ".foresight_indexing", WAN / "foresight_indexing.py")


class StructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(17)

    def attention(self, views=1):
        module = DemoCrossAttention(16, 16, 2, views)
        module.index_strength = torch.nn.Parameter(torch.tensor([0.8]))
        with torch.no_grad():
            module.gate.fill_(0.5)
        return module

    def test_packed_training_equals_two_independent_streams(self):
        for views in (1, 2):
            for frames in (1, 2, 4, 30):
                with self.subTest(views=views, frames=frames):
                    module = self.attention(views)
                    actions = torch.randn(2, 2 * frames * 16, 16)
                    demo = torch.randn(2, 8 * views * 4, 780 + (2 if views == 2 else 0))
                    index = torch.randn(2, frames, 8).log_softmax(-1)
                    actual = module(actions, demo, index, action_streams=2)
                    expected = torch.cat([
                        module(stream, demo, index) for stream in actions.chunk(2, dim=1)
                    ], dim=1)
                    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_exact_frame_and_demo_cell_assignment(self):
        for streams in (1, 2):
            for views in (1, 2):
                module = self.attention(views)
                index = torch.arange(32).reshape(1, 4, 8).float()
                captured = []

                def capture(q, k, v, attn_mask):
                    captured.append(attn_mask)
                    return torch.zeros_like(q)

                with patch.object(F, "scaled_dot_product_attention", capture):
                    module(torch.zeros(1, streams * 4 * 16, 16),
                           torch.zeros(1, 8 * views * 4, 780 + (2 if views == 2 else 0)),
                           index, action_streams=streams)
                mask = captured[0]
                for stream in range(streams):
                    for frame in range(4):
                        for demo_frame in range(8):
                            expected = 0.8 * index[0, frame, demo_frame]
                            block = mask[0, 0,
                                (stream * 4 + frame) * 16:(stream * 4 + frame + 1) * 16,
                                demo_frame * views * 4:(demo_frame + 1) * views * 4]
                            torch.testing.assert_close(block, expected.expand_as(block))

    def test_training_call_explicitly_declares_two_streams(self):
        tree = ast.parse((WAN / "modules/icl_model.py").read_text())
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and any(k.arg == "demo_log_index" and isinstance(k.value, ast.Call)
                         and isinstance(k.value.func, ast.Attribute) and k.value.func.attr == "pop"
                         for k in node.keywords)]
        self.assertEqual(len(calls), 1)
        self.assertTrue(any(k.arg == "demo_action_streams" and isinstance(k.value, ast.Constant)
                            and k.value.value == 2 for k in calls[0].keywords))

    def test_zero_gates_preserve_baseline_and_old_state_dict(self):
        module = self.attention()
        actions = torch.randn(1, 32, 16)
        demo = torch.randn(1, 32, 780)
        index = torch.randn(1, 2, 8).log_softmax(-1)
        with torch.no_grad():
            module.gate.zero_()
        torch.testing.assert_close(module(actions, demo, index), actions, atol=0, rtol=0)
        module.gate.data.fill_(0.5)
        module.index_strength.data.zero_()
        # SDPA may select a different numeric path for a zero mask vs no mask.
        torch.testing.assert_close(module(actions, demo, index), module(actions, demo), atol=1e-6, rtol=1e-5)
        clone = self.attention()
        clone.load_state_dict(module.state_dict(), strict=True)
        torch.testing.assert_close(clone(actions, demo, index), module(actions, demo, index))

    def test_dropped_demo_has_zero_residual(self):
        module = self.attention()
        actions = torch.randn(1, 64, 16)
        result = module(actions, torch.zeros(1, 32, 780), torch.randn(1, 2, 8), action_streams=2)
        torch.testing.assert_close(result, actions, atol=0, rtol=0)

    def test_cold_start_double_gate_initially_blocks_matching_learning(self):
        indexing = foresight.ForesightIndexing(16, 8, 2, 8, width=8)
        attention = self.attention()
        with torch.no_grad():
            attention.gate.zero_()
            attention.index_strength.zero_()
        key = torch.randn(1, 2, 4, 8, requires_grad=True)
        demo = torch.randn(1, 32, 780)
        output = attention(torch.randn(1, 64, 16), demo,
                           indexing.log_index(key, demo), action_streams=2)
        output.square().mean().backward()
        self.assertGreater(attention.gate.grad.abs().sum().item(), 0)
        self.assertEqual(attention.index_strength.grad.abs().sum().item(), 0)
        self.assertEqual(indexing.projection.weight.grad.abs().sum().item(), 0)
        # The auxiliary key loss is the only initial training signal for keys.
        self.assertIsNone(key.grad)

    def test_activation_checkpoint_preserves_packed_stream_layout_and_gradients(self):
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
        module = self.attention()
        wrapped = checkpoint_wrapper(module, preserve_rng_state=False)
        actions = torch.randn(1, 128, 16, requires_grad=True)
        demo = torch.randn(1, 32, 780)
        index = torch.randn(1, 4, 8).log_softmax(-1)
        actual = wrapped(actions, demo, index, action_streams=2)
        expected = torch.cat([module(x, demo, index) for x in actions.chunk(2, dim=1)], dim=1)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        actual.square().mean().backward()
        self.assertTrue(torch.isfinite(actions.grad).all())
        self.assertGreater(module.index_strength.grad.abs().sum().item(), 0)

    def test_bad_stream_layout_is_rejected(self):
        module = self.attention()
        for streams, tokens in [(0, 64), (3, 64), (2, 65)]:
            with self.assertRaises(ValueError):
                module(torch.zeros(1, tokens, 16), torch.zeros(1, 32, 780),
                       torch.zeros(1, 2, 8), action_streams=streams)

    def test_camera_pooling_does_not_mix_views(self):
        maps = torch.cat([torch.ones(1, 3, 7, 7, 2),
                          torch.full((1, 3, 7, 7, 2), 100.0)], dim=3)
        pooled = semantic.pool_video_states(maps.reshape(1, -1, 2), 3, 7, 14, 2, views=2)
        torch.testing.assert_close(pooled[:, :, :4], torch.ones(1, 3, 4, 2))
        torch.testing.assert_close(pooled[:, :, 4:], torch.full((1, 3, 4, 2), 100.0))

    def test_top_demo_index_ignores_wrist_keys(self):
        module = foresight.ForesightIndexing(16, 8, 2, 8, width=8, views=1, query_views=2)
        key = torch.randn(2, 3, 8, 8)
        demo = torch.randn(2, 32, 20)
        before = module.log_index(key, demo)
        key[:, :, 4:] = torch.randn_like(key[:, :, 4:]) * 100
        after = module.log_index(key, demo)
        torch.testing.assert_close(before, after, atol=0, rtol=0)
        torch.testing.assert_close(after.exp().sum(-1), torch.ones(2, 3))

    def test_matching_gradient_and_key_supervision_are_separate(self):
        module = foresight.ForesightIndexing(16, 8, 2, 8, width=8, views=1, query_views=2)
        key = torch.randn(2, 3, 8, 8, requires_grad=True)
        target = torch.randn_like(key)
        demo = torch.randn(2, 32, 20)
        module.log_index(key, demo)[..., 0].sum().backward()
        self.assertIsNone(key.grad)
        self.assertGreater(module.projection.weight.grad.abs().sum().item(), 0)
        valid = torch.tensor([[True, True, False], [True, False, False]])
        foresight.key_loss([key], target, valid).backward()
        self.assertGreater(key.grad[valid].abs().sum().item(), 0)
        self.assertEqual(key.grad[~valid].abs().sum().item(), 0)

    def test_key_and_attention_parameters_receive_finite_gradients(self):
        indexing = foresight.ForesightIndexing(16, 8, 2, 8, width=8, views=1, query_views=2)
        hidden = torch.randn(2, 3 * 4 * 8, 16, requires_grad=True)
        keys = [indexing.video_key(layer, hidden, 3, 4, 8) for layer in foresight.KEY_LAYERS]
        target = torch.randn(2, 3, 8, 8)
        loss = foresight.key_loss(keys, target, torch.ones(2, 3, dtype=torch.bool))
        attention = self.attention()
        demo = torch.randn(2, 32, 780)
        demo[..., :8] = torch.randn(2, 32, 8)
        actions = torch.randn(2, 2 * 3 * 16, 16, requires_grad=True)
        loss = loss + attention(actions, demo, indexing.log_index(keys[0], demo), action_streams=2).square().mean()
        loss.backward()
        for module in (indexing, attention):
            for name, param in module.named_parameters():
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
        self.assertGreater(hidden.grad.abs().sum().item(), 0)

    def test_semantic_horizons_and_tail_masks(self):
        valid = torch.tensor([[True] * 9 + [False]])
        result = list(semantic.future_anchor_pairs(valid, 4, 2, 2))
        self.assertEqual([shift for shift, _ in result], [2, 6, 10, 14])
        self.assertEqual([int(mask.sum()) for _, mask in result], [7, 3, 0, 0])
        predictions = [torch.randn(1, 10, 4, 8, requires_grad=True) for _ in range(4)]
        losses = semantic.semantic_foresight_losses(predictions, torch.randn(1, 10, 4, 8), valid, 2, 2)
        self.assertTrue(all(torch.isfinite(loss) for loss in losses))
        self.assertEqual(losses[-1].item(), 0)
        sum(losses).backward()
        self.assertEqual(predictions[0].grad[:, 7:].abs().sum().item(), 0)

    def test_temporal_forcing_mask_blocks_future_actions_and_padding(self):
        # Execute the actual mask class, without importing the large backbone.
        source = ast.parse((WAN / "modules/icl_model.py").read_text())
        node = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "ICLAttentionBackend")
        namespace = dict(torch=torch, and_masks=and_masks, or_masks=or_masks,
                         create_block_mask=create_block_mask, ICL_CACHE_TYPE=2)
        exec(compile(ast.Module(body=[node], type_ignores=[]), "icl_model.py", "exec"), namespace)
        backend = namespace["ICLAttentionBackend"]
        # video noisy 0..3, video clean 4..7, action noisy 8..11,
        # action clean 12..15, ICL 16..17, then padding.
        seq = torch.full((128,), -1, dtype=torch.int)
        seq[:18] = 0
        frame = torch.zeros(128, dtype=torch.int)
        frame[:8] = torch.tensor([0, 2, 4, 6] * 2)
        frame[8:16] = torch.tensor([1, 3, 5, 7] * 2)
        noise = torch.ones(128, dtype=torch.int)
        noise[:4] = noise[8:12] = 0
        kind = torch.zeros(128, dtype=torch.int)
        kind[8:16] = 1
        icl = torch.zeros(128, dtype=torch.int)
        icl[16:18] = 1
        mask = backend.build_training_self_mask(seq, frame, noise, kind, icl, -1,
                                                torch.device("cpu"), compile_mask=False)
        indices = torch.arange(128)
        dense = mask.mask_mod(torch.tensor(0), torch.tensor(0), indices[:, None], indices[None, :])
        self.assertTrue(dense[9, 5])   # action chunk 1 sees its clean video
        self.assertFalse(dense[9, 6])  # future clean video
        self.assertFalse(dense[9, 13]) # same-chunk clean action target
        self.assertFalse(dense[1, 5])  # noisy video cannot see its clean target
        self.assertTrue(dense[1, 4])   # previous clean video is allowed
        self.assertTrue(dense[1, 16])  # video sees the demonstration
        self.assertFalse(dense[9, 16]) # action sees demo through the extra attention only
        self.assertFalse(dense[:18, 18:].any())
        self.assertFalse(dense[18:].any())


if __name__ == "__main__":
    unittest.main(verbosity=2)
