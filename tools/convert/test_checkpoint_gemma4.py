"""Tests for checkpoint_gemma4.py on tiny synthetic checkpoints shaped as Google's releases: the vision tower (the pack's
vision/mmproj: one block of the gemma4_vision tower, its position tables, standardisation and embedding projection), and
the text model's per-layer inputs and shared keys (E4B).

    python3 tools/convert/test_checkpoint_gemma4.py
    python3 -m unittest discover -s tools/convert -p 'test_checkpoint_gemma4.py'"""
import json
import multiprocessing
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint as C  # noqa: E402
import checkpoint_gemma4 as G  # noqa: E402
import model_sections as S  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from test_checkpoint import write_safetensors  # noqa: E402

VH, VHEADS, VHD, VFF, PATCH, POOL, TABLE, TEXT_H = 8, 2, 4, 12, 2, 3, 5, 16
rng = np.random.default_rng(5)


def bf16_values(shape) -> np.ndarray:
    x = rng.standard_normal(shape).astype(np.float32)
    return (x.view(np.uint32) & 0xFFFF0000).view(np.float32)


class Fixture:
    def __init__(self, d: Path, extra: dict | None = None, vision_cfg: dict | None = None):
        self.v = {}
        V, B = G.VISION, G.VISION + "encoder.layers.0."
        shapes = {V + "patch_embedder.input_proj.weight": (VH, 3 * PATCH * PATCH),
                  V + "patch_embedder.position_embedding_table": (2, TABLE, VH),
                  V + "std_bias": (VH,), V + "std_scale": (VH,),
                  "model.embed_vision.embedding_projection.weight": (TEXT_H, VH),
                  B + "input_layernorm.weight": (VH,), B + "post_attention_layernorm.weight": (VH,),
                  B + "pre_feedforward_layernorm.weight": (VH,), B + "post_feedforward_layernorm.weight": (VH,),
                  B + "self_attn.q_norm.weight": (VHD,), B + "self_attn.k_norm.weight": (VHD,),
                  B + "self_attn.q_proj.linear.weight": (VH, VH), B + "self_attn.k_proj.linear.weight": (VH, VH),
                  B + "self_attn.v_proj.linear.weight": (VH, VH), B + "self_attn.o_proj.linear.weight": (VH, VH),
                  B + "mlp.gate_proj.linear.weight": (VFF, VH), B + "mlp.up_proj.linear.weight": (VFF, VH),
                  B + "mlp.down_proj.linear.weight": (VH, VFF),
                  "model.language_model.norm.weight": (TEXT_H,)}
        shapes.update(extra or {})
        tens = {}
        for k, sh in shapes.items():
            self.v[k] = bf16_values(sh)
            tens[k] = ("BF16", sh, (self.v[k].view(np.uint32) >> 16).astype("<u2").tobytes())
        write_safetensors(d / "model-00001-of-00001.safetensors", tens)
        vc = {"model_type": "gemma4_vision", "hidden_activation": "gelu_pytorch_tanh", "attention_bias": False,
              "use_clipped_linears": False, "standardize": True, "hidden_size": VH, "patch_size": PATCH,
              "pooling_kernel_size": POOL, "num_attention_heads": VHEADS, "head_dim": VHD, "intermediate_size": VFF,
              "num_hidden_layers": 1, "rms_norm_eps": 1e-6, "position_embedding_size": TABLE, "default_output_length": 280,
              "rope_parameters": {"rope_theta": 100.0, "rope_type": "default"}}
        vc.update(vision_cfg or {})
        (d / "config.json").write_text(json.dumps({"model_type": "gemma4", "vision_config": vc,
                                                   "text_config": {"model_type": "gemma4_text", "hidden_size": TEXT_H}}))
        (d / "processor_config.json").write_text(json.dumps({"image_processor": {
            "patch_size": PATCH, "pooling_kernel_size": POOL, "do_normalize": False, "image_mean": [0.0] * 3,
            "image_std": [1.0] * 3, "max_soft_tokens": 280}}))


def build(fx_args=None) -> tuple[Fixture, GGUFFile, bytes]:
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        fx = Fixture(d, **(fx_args or {}))
        ck = C.Checkpoint(d)
        out = d / "mmproj.gguf"
        G.mmproj(ck, out, "Tiny")
        return fx, GGUFFile(out), out.read_bytes()


class VisionTower(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx, cls.g, cls.raw = build()
        cls.t = {x.name: x for x in cls.g.tensors}

    def values(self, name):
        x = self.t[name]
        at = self.g.data_start + x.offset
        if x.type_name == "F32":
            return np.frombuffer(self.raw[at:at + 4 * x.elements], "<f4")
        return (np.frombuffer(self.raw[at:at + 2 * x.elements], "<u2").astype(np.uint32) << 16).view(np.float32)

    def test_the_metadata_is_llama_cpps_gemma4v(self):
        md = self.g.metadata
        self.assertEqual((md["general.architecture"], md["clip.vision.projector_type"]), ("clip", "gemma4v"))
        self.assertEqual([md["clip.vision." + k] for k in ("patch_size", "embedding_length", "feed_forward_length", "block_count",
                                                           "attention.head_count", "projector.scale_factor", "projection_dim")],
                         [PATCH, VH, VFF, 1, VHEADS, POOL, TEXT_H])
        self.assertEqual(md["clip.vision.rope.freq_base"], 100.0)
        self.assertEqual((md["clip.vision.image_mean"], md["clip.vision.image_std"]), ([0.0] * 3, [1.0] * 3))
        self.assertEqual(len(self.t), 1 + 4 + 13)   # the patch embedding, the globals, one block

    def test_the_patch_embedding_is_a_convolution(self):
        # [out][(row, column, channel)] as llama.cpp's convolution [out][channel][row][column]
        pw = self.fx.v[G.VISION + "patch_embedder.input_proj.weight"].reshape(VH, PATCH, PATCH, 3).transpose(0, 3, 1, 2)
        self.assertEqual((self.t["v.patch_embd.weight"].type_name, self.t["v.patch_embd.weight"].shape), ("F32", [PATCH, PATCH, 3, VH]))
        np.testing.assert_array_equal(self.values("v.patch_embd.weight"), pw.reshape(-1))

    def test_the_tensors_move_as_stored(self):
        V, B = G.VISION, G.VISION + "encoder.layers.0."
        self.assertEqual(self.t["v.position_embd.weight"].shape, [VH, TABLE, 2])
        for name, src in (("v.position_embd.weight", V + "patch_embedder.position_embedding_table"), ("v.std_bias", V + "std_bias"),
                          ("v.std_scale", V + "std_scale"), ("mm.input_projection.weight", "model.embed_vision.embedding_projection.weight"),
                          ("v.blk.0.ln1.weight", B + "input_layernorm.weight"),
                          ("v.blk.0.attn_post_norm.weight", B + "post_attention_layernorm.weight"),
                          ("v.blk.0.ln2.weight", B + "pre_feedforward_layernorm.weight"),
                          ("v.blk.0.ffn_post_norm.weight", B + "post_feedforward_layernorm.weight"),
                          ("v.blk.0.attn_q_norm.weight", B + "self_attn.q_norm.weight"),
                          ("v.blk.0.attn_q.weight", B + "self_attn.q_proj.linear.weight"),
                          ("v.blk.0.attn_out.weight", B + "self_attn.o_proj.linear.weight"),
                          ("v.blk.0.ffn_gate.weight", B + "mlp.gate_proj.linear.weight"),
                          ("v.blk.0.ffn_down.weight", B + "mlp.down_proj.linear.weight")):
            np.testing.assert_array_equal(self.values(name), self.fx.v[src].reshape(-1), err_msg=name)
        for name in ("v.blk.0.ln1.weight", "v.std_bias", "v.position_embd.weight"):
            self.assertEqual(self.t[name].type_name, "F32")
        for name in ("v.blk.0.attn_q.weight", "v.blk.0.ffn_up.weight", "mm.input_projection.weight"):
            self.assertEqual(self.t[name].type_name, "BF16")

    def test_an_unknown_vision_tensor_is_refused(self):
        with self.assertRaisesRegex(S.ConvertError, "no pack counterpart"):
            build({"extra": {G.VISION + "encoder.layers.0.layer_scalar": (1,)}})

    def test_clipped_linears_are_refused(self):
        with self.assertRaisesRegex(S.ConvertError, "use_clipped_linears"):
            build({"vision_cfg": {"use_clipped_linears": True}})


class PerLayerInputs(unittest.TestCase):
    """Six layers (window, full) x 3, the last two reading the keys of the last window and the last full layer before them."""
    H, FF, NQ, NKV, HD, HDF, PLI, V, L, SHARED = 128, 200, 2, 1, 64, 128, 128, 40, 6, 2

    def checkpoint(self, d: Path, cfg: dict | None = None, extra: dict | None = None):
        P, kinds = G.TEXT, ["sliding_attention", "full_attention"] * 3
        sh = {P + "embed_tokens.weight": (self.V, self.H), P + "norm.weight": (self.H,),
              P + "embed_tokens_per_layer.weight": (self.V, self.L * self.PLI),
              P + "per_layer_model_projection.weight": (self.L * self.PLI, self.H),
              P + "per_layer_projection_norm.weight": (self.PLI,)}
        for l, kind in enumerate(kinds):
            hd, b = self.HD if kind == "sliding_attention" else self.HDF, f"{P}layers.{l}."
            sh |= {b + "self_attn.q_proj.weight": (self.NQ * hd, self.H), b + "self_attn.o_proj.weight": (self.H, self.NQ * hd),
                   b + "self_attn.k_proj.weight": (self.NKV * hd, self.H), b + "self_attn.v_proj.weight": (self.NKV * hd, self.H),
                   b + "self_attn.q_norm.weight": (hd,), b + "self_attn.k_norm.weight": (hd,),
                   b + "mlp.gate_proj.weight": (self.FF, self.H), b + "mlp.up_proj.weight": (self.FF, self.H),
                   b + "mlp.down_proj.weight": (self.H, self.FF), b + "layer_scalar": (1,),
                   b + "per_layer_input_gate.weight": (self.PLI, self.H), b + "per_layer_projection.weight": (self.H, self.PLI)}
            sh |= {b + k + "_layernorm.weight": (self.H,) for k in ("input", "post_attention", "pre_feedforward", "post_feedforward")}
            sh[b + "post_per_layer_input_norm.weight"] = (self.H,)
        sh.update(extra or {})
        self.v = {k: bf16_values(s) for k, s in sh.items()}
        write_safetensors(d / "model-00001-of-00001.safetensors", {
            k: ("BF16", sh[k], (x.view(np.uint32) >> 16).astype("<u2").tobytes()) for k, x in self.v.items()})
        tc = {"model_type": "gemma4_text", "hidden_size": self.H, "intermediate_size": self.FF, "num_hidden_layers": self.L,
              "vocab_size": self.V, "vocab_size_per_layer_input": self.V, "layer_types": kinds, "head_dim": self.HD,
              "global_head_dim": self.HDF, "num_attention_heads": self.NQ, "num_key_value_heads": self.NKV,
              "num_global_key_value_heads": None, "hidden_size_per_layer_input": self.PLI, "num_kv_shared_layers": self.SHARED}
        (d / "config.json").write_text(json.dumps({"model_type": "gemma4", "text_config": tc | (cfg or {})}))
        return C.Checkpoint(d)

    def test_a_sharing_layer_has_no_keys_of_its_own(self):
        with tempfile.TemporaryDirectory() as d:
            t = G.Plan(self.checkpoint(Path(d)), None).tensors
        for l in range(self.L):
            for k in ("attn_k.weight", "attn_v.weight", "attn_k_norm.weight"):
                self.assertEqual(f"blk.{l}.{k}" in t, l < self.L - self.SHARED, f"blk.{l}.{k}")
            self.assertEqual((t[f"blk.{l}.inp_gate.weight"].ne, t[f"blk.{l}.proj.weight"].ne),
                             ([self.H, self.PLI], [self.PLI, self.H]))
        self.assertEqual(t["per_layer_token_embd.weight"].ne, [self.L * self.PLI, self.V])

    def test_the_token_tables(self):
        with tempfile.TemporaryDirectory() as d, multiprocessing.Pool(1) as pool:
            plan = G.Plan(self.checkpoint(Path(d)), None)
            embd = b"".join(plan.chunks("token_embd.weight", pool))
            pli = b"".join(plan.chunks("per_layer_token_embd.weight", pool))
            self.assertEqual(embd, plan.float_bytes("token_embd.weight"))
            self.assertEqual(len(pli), plan.tensors["per_layer_token_embd.weight"].expected_bytes())
        want = self.v[G.TEXT + "embed_tokens_per_layer.weight"].reshape(-1, 32)
        got = S.q8_0_values(np.frombuffer(pli, np.uint8)).reshape(-1, 32)
        step = np.abs(want).max(axis=1, keepdims=True) / 127
        self.assertLess(float((np.abs(got - want) / step).max()), 0.6)   # half a step, and the scale's own fp16 rounding

    def test_what_the_engine_does_not_run_is_refused(self):
        for cfg, extra, what in (({"num_kv_shared_layers": 6}, None, "that has none"),
                                 ({"vocab_size_per_layer_input": 8}, None, "another vocabulary"),
                                 ({}, {G.TEXT + "layers.0.extra.weight": (1,)}, "no pack counterpart")):
            with tempfile.TemporaryDirectory() as d, self.assertRaisesRegex(S.ConvertError, what):
                G.Plan(self.checkpoint(Path(d), cfg, extra), None)


if __name__ == "__main__":
    unittest.main()
