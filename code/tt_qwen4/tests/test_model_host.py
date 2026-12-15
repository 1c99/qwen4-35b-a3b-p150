"""tt_qwen4.tt.model host logic against a fake ttnn (no device)."""

import importlib
import sys
import types
from unittest import mock

import pytest
import torch

STUBS = [
    "models", "models.demos", "models.demos.blackhole", "models.demos.blackhole.qwen36",
    "models.demos.blackhole.qwen36.tt", "models.demos.blackhole.qwen36.tt.attention",
    "models.demos.blackhole.qwen36.tt.attention.config", "models.demos.blackhole.qwen36.tt.attention.gated_attention",
    "models.demos.blackhole.qwen36.tt.gdn", "models.demos.blackhole.qwen36.tt.gdn.config",
    "models.demos.blackhole.qwen36.tt.gdn.gated_deltanet", "models.demos.blackhole.qwen36.tt.moe",
    "models.demos.blackhole.qwen36.tt.moe.config", "models.demos.blackhole.qwen36.tt.moe.moe",
    "models.demos.blackhole.qwen36.tt.rope", "models.experimental", "models.experimental.gated_attention_gated_deltanet",
    "models.experimental.gated_attention_gated_deltanet.tt",
    "models.experimental.gated_attention_gated_deltanet.tt.ttnn_gated_deltanet",
]


class FakeTtnn(types.ModuleType):
    def __init__(self):
        super().__init__("ttnn")
        self.calls = []
        self.next_id = 0

    def __getattr__(self, name):
        return mock.MagicMock(name=f"ttnn.{name}")

    def begin_trace_capture(self, mesh, cq_id):
        self.next_id += 1
        self.calls.append(("begin", self.next_id))
        return self.next_id

    def end_trace_capture(self, mesh, tid, cq_id):
        self.calls.append(("end", tid))

    def release_trace(self, mesh, tid):
        self.calls.append(("release", tid))

    def execute_trace(self, mesh, tid, cq_id, blocking):
        self.calls.append(("execute", tid))

    def to_device(self, t, mesh):
        return t

    def copy_host_to_device_tensor(self, src, dst):
        pass

    def to_torch(self, t):
        return t


@pytest.fixture
def fake(monkeypatch):
    tt = FakeTtnn()
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    for name in STUBS:
        monkeypatch.setitem(sys.modules, name, mock.MagicMock(name=name))
    monkeypatch.delitem(sys.modules, "tt_qwen4.tt.model", raising=False)
    model_mod = importlib.import_module("tt_qwen4.tt.model")
    yield tt, model_mod
    sys.modules.pop("tt_qwen4.tt.model", None)


class FakeModel:
    def __init__(self, fail_on_call=None):
        self.ctx = types.SimpleNamespace(mesh=object())
        self.cfg = types.SimpleNamespace(vocab=4)
        self.runs, self.fail_on_call = 0, fail_on_call

    def decode_host_inputs(self, token, pos, ple_row):
        return {"x": token, "cos": pos, "sin": pos, "pos": pos}

    def decode_device(self, x, e, cos, sin, pos):
        self.runs += 1
        if self.runs == self.fail_on_call:
            raise RuntimeError("capture failed")
        return torch.arange(4.0).reshape(1, 4) + x


def test_failed_capture_ends_and_releases_the_trace(fake):
    tt, model_mod = fake
    dec = model_mod.TracedDecode(FakeModel(fail_on_call=2))
    with pytest.raises(RuntimeError, match="capture failed"):
        dec.step(1, 0, None)
    assert tt.calls == [("begin", 1), ("end", 1), ("release", 1)]
    assert dec.trace_id is None and dec.out is None
    dec.release()
    assert tt.calls[-1] == ("release", 1) and len(tt.calls) == 3


def test_capture_then_replay(fake):
    tt, model_mod = fake
    dec = model_mod.TracedDecode(FakeModel())
    assert dec.step(1, 0, None).argmax() == 3
    dec.step(2, 1, None)
    assert tt.calls == [("begin", 1), ("end", 1), ("execute", 1)]
    dec.release()
    assert tt.calls[-1] == ("release", 1) and dec.trace_id is None


EXPERT_FILES = ["moe.experts.gate_proj_dtype_BFLOAT4_B_layout_TILE.tensorbin",
                "moe.experts.up_proj_dtype_BFLOAT4_B_layout_TILE.tensorbin",
                "moe.experts.down_proj_dtype_BFLOAT8_B_layout_TILE.tensorbin"]
STATE = {"mlp.experts.gate_up_proj": 1, "mlp.experts.down_proj": 2, "mlp.gate.weight": 3, "self_attn.q": 4}


@pytest.mark.parametrize("present, skips_experts", [(EXPERT_FILES, True), (EXPERT_FILES[2:], False),
                                                    (EXPERT_FILES[:2], False), ([], False)])
def test_expert_weights_skipped_only_with_every_expert_cache_file(fake, tmp_path, present, skips_experts):
    _, model_mod = fake
    for f in present:
        (tmp_path / f).write_bytes(b"")
    st = model_mod._MoeState(STATE, tmp_path)
    assert ("experts.down_proj" not in st) is skips_experts
    assert st["gate.weight"] == 3 and "self_attn.q" not in st and "q" not in st


def _precision_model():
    ns = types.SimpleNamespace

    def layer(kind):
        mlp = ns(compute_kernel_config="lofi", compute_kernel_config_decode="lofi")
        return ns(kind=kind, mixer=ns(compute_kernel_config="lofi", compute_kernel_config_decode="lofi"),
                  moe=ns(shared=ns(mlp=mlp), router=ns(compute_kernel_config="lofi")))

    m = ns(layers=[layer("linear_attention"), layer("full_attention")], lm_head="head_bfp8", ctx=ns())
    m.load_lm_head = lambda dtype: "head_bf16"
    return m


def test_precision_knobs_raise_only_their_part_and_restore_stock(fake, monkeypatch):
    tt, _ = fake
    tt.WormholeComputeKernelConfig = lambda math_fidelity, **kw: "hifi4"
    monkeypatch.delitem(sys.modules, "tt_qwen4.tt.precision", raising=False)
    precision = importlib.import_module("tt_qwen4.tt.precision")
    m = _precision_model()
    gdn, attn = m.layers

    precision.apply(m, ("attn",))
    assert attn.mixer.compute_kernel_config == attn.mixer.compute_kernel_config_decode == "hifi4"
    assert gdn.mixer.compute_kernel_config == "lofi" and attn.moe.router.compute_kernel_config == "lofi"
    assert m.lm_head == "head_bfp8" and m.ctx.experts_hifi4 is False and m.precision == ("attn",)

    precision.apply(m, ("gdn", "head", "experts"))
    assert gdn.mixer.compute_kernel_config_decode == "hifi4" and attn.mixer.compute_kernel_config == "lofi"
    assert m.lm_head == "head_bf16" and m.ctx.experts_hifi4 is True

    precision.apply(m, ())
    assert {gdn.mixer.compute_kernel_config, attn.mixer.compute_kernel_config_decode} == {"lofi"}
    assert m.lm_head == "head_bfp8" and m.precision == ()
    with pytest.raises(ValueError, match="unknown precision knobs"):
        precision.apply(m, ("lm",))
