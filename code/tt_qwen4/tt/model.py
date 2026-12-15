"""Qwen4-35B-A3B text decoder in TTNN on one p150.

Reused from tt-metal 18b718f8 `models/demos/blackhole/qwen36` (Apache-2.0), unchanged: the Gated DeltaNet layer,
the gated full-attention layer and the sparse MoE block (router, sparse_matmul experts, gated shared expert).
New for Qwen4: the 4-stream hyper-connection residual (`GatedResidual`), the per-layer n-gram embedding (`Ple`),
the sigmoid output gate of the DeltaNet norm, and the model assembly. The QSA indexer of the full-attention layers
is not run: with at most `indexer_budget` tokens of context it selects every causal position, so attention is
dense causal attention (MAX_CONTEXT below enforces that bound).

Residual layout: one [1, 1, S, hc_count * hidden] tile tensor, the four streams side by side.
"""

import contextlib
import math
from dataclasses import dataclass
from pathlib import Path

import torch

import ttnn
from models.demos.blackhole.qwen36.tt.attention.config import AttentionConfig
from models.demos.blackhole.qwen36.tt.attention.gated_attention import Qwen36GatedAttention
from models.demos.blackhole.qwen36.tt.gdn.config import GDNConfig
from models.demos.blackhole.qwen36.tt.gdn.gated_deltanet import Qwen36GatedDeltaNet
from models.demos.blackhole.qwen36.tt.moe.config import MoEConfig
from models.demos.blackhole.qwen36.tt.moe.moe import Qwen36MoE
from models.demos.blackhole.qwen36.tt.rope import compute_rope_freqs
from models.experimental.gated_attention_gated_deltanet.tt import ttnn_gated_deltanet as _gdn_ops

from ..host.checkpoint import TEXT, Checkpoint, cache_key, gdn_state
from .precision import experts_hifi4


@dataclass(frozen=True)
class TextConfig:
    hidden: int
    hc: int
    hc_lowrank: int
    layers: int
    layer_types: tuple
    ple_layers: tuple  # decoder layer indices that run a PLE block
    eps: float
    heads: int
    kv_heads: int
    head_dim: int
    rope_dim: int
    rope_theta: float
    indexer_budget: int
    experts: int
    top_k: int
    moe_inter: int
    shared_inter: int
    vocab: int

    @classmethod
    def from_hf(cls, tc):
        rope = tc["rope_parameters"]
        return cls(tc["hidden_size"], tc["hc_count"], tc["hc_lowrank"], tc["num_hidden_layers"],
                   tuple(tc["layer_types"]), tuple(i - 1 for i in tc.get("ple_layer_ids") or []), tc["rms_norm_eps"],
                   tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"],
                   int(tc["head_dim"] * rope["partial_rotary_factor"]), float(rope["rope_theta"]),
                   tc["indexer_budget"], tc["num_experts"], tc["num_experts_per_tok"], tc["moe_intermediate_size"],
                   tc["shared_expert_intermediate_size"], tc["vocab_size"])


MAX_CONTEXT = 2048
BLOCK = 64  # paged KV block (tokens)
PREFILL_CHUNK = 128  # longest single prefill call; a 512-token call overflows L1 in the DeltaNet chunk kernel


SOFTPLUS_TAIL = -5.0


@contextlib.contextmanager
def qwen4_gdn_ops():
    """Two swaps for the duration of a DeltaNet call.

    1. Qwen4's DeltaNet output norm gates with sigmoid (config output_gate_type); qwen36's op hard-codes silu.
    2. ttnn.softplus at 18b718f8 returns 0 for inputs at or below -5.25 (true value 0.0025 at -6). The decay
       g = -exp(A_log) * softplus(a + dt_bias) then vanishes, for heads with decay rates exp(A_log) up to 237, and
       those heads stop forgetting. Below SOFTPLUS_TAIL, softplus(x) = exp(x) to within exp(2x) / 2, so that branch
       uses exp. Evidence: packaging/evidence/p150/wavefive-r7-9700x/softplus_probe.json
       (code/scripts/softplus_probe.py).
    """
    silu_gate, stock_softplus = _gdn_ops.rms_norm_gated_ttnn, ttnn.softplus

    def gated(x, gate, weight, eps=1e-5, memory_config=None):
        x_normed = ttnn.rms_norm(x, weight=weight, epsilon=eps, memory_config=memory_config)
        return ttnn.multiply(x_normed, ttnn.sigmoid(gate, memory_config=memory_config), memory_config=memory_config)

    def softplus(x, memory_config=None, **kw):
        return ttnn.where(ttnn.lt(x, SOFTPLUS_TAIL), ttnn.exp(x, memory_config=memory_config),
                          stock_softplus(x, memory_config=memory_config, **kw))

    _gdn_ops.rms_norm_gated_ttnn, ttnn.softplus = gated, softplus
    try:
        yield
    finally:
        _gdn_ops.rms_norm_gated_ttnn, ttnn.softplus = silu_gate, stock_softplus


class Ctx:
    """Per-device constants shared by every layer."""

    def __init__(self, mesh, cfg: TextConfig):
        self.mesh, self.cfg = mesh, cfg
        self.experts_hifi4 = False
        self.ckc = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True)
        h, n = cfg.hidden, cfg.hc
        expand = torch.zeros(32, n * h)
        for i in range(n):
            expand[i, i * h:(i + 1) * h] = 1.0
        self.expand = self.tensor(expand)  # [32, n*h]: stream i scalar -> its 2048 columns
        self.group_sum = self.tensor(expand.T.contiguous())  # [n*h, 32]: per-stream column sums

    def tensor(self, t, dtype=ttnn.bfloat16):
        return ttnn.from_torch(t.reshape(1, 1, *t.shape[-2:]) if t.dim() >= 2 else t.reshape(1, 1, 1, -1),
                               dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def weight(self, t, dtype=ttnn.bfloat8_b, cache=None):
        """HF Linear weight [out, in] -> ttnn [in, out]."""
        return ttnn.as_tensor(t.to(torch.bfloat16).T.contiguous().reshape(1, 1, t.shape[1], t.shape[0]), dtype=dtype,
                              layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                              cache_file_name=cache)

    def linear(self, x, w, **kw):
        return ttnn.linear(x, w, compute_kernel_config=self.ckc, **kw)

    def group_rms(self, x, w_plus_one):
        """RMSNorm over each 2048-wide stream of x [1,1,S,n*h], times (1 + weight)."""
        h, S = self.cfg.hidden, x.shape[-2]
        parts = [ttnn.rms_norm(ttnn.slice(x, [0, 0, 0, i * h], [1, 1, S, (i + 1) * h]), epsilon=self.cfg.eps,
                               compute_kernel_config=self.ckc) for i in range(self.cfg.hc)]
        return ttnn.multiply(ttnn.concat(parts, dim=-1), w_plus_one)

    def per_stream(self, s32):
        """[1,1,S,32] per-stream scalars (columns 0..n-1) -> [1,1,S,n*h]."""
        return self.linear(s32, self.expand)

    def repeat_streams(self, y):
        return ttnn.concat([y] * self.cfg.hc, dim=-1)


def _pad_cols(w, cols=32):
    """[out, in] with out < 32 -> zero rows up to `cols` so the ttnn output is one tile wide."""
    return torch.cat([w, w.new_zeros(cols - w.shape[0], w.shape[1])]) if w.shape[0] < cols else w


class GatedResidual:
    """Qwen4MoeTextGatedResidual: mix the 4 streams into one block input, and the per-stream injection weights."""

    def __init__(self, ctx: Ctx, st, prefix, combine=True, cache=None):
        self.ctx = ctx
        c = ctx.cfg
        self.norm_w = ctx.tensor(1.0 + st[prefix + "hc_norm.weight"].float())
        self.down = ctx.weight(st[prefix + "input_mix_weight_down.weight"], cache=cache and f"{cache}.down")
        self.up = ctx.weight(st[prefix + "input_mix_weight_up.weight"], cache=cache and f"{cache}.up")
        self.inject = (ctx.weight(_pad_cols(st[prefix + "block_inject_weight.weight"]), dtype=ttnn.bfloat16,
                                  cache=cache and f"{cache}.inject") if combine else None)
        self.inv_n = 1.0 / c.hc

    def __call__(self, x):
        ctx, c = self.ctx, self.ctx.cfg
        S = x.shape[-2]
        normed = ctx.group_rms(x, self.norm_w)
        mix = ttnn.silu(ttnn.multiply(ctx.linear(normed, self.down), self.inv_n))
        mix = ttnn.sigmoid(ctx.linear(mix, self.up))
        prod = ttnn.multiply(mix, normed)
        h = c.hidden
        mixed = ttnn.slice(prod, [0, 0, 0, 0], [1, 1, S, h])
        for i in range(1, c.hc):
            mixed = ttnn.add(mixed, ttnn.slice(prod, [0, 0, 0, i * h], [1, 1, S, (i + 1) * h]))
        mixed = ttnn.multiply(mixed, self.inv_n)
        if self.inject is None:
            return mixed, None
        inj = ttnn.multiply(ttnn.sigmoid(ttnn.multiply(ctx.linear(normed, self.inject), self.inv_n)), 2.0)
        return mixed, inj

    def combine(self, x, y, inj):
        """x + concat_i(y * inj_i): the block output y [1,1,S,h] injected into every stream."""
        ctx = self.ctx
        return ttnn.add(x, ttnn.multiply(ctx.repeat_streams(y), ctx.per_stream(inj)))


class Ple:
    """Qwen4MoeTextPLELayer on device. The n-gram embedding rows arrive from the host (`tt_qwen4.host.ngram`)."""

    TAPS = 4
    DILATION = 3

    def __init__(self, ctx: Ctx, st, prefix, cache=None):
        self.ctx = ctx
        c = ctx.cfg
        self.key = ctx.weight(st[prefix + "key_proj.weight"], cache=cache and f"{cache}.key")
        self.value = ctx.weight(st[prefix + "value_proj.weight"], cache=cache and f"{cache}.value")
        self.norm_key = ctx.tensor(1.0 + st[prefix + "norm_key.weight"].float())
        self.norm_query = ctx.tensor(1.0 + st[prefix + "norm_query.weight"].float())
        self.norm_conv = ctx.tensor(1.0 + st[prefix + "norm_conv.weight"].float())
        w = st[prefix + "conv1d.weight"].float()[:, 0, :]  # [n*h, 4]; tap k reads t - (3 - k) * dilation
        self.tap_w = [ctx.tensor(w[:, k].contiguous()) for k in range(self.TAPS)]
        self.hist_len = (self.TAPS - 1) * self.DILATION  # 9 rows of history
        taps = torch.zeros(32, c.hc * c.hidden)
        for k in range(self.TAPS - 1):
            taps[k * self.DILATION] = w[:, k]
        self.hist_taps = ctx.tensor(taps)  # rows 0, 3, 6 of the history hold taps 0, 1, 2
        shift = torch.zeros(32, 32)
        for r in range(self.hist_len - 1):
            shift[r, r + 1] = 1.0
        place = torch.zeros(32, 32)
        place[self.hist_len - 1, 0] = 1.0
        self.shift, self.place = ctx.tensor(shift), ctx.tensor(place)
        self.hist = ttnn.zeros([1, 1, 32, c.hc * c.hidden], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                               device=ctx.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.scale = 1.0 / math.sqrt(c.hidden)

    def reset(self):
        ttnn.copy(ttnn.zeros_like(self.hist), self.hist)

    def _gated_values(self, x, e):
        ctx = self.ctx
        key_n = ctx.group_rms(ctx.linear(e, self.key), self.norm_key)
        q_n = ctx.group_rms(x, self.norm_query)
        g = ttnn.multiply(ctx.linear(ttnn.multiply(key_n, q_n), ctx.group_sum), self.scale)
        g = ttnn.multiply(ttnn.sqrt(ttnn.clamp(ttnn.abs(g), min=1e-6)), ttnn.sign(g))
        gv = ttnn.multiply(ctx.per_stream(ttnn.sigmoid(g)), ctx.repeat_streams(ctx.linear(e, self.value)))
        return gv, ctx.group_rms(gv, self.norm_conv)

    def __call__(self, x, e):
        """x [1,1,S,n*h] residual, e [1,1,S,ple_dim] n-gram embeddings -> x + PLE(x, e)."""
        S = x.shape[-2]
        gv, gvn = self._gated_values(x, e)
        if S == 1:
            conv = ttnn.sum(ttnn.multiply(self.hist, self.hist_taps), dim=-2, keepdim=True)
            conv = ttnn.add(ttnn.slice(conv, [0, 0, 0, 0], [1, 1, 1, conv.shape[-1]]),
                            ttnn.multiply(gvn, self.tap_w[-1]))
            new_hist = ttnn.add(ttnn.matmul(self.shift, self.hist),
                                ttnn.matmul(self.place, ttnn.pad(gvn, [(0, 0), (0, 0), (0, 31), (0, 0)], 0.0)))
        else:
            rm = ttnn.to_layout(gvn, ttnn.ROW_MAJOR_LAYOUT)
            prefix = ttnn.slice(ttnn.to_layout(self.hist, ttnn.ROW_MAJOR_LAYOUT), [0, 0, 0, 0],
                                [1, 1, self.hist_len, rm.shape[-1]])  # zeros after reset, else the previous chunk
            padded = ttnn.concat([prefix, rm], dim=2)  # [.., 9 + S, ..]
            conv = ttnn.multiply(gvn, self.tap_w[-1])
            for k in range(self.TAPS - 1):
                start = k * self.DILATION  # tap k sees t - (9 - 3k): rows [3k, 3k + S) of the padded copy
                shifted = ttnn.to_layout(ttnn.slice(padded, [0, 0, start, 0], [1, 1, start + S, padded.shape[-1]]),
                                         ttnn.TILE_LAYOUT)
                conv = ttnn.add(conv, ttnn.multiply(shifted, self.tap_w[k]))
            tail = ttnn.slice(padded, [0, 0, S, 0], [1, 1, S + self.hist_len, padded.shape[-1]])
            new_hist = ttnn.to_layout(ttnn.pad(tail, [(0, 0), (0, 0), (0, 32 - self.hist_len), (0, 0)], 0.0),
                                      ttnn.TILE_LAYOUT)
        ttnn.copy(new_hist, self.hist)
        return ttnn.add(x, ttnn.add(gv, ttnn.silu(conv)))


class DecoderLayer:
    def __init__(self, ctx: Ctx, ckpt: Checkpoint, i: int, cache_root: Path | None):
        c = ctx.cfg
        self.ctx, self.i, self.kind = ctx, i, c.layer_types[i]
        st = ckpt.sub(f"{TEXT}layers.{i}.")
        cache = (cache_root / f"layers.{i}") if cache_root else None
        if cache:
            cache.mkdir(parents=True, exist_ok=True)
        cs = (lambda n: str(cache / n)) if cache else (lambda n: None)
        self.attn_hc = GatedResidual(ctx, st, "attn_hyper_connection.", cache=cs("attn_hc"))
        self.mlp_hc = GatedResidual(ctx, st, "mlp_hyper_connection.", cache=cs("mlp_hc"))
        self.ple = Ple(ctx, st, "ple.", cache=cs("ple")) if i in c.ple_layers else None
        tc = ckpt.text_config
        if self.kind == "linear_attention":
            gcfg = GDNConfig(num_heads=tc["linear_num_key_heads"], num_v_heads=tc["linear_num_value_heads"],
                             head_k_dim=tc["linear_key_head_dim"], head_v_dim=tc["linear_value_head_dim"],
                             conv_kernel_size=tc["linear_conv_kernel_dim"], norm_eps=c.eps,
                             q_dim=tc["linear_num_key_heads"] * tc["linear_key_head_dim"],
                             k_dim=tc["linear_num_key_heads"] * tc["linear_key_head_dim"],
                             v_dim=tc["linear_num_value_heads"] * tc["linear_value_head_dim"])
            self.mixer = Qwen36GatedDeltaNet(ctx.mesh, gcfg, gdn_state(st, tc), cache)
        else:
            acfg = AttentionConfig(num_heads=c.heads, num_kv_heads=c.kv_heads, head_dim=c.head_dim, norm_eps=c.eps,
                                   max_seq_len=MAX_CONTEXT)
            attn_st = {k[len("self_attn."):]: st[k] for k in st if k.startswith("self_attn.") and ".indexer." not in k}
            self.mixer = Qwen36GatedAttention(ctx.mesh, acfg, attn_st, cache)
        mcfg = MoEConfig(hidden_size=c.hidden, num_experts=c.experts, top_k=c.top_k, moe_intermediate_size=c.moe_inter,
                         shared_intermediate_size=c.shared_inter, norm_topk_prob=True, num_devices=1)
        mlp_st = _MoeState(st, cache)
        self.moe = Qwen36MoE(ctx.mesh, mcfg, mlp_st, cache)

    def reset(self):
        if self.kind == "linear_attention":
            self.mixer.reset_state_inplace()
        else:
            self.mixer.reset_cache()
        if self.ple is not None:
            self.ple.reset()

    def mix(self, h, cos, sin, attn=None):
        """h [1,1,S,hidden] -> token-mixer output, same shape. `attn` carries the paged-KV arguments."""
        S = h.shape[-2]
        h3 = ttnn.reshape(h, [1, S, self.ctx.cfg.hidden])
        if self.kind == "linear_attention":
            with qwen4_gdn_ops():
                out = self.mixer.forward(h3, mode="recurrent" if S == 1 else "chunk")
        else:
            out = self.mixer.forward(h3, cos, sin, **(attn or {}))
        return ttnn.reshape(out, [1, 1, S, self.ctx.cfg.hidden])

    def ffn(self, h):
        S = h.shape[-2]
        if S == 1:
            with experts_hifi4(self.ctx.experts_hifi4):
                return self.moe.forward(h, mode="decode")
        pad = (-S) % 32
        hp = ttnn.pad(h, [(0, 0), (0, 0), (0, pad), (0, 0)], 0.0) if pad else h
        with experts_hifi4(self.ctx.experts_hifi4):
            out = self.moe.forward(hp, mode="prefill")
        return ttnn.slice(out, [0, 0, 0, 0], [1, 1, S, out.shape[-1]]) if pad else out

    def __call__(self, x, cos, sin, ple_e=None, record=None, attn=None):
        if self.ple is not None:
            x = self.ple(x, ple_e)
            if record is not None:
                record["ple"] = x
        h, inj = self.attn_hc(x)
        m = self.mix(h, cos, sin, attn)
        x = self.attn_hc.combine(x, m, inj)
        g, inj2 = self.mlp_hc(x)
        f = self.ffn(g)
        if record is not None:
            record.update(mixer_in=h, mixer_out=m, mlp_in=g, mlp_out=f)
        return self.mlp_hc.combine(x, f, inj2)


class _MoeState(dict):
    """The `mlp.` substate for Qwen36MoE. When the expert tensors are already in the ttnn tensor cache, the 1.6 GB
    of bf16 expert weights are not read: Qwen36Experts then loads from the cache files alone."""

    EXPERT_FILES = ("gate_proj", "up_proj", "down_proj")

    def __init__(self, st, cache):
        super().__init__()
        cached = cache is not None and all(any(cache.glob(f"moe.experts.{n}_*.tensorbin")) for n in self.EXPERT_FILES)
        for k in st:
            if not k.startswith("mlp."):
                continue
            if cached and k.startswith("mlp.experts."):
                continue
            self[k[4:]] = st[k]


class Qwen4Text:
    """Embedding (host) -> 40 decoder layers -> stream mixer -> LM head (device)."""

    def __init__(self, mesh, ckpt: Checkpoint, cache_root=None, layers=None, lm_head=True):
        self.cfg = TextConfig.from_hf(ckpt.text_config)
        self.ctx = Ctx(mesh, self.cfg)
        self.ckpt = ckpt
        cache_root = Path(cache_root) / cache_key(ckpt.dir) if cache_root else None
        n = self.cfg.layers if layers is None else layers
        self.layers = [DecoderLayer(self.ctx, ckpt, i, cache_root) for i in range(n)]
        self.final = GatedResidual(self.ctx, ckpt.sub(TEXT + "hyper_connection_mixer."), "", combine=False,
                                   cache=cache_root and str(cache_root / "final_hc"))
        self.cache_root = cache_root
        self.lm_head = self.load_lm_head(ttnn.bfloat8_b) if lm_head else None
        self.embed = ckpt.get(TEXT + "embed_tokens.weight")  # host, bf16
        cos, sin = compute_rope_freqs(self.cfg.rope_dim, MAX_CONTEXT, self.cfg.rope_theta)
        self.cos_cpu, self.sin_cpu = cos, sin
        # Paged KV cache for the full-attention layers: identity page table over MAX_CONTEXT / BLOCK blocks. Prefill
        # fills it, decode writes one slot per step at a device-side position, so decode can be traced.
        nblocks = MAX_CONTEXT // BLOCK
        for layer in self.layers:
            if layer.kind != "linear_attention":
                shape = [nblocks, self.cfg.kv_heads, BLOCK, self.cfg.head_dim]
                layer.mixer.set_paged_kv_cache(*(ttnn.zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                                            device=mesh) for _ in range(2)))
        self.page_table = self._int_rows(torch.arange(nblocks).reshape(1, -1))

    def load_lm_head(self, dtype):
        name = {ttnn.bfloat8_b: "lm_head", ttnn.bfloat16: "lm_head_bf16"}[dtype]
        return self.ctx.weight(self.ckpt.get("lm_head.weight"), dtype=dtype,
                               cache=self.cache_root and str(self.cache_root / name))

    def reset(self):
        for layer in self.layers:
            layer.reset()

    def rope(self, start, S):
        cos = self.cos_cpu[start:start + S].unsqueeze(0)
        sin = self.sin_cpu[start:start + S].unsqueeze(0)
        up = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.ctx.mesh)
        return up(cos), up(sin)

    def stream_input(self, ids):
        """Token ids -> the initial residual [1,1,S,n*h] (the embedding copied into every stream)."""
        e = self.embed[torch.as_tensor(ids)].to(torch.bfloat16)
        e = e.repeat(1, self.cfg.hc).reshape(1, 1, len(ids), -1)
        return ttnn.from_torch(e, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.ctx.mesh)

    def upload(self, t):
        return ttnn.from_torch(t.to(torch.bfloat16).reshape(1, 1, *t.shape[-2:]), dtype=ttnn.bfloat16,
                               layout=ttnn.TILE_LAYOUT, device=self.ctx.mesh)

    def _int_rows(self, t):
        return ttnn.from_torch(t.to(torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                               device=self.ctx.mesh)

    def position(self, pos):
        return self._int_rows(torch.tensor([pos]))

    def forward(self, ids, start, ple_e, upto=None, keep=None, last_only=True):
        """Run tokens `ids` at positions start.. through the layers: a multi-token call is a prefill, a single token
        one decode step. Prefills longer than PREFILL_CHUNK run as consecutive chunks that continue the DeltaNet
        state, the paged KV cache and the PLE history. Returns logits [S or 1, vocab] (torch fp32) or, with `upto`,
        the residual after layer `upto`. `keep` collects per-layer residuals (torch)."""
        S = len(ids)
        assert start + S <= MAX_CONTEXT, f"context {start + S} > {MAX_CONTEXT} (QSA is dense only up to its budget)"
        if S > PREFILL_CHUNK:
            assert upto is None and keep is None, "per-layer capture is for single-chunk prefills"
            outs = [self.forward(ids[c:c + PREFILL_CHUNK], start + c,
                                 ple_e[c:c + PREFILL_CHUNK] if ple_e is not None else None, last_only=last_only)
                    for c in range(0, S, PREFILL_CHUNK)]
            return outs[-1] if last_only else torch.cat(outs)
        assert S == 1 or start % BLOCK == 0, "a prefill chunk starts on a KV block boundary"
        x = self.stream_input(ids)
        cos, sin = self.rope(start, S)
        e = self.upload(ple_e) if ple_e is not None else None
        if S == 1:
            attn = {"position_tensor": self.position(start), "page_table": self.page_table}
        else:
            attn = {"page_table": self.page_table, "chunk_start_idx": start,
                    "chunk_page_table": self._int_rows(torch.arange(start // BLOCK, -(-(start + S) // BLOCK)).reshape(1, -1))}
        for layer in self.layers[: (upto + 1) if upto is not None else None]:
            x = layer(x, cos, sin, ple_e=e, attn=attn)
            if keep is not None:
                keep.append(ttnn.to_torch(x).float().reshape(S, -1))
        if upto is not None:
            return x
        if last_only and S > 1:
            x = ttnn.slice(x, [0, 0, S - 1, 0], [1, 1, S, x.shape[-1]])
        return ttnn.to_torch(self.head(x)).float().reshape(-1, self.lm_head.shape[-1])[:, : self.cfg.vocab]

    def head(self, x):
        h, _ = self.final(x)
        return self.ctx.linear(h, self.lm_head)

    def decode_device(self, x, e, cos, sin, pos):
        """One decode step on device tensors only (no host traffic), so it can be captured as a trace."""
        attn = {"position_tensor": pos, "page_table": self.page_table}
        for layer in self.layers:
            x = layer(x, cos, sin, ple_e=e, attn=attn)
        return self.head(x)

    def decode_host_inputs(self, token, pos, ple_row):
        """Host tensors for one decode step, laid out like the persistent device inputs."""
        x = self.embed[token].to(torch.bfloat16).repeat(self.cfg.hc).reshape(1, 1, 1, -1)
        tile = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        out = {"x": tile(x), "cos": tile(self.cos_cpu[pos:pos + 1].unsqueeze(0).to(torch.bfloat16)),
               "sin": tile(self.sin_cpu[pos:pos + 1].unsqueeze(0).to(torch.bfloat16)),
               "pos": ttnn.from_torch(torch.tensor([pos], dtype=torch.int32), dtype=ttnn.int32,
                                      layout=ttnn.ROW_MAJOR_LAYOUT)}
        if ple_row is not None:
            out["e"] = tile(ple_row.to(torch.bfloat16).reshape(1, 1, 1, -1))
        return out


class TracedDecode:
    """Decode steps replayed from a captured trace. The inputs live in persistent device tensors that the host
    overwrites before each replay; the logits land in the tensor captured as the trace output.

    One trace per request: `release()` at the start of every request, then the request's first decode step runs
    eagerly (a real step that also compiles every program) and the trace is captured right after it. No eager op
    runs while a trace is alive, so nothing allocated by an eager prefill can sit in addresses the trace writes to.
    With one trace kept across requests, an eager 108-token prefill after capture followed by replays hung the
    card on the next prefill (seen twice during development)."""

    def __init__(self, model: Qwen4Text):
        self.m = model
        self.inputs = None
        self.trace_id = None
        self.out = None

    def _run(self):
        i = self.inputs
        return self.m.decode_device(i["x"], i.get("e"), i["cos"], i["sin"], i["pos"])

    def step(self, token, pos, ple_row):
        host = self.m.decode_host_inputs(token, pos, ple_row)
        mesh = self.m.ctx.mesh
        if self.inputs is None:
            self.inputs = {k: ttnn.to_device(v, mesh) for k, v in host.items()}
        else:
            for k, v in host.items():
                ttnn.copy_host_to_device_tensor(v, self.inputs[k])
        if self.trace_id is None:
            logits = ttnn.to_torch(self._run())
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                out = self._run()
                ttnn.end_trace_capture(mesh, tid, cq_id=0)
            except BaseException:
                with contextlib.suppress(Exception):  # the capture may already have ended; re-raise the first error
                    ttnn.end_trace_capture(mesh, tid, cq_id=0)
                ttnn.release_trace(mesh, tid)
                raise
            self.trace_id, self.out = tid, out
        else:
            ttnn.execute_trace(mesh, self.trace_id, cq_id=0, blocking=False)
            logits = ttnn.to_torch(self.out)
        return logits.float().reshape(-1, logits.shape[-1])[:, : self.m.cfg.vocab]

    def release(self):
        if self.trace_id is not None:
            ttnn.release_trace(self.m.ctx.mesh, self.trace_id)
            self.trace_id, self.out = None, None
