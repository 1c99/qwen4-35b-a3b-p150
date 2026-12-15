"""Precision knobs on top of the reused tt-metal qwen36 modules, which run their matmuls at LoFi.

Each knob raises one part of the decoder to HiFi4 math (fp32 accumulation was already on), or the LM head weight
to bfloat16. `apply(model, knobs)` sets exactly the given knobs and restores the stock setting of every other one,
so variants can be switched on one loaded model; `runtime.load` applies SHIPPED. Expert weights keep their formats
(bfloat4_b gate/up, bfloat8_b down): only the math fidelity of the expert matmuls changes.
"""

import contextlib

import ttnn

KNOBS = ("head", "gdn", "attn", "shared", "router", "experts")
# Gated attention at HiFi4: on the p150 it moved the accurate held-out next-token top-1 from 6/9 to 8/9 and kept the
# other splits at or above 7/9 (precision_probe_v1/v2.json). No other single knob lifted that row; attn+shared
# reached 7/9 there, attn+gdn 6/9.
SHIPPED = ("attn",)


def _hifi4(cfg):
    return ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                                            packer_l1_acc=getattr(cfg, "packer_l1_acc", False))


LAYER_KNOBS = ("gdn", "attn", "shared", "router")


def _owners(layers, knob):
    """(object, attribute) pairs holding the compute kernel configs a knob raises."""
    for layer in layers:
        if knob == "gdn" and layer.kind == "linear_attention" or knob == "attn" and layer.kind != "linear_attention":
            yield from ((layer.mixer, "compute_kernel_config"), (layer.mixer, "compute_kernel_config_decode"))
        elif knob == "shared" and layer.moe.shared is not None:
            yield from ((layer.moe.shared.mlp, "compute_kernel_config"),
                        (layer.moe.shared.mlp, "compute_kernel_config_decode"))
        elif knob == "router":
            yield layer.moe.router, "compute_kernel_config"


def _check(knobs):
    unknown = set(knobs) - set(KNOBS)
    if unknown:
        raise ValueError(f"unknown precision knobs {sorted(unknown)}: expected some of {KNOBS}")


def apply_layers(layers, knobs, stock):
    """The per-layer knobs only; `stock` keeps each config as built so a later call can restore it."""
    _check(knobs)
    for knob in LAYER_KNOBS:
        for obj, attr in _owners(layers, knob):
            key = (id(obj), attr)
            stock.setdefault(key, getattr(obj, attr))
            setattr(obj, attr, _hifi4(stock[key]) if knob in knobs else stock[key])


def apply(model, knobs):
    stock = model.__dict__.setdefault("_stock_precision", {})
    apply_layers(model.layers, knobs, stock)
    stock.setdefault("lm_head", model.lm_head)
    if "head" in knobs:
        if "lm_head_bf16" not in stock:
            stock["lm_head_bf16"] = model.load_lm_head(ttnn.bfloat16)
        model.lm_head = stock["lm_head_bf16"]
    else:
        model.lm_head = stock["lm_head"]
    model.ctx.experts_hifi4 = "experts" in knobs
    model.precision = tuple(k for k in KNOBS if k in knobs)


@contextlib.contextmanager
def experts_hifi4(on):
    """ttnn.sparse_matmul (the routed-expert matmuls, which pass no compute config) at HiFi4 while active."""
    if not on:
        yield
        return
    stock = ttnn.sparse_matmul
    cfg = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                                           packer_l1_acc=True)

    def sparse_matmul(*args, **kw):
        kw.setdefault("compute_kernel_config", cfg)
        return stock(*args, **kw)

    ttnn.sparse_matmul = sparse_matmul
    try:
        yield
    finally:
        ttnn.sparse_matmul = stock
