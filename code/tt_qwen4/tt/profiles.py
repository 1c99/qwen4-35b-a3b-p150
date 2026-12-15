"""Serve profiles. Both use the same weights (bfloat4_b expert gate/up, bfloat8_b expert down and other matmul
weights) and the same traced decode; they differ only in how the prompt is fed.

fast:     one multi-token prefill; the DeltaNet layers use tt-metal's chunked delta-rule kernel
          (per-layer DeltaNet output PCC about 0.998 against fp32).
accurate: the prompt goes token by token through the traced decode graph (per-layer DeltaNet output PCC about
          0.9998), so time to first token grows linearly with the prompt.
"""

PROFILES = {"fast": {"prefill": "chunk"}, "accurate": {"prefill": "decode"}}
DEFAULT = "fast"


def resolve(name):
    name = name or DEFAULT
    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r}: expected one of {sorted(PROFILES)}")
    return name
