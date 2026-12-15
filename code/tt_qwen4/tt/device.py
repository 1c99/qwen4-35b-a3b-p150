"""Open one p150 as a 1x1 mesh (the tt-metal qwen36 modules take a mesh device). Adapted from midnight-p150
`tt_midnight/tt/device.py`: worker dispatch by default (the pinned 18b718f8 tree cannot open a p150 with ETH
dispatch), TT_DISPATCH_CORE_TYPE=eth|worker overrides."""

from __future__ import annotations

import contextlib
import os


def resolve_dispatch() -> str:
    mode = os.environ.get("TT_DISPATCH_CORE_TYPE") or ("eth" if os.environ.get("TT_METAL_SIMULATOR") else "worker")
    if mode not in ("eth", "worker"):
        raise ValueError(f"TT_DISPATCH_CORE_TYPE={mode!r}: expected eth or worker")
    return mode


@contextlib.contextmanager
def open_p150(trace_region_size: int = 0, l1_small_size: int = 32768):
    import ttnn

    kwargs = {"mesh_shape": ttnn.MeshShape(1, 1), "l1_small_size": l1_small_size, "trace_region_size": trace_region_size}
    if resolve_dispatch() == "eth":
        kwargs["dispatch_core_config"] = ttnn.DispatchCoreConfig(ttnn.DispatchCoreType.ETH)
    mesh = ttnn.open_mesh_device(**kwargs)
    try:
        yield mesh
    finally:
        ttnn.close_mesh_device(mesh)


def dram_report(mesh) -> dict:
    """Free / allocated DRAM bytes as the allocator sees them."""
    import ttnn

    dev = mesh.get_devices()[0] if hasattr(mesh, "get_devices") else mesh
    out = {}
    for name in ("num_dram_channels", "dram_size_per_channel"):
        fn = getattr(dev, name, None)
        if fn is not None:
            out[name] = fn()
    view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM) if hasattr(ttnn, "get_memory_view") else None
    if view is not None:
        for k in ("num_banks", "total_bytes_per_bank", "total_bytes_allocated_per_bank", "total_bytes_free_per_bank",
                  "largest_contiguous_bytes_free_per_bank"):
            out[k] = getattr(view, k, None)
    return out
