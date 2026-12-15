import torch


def test_cache_key_names_the_checkpoint(tmp_path):
    from tt_qwen4.host.checkpoint import cache_key

    snap = tmp_path / "snapshots" / "849378c8db0d4537b7c6731738147378729d8920"
    local = tmp_path / "weights"
    for d in (snap, local):
        d.mkdir(parents=True)
        (d / "config.json").write_text('{"a": 1}')
        (d / "model.safetensors.index.json").write_text('{"weight_map": {}}')
    assert cache_key(snap) == "849378c8db0d4537b7c6731738147378729d8920"
    k = cache_key(local)
    assert k.startswith("local-") and k != cache_key(snap)
    (local / "config.json").write_text('{"a": 2}')
    assert cache_key(local) != k


def test_teacher_forced_feeds_the_continuation_through_decode_steps():
    from tt_qwen4.runtime import Generator

    calls = []

    class Model:
        def forward(self, ids, start, e, last_only=True):
            calls.append(("forward", list(ids), start, last_only))
            return torch.zeros(len(ids), 5)

    g = Generator.__new__(Generator)
    g.model, g.ple, g.tracer, g.prefill_mode = Model(), None, None, "chunk"
    g.step = lambda ids, start: calls.append(("step", list(ids), start)) or torch.zeros(1, 5)
    rows = g.teacher_forced([7, 8, 9, 10], prompt_len=2)
    assert len(rows) == 4
    assert calls == [("forward", [7, 8], 0, False), ("step", [9], 2), ("step", [10], 3)]
    calls.clear()
    g.teacher_forced([7, 8, 9])
    assert calls == [("forward", [7, 8, 9], 0, False)]
