# Performance: Qwen4-35B-A3B on Tenstorrent p150a

Speed of this port on one Tenstorrent p150a in the WAVEFIVE test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16,
Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`). The text below is the speed section of the model card
(`tt-model.yaml`, `card.performance`), copied unchanged. File names in it are relative to
[`packaging/evidence/p150/wavefive-r7-9700x/`](../packaging/evidence/p150/wavefive-r7-9700x/).

## Precision profiles

The default profile is `fast`.

- `fast`: bfloat4_b expert gate/up, bfloat8_b expert down and other matmul weights, bf16 activations and KV cache; the prompt runs as one prefill (chunked delta-rule kernel in the DeltaNet layers); traced single-token decode.
- `accurate`: Same weights and traced decode as fast; the prompt runs token by token through the traced decode graph (time to first token grows with the prompt).

## Speed on the p150a

Measured on 2026-12-11 on the WAVEFIVE test PC (one p150a, tt-metal v0.81.0-rc1, `18b718f8`; fast dispatch,
worker dispatch cores, 11 x 10 grid, 1 command queue). Traced decode equals eager decode bit for bit: the same
tokens and logits (max absolute difference 0.0) for 8 prompts x 32 tokens (`trace.json`).

Rows are warm, p50 and p90 over N. `code/scripts/bench.py` measures the device rows in one process
(`bench.jsonl`); `code/scripts/served_speed.sh` the served rows (10 requests after one warm-up request;
`served_fast.json`, `served_accurate.json`). HiFi4 attention costs no measurable speed: the same bench with the
stock LoFi attention, run right after on the same host (`bench_base.jsonl`), gave a 92.3 ms traced step, 177.3 ms
eager, and times to first token within 0.6 % of the rows below. Decode is bound by the operation count (below),
and attention matmuls are a small share of the step; that share is inferred, not profiled.

| Path | prompt tokens | p50 | p90 | rate | N |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decode step, traced: host inputs + `execute_trace` + logits readback + argmax | - | 92.7 ms | 92.9 ms | **10.8 tok/s** | 64 |
| Decode step, eager (the same graph op by op) | - | 175.7 ms | 177.4 ms | 5.7 tok/s | 64 |
| First decode step of a request (eager step + trace capture) | - | 444.1 ms | 445.1 ms | - | 5 |
| Time to first token, fast | 16 | 472.9 ms | 473.1 ms | 34 prompt tok/s | 5 |
| Time to first token, fast | 128 | 1485.9 ms | 1486.0 ms | 86 prompt tok/s | 5 |
| Time to first token, fast | 512 | 5781.6 ms | 5781.7 ms | 89 prompt tok/s | 5 |
| Time to first token, fast | 1024 | 11535.9 ms | 11536.7 ms | 89 prompt tok/s | 5 |
| Time to first token, fast | 1984 | 22385.0 ms | 22387.0 ms | 89 prompt tok/s | 5 |
| Time to first token, accurate | 16 | 1827.9 ms | 1828.6 ms | 9 prompt tok/s | 5 |
| Time to first token, accurate | 128 | 12121.6 ms | 12153.0 ms | 11 prompt tok/s | 5 |
| Served `POST /v1/chat/completions`, fast, HTTP client wall (64 new tokens) | 34 | 6.97 s | 6.97 s | server: first token 0.80 s, decode 10.2 tok/s | 10 |
| Served `POST /v1/chat/completions`, accurate, HTTP client wall (64 new tokens) | 34 | 9.37 s | 9.37 s | server: first token 3.50 s, decode 10.8 tok/s | 10 |

Each step includes host work (inputs, the 248,320-value logits readback and the argmax), so host load moves the
decode rate.
Each request captures its own decode trace after one eager step (444 ms), so a short answer decodes slower than
the 10.8 tok/s of the trace replay: the served fast row decodes at 10.2 tok/s over 64 tokens. In the accurate
profile that step is part of the prompt and shows in the time to first token instead.

Decode is bound by the number of device operations per token, not by memory: a step reads about 3 GB of
weights (about 6 ms at the card's memory bandwidth) but runs 6,926 device operations in the 40 layers (180 per
DeltaNet layer, 236 in the layer with the n-gram block, 147 per attention layer; ttnn graph capture,
`code/scripts/profile_summary.py`, `ops.json`), 13.4 microseconds each on average. Fewer, larger operations, not
faster memory, would raise the decode rate.
