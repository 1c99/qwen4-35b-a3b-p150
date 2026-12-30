**Research use only. Not a medical device. Not for diagnosis or treatment.**

# Qwen4-35B-A3B on Tenstorrent p150a

The text decoder of Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B`), a general-purpose language model, running on one Tenstorrent Blackhole p150a with an OpenAI-compatible HTTP server.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/1c99/qwen4-35b-a3b-p150/actions/workflows/ci.yml/badge.svg)](https://github.com/1c99/qwen4-35b-a3b-p150/actions/workflows/ci.yml)
[![tt-metal 18b718f8](https://img.shields.io/badge/tt--metal-18b718f8-6f42c1)](https://github.com/tenstorrent/tt-metal/tree/18b718f8cc9c9f15ecec754e28489d1dc915dd81)
[![Status: Runs on p150a](https://img.shields.io/badge/status-Runs%20on%20p150a-green)](#results-on-tenstorrent-p150a)

## What it does

- Runs the 40-layer text decoder: 30 Gated DeltaNet layers, 10 gated full-attention layers, a 256-expert top-8 mixture of experts per layer, 4-stream hyper-connections and the per-layer n-gram embedding.
- Takes text in and returns greedy text out, with a context of at most 2048 tokens.
- Runs in two profiles with the same weights and traced decode: `fast` (the prompt runs as one chunked prefill, the default) and `accurate` (the prompt runs token by token through the decode graph).
- Serves `POST /v1/chat/completions`, `POST /v1/completions` (non-streaming), `GET /v1/models` and `GET /health`.
- This is not a medical model. It ships with the medical ports as a general LLM on the same card.

## Results on Tenstorrent p150a

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Decode step, traced, one decode graph for both profiles (p50, N=64) | 10.8 | 10.8 | tok/s |
| Time to first token, 16-token prompt (p50, N=5) | 472.9 | 1827.9 | ms |
| Time to first token, 128-token prompt (p50, N=5) | 1485.9 | 12121.6 | ms |
| Served `POST /v1/chat/completions`, 64 new tokens, client wall (p50, N=10) | 6.97 | 9.37 | s |

Source: [`bench.jsonl`](packaging/evidence/p150/wavefive-r7-9700x/bench.jsonl), [`served_accurate.json`](packaging/evidence/p150/wavefive-r7-9700x/served_accurate.json), [`served_fast.json`](packaging/evidence/p150/wavefive-r7-9700x/served_fast.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/qwen4-35b-a3b-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`), batch 1 unless stated. Status: **Runs on p150a**.

Every speed row and how it was measured: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Quickstart

**Install.** This runs only on a p150a: first set up tt-metal `18b718f8` and its `python_env` ([PYTHON.md](PYTHON.md#install); it has `ttnn` and the tt-metal `models/` code, and `uv` but no `pip`). The weights and tensor cache need about 140 GB of disk.

```bash
export TT_METAL_HOME=$HOME/tt-metal && source $TT_METAL_HOME/python_env/bin/activate
git clone https://github.com/1c99/qwen4-35b-a3b-p150 && cd qwen4-35b-a3b-p150
uv pip install -e ".[server]"
code/scripts/fetch_samples.sh weights/qwen4    # the pinned checkpoint, about 114 GB
```

**Run.**

```python
from tt_qwen4.api import Qwen4

with Qwen4.open("weights/qwen4", cache_root="tt_cache", profile="fast") as llm:
    r = llm.chat([{"role": "user", "content": "Name three primary colours."}], max_tokens=64, enable_thinking=False)
    print(r["text"], r["ttft_s"], r["decode_tok_s"])
```

**Serve.**

```bash
QWEN4_WEIGHTS=weights/qwen4 QWEN4_CACHE=tt_cache QWEN4_PROFILE=fast \
  python -m uvicorn --host 127.0.0.1 --port 20000 tt_qwen4.server.app:app
```

More: [PYTHON.md](PYTHON.md) (Python API), [SERVING.md](SERVING.md) (HTTP server).

## Validation

**v2 accuracy check: FAIL (8 of 12 rows pass).** The check ran on 2026-12-17 on the test PC's p150a, on the model code that this release ships. It compares the p150a with the same model in fp32 on a CPU, with [pass criteria fixed before the measurement](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md). It measures agreement with fp32, not task accuracy.

Rows per profile: `accurate` 4 PASS, 2 FAIL; `fast` 4 PASS, 2 FAIL. Every row of that run is below, FAIL rows first.

`device vs fp32` and `bf16 CPU vs fp32` are the metric of each output against the fp32 output. `d_device` and `e_ref` are the same two values as distances from a perfect match, and `bound` is 1.5 x `e_ref` plus the floor of the metric's type. A row passes when `d_device` is at most `bound`. `gate` and `heldout` are two fixed sets of cases; both are judged by the same rule.

| profile | split | metric | device vs fp32 | bf16 CPU vs fp32 | d_device | e_ref | bound | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `accurate` | gate | `next_token_top1` | 0.75 | 0.875 | 0.25 | 0.125 | 0.1885 | **FAIL** |
| `accurate` | gate | `tf_agreement` | 0.91796875 | 0.9609375 | 0.08203125 | 0.0390625 | 0.05959375 | **FAIL** |
| `fast` | gate | `tf_agreement` | 0.92578125 | 0.9609375 | 0.07421875 | 0.0390625 | 0.05959375 | **FAIL** |
| `fast` | heldout | `next_token_top1` | 0.75 | 0.875 | 0.25 | 0.125 | 0.1885 | **FAIL** |
| `accurate` | gate | `next_token_in_top5` | 1.0 | 1.0 | 0.0 | 0.0 | 0.001 | PASS |
| `accurate` | heldout | `next_token_top1` | 0.875 | 0.875 | 0.125 | 0.125 | 0.1885 | PASS |
| `accurate` | heldout | `next_token_in_top5` | 1.0 | 1.0 | 0.0 | 0.0 | 0.001 | PASS |
| `accurate` | heldout | `tf_agreement` | 0.9521739130434783 | 0.9608695652173913 | 0.047826086956521685 | 0.03913043478260869 | 0.05969565217391304 | PASS |
| `fast` | gate | `next_token_top1` | 0.875 | 0.875 | 0.125 | 0.125 | 0.1885 | PASS |
| `fast` | gate | `next_token_in_top5` | 1.0 | 1.0 | 0.0 | 0.0 | 0.001 | PASS |
| `fast` | heldout | `next_token_in_top5` | 1.0 | 1.0 | 0.0 | 0.0 | 0.001 | PASS |
| `fast` | heldout | `tf_agreement` | 0.9521739130434783 | 0.9608695652173913 | 0.047826086956521685 | 0.03913043478260869 | 0.05969565217391304 | PASS |

The rows are copied as they are from the run's results file (sha256 `97656df23b34b1a1eac8c672a0eaaac12e460a028a5d246bf1192f48faeee721`, code at `fd2316d`, scored 2026-12-17). That file is [`results.json`](packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json) in this release; the commit it names is from the development history, which is not public.

## Limitations

- A general LLM, not a medical model. Research use only.
- Text only: the vision tower and the multi-token-prediction head are in the checkpoint but not run.
- Context capped at 2048 tokens (prompt plus new tokens). The bound comes from reading the model code.
- Greedy decoding only; no sampling, streaming or batching. One request at a time. `tt` is the only backend.
- The first start converts the bf16 checkpoint into a 26 GB ttnn tensor cache before it serves.
- Task accuracy and text quality on the device are not measured.

## Citation

Cite the upstream model as its authors ask on the [Qwen/Qwen4-35B-A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B).

## Model licence and weights

- **Weights are not in this repository and are never redistributed.** The code downloads
  [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) at commit
  `849378c8db0d4537b7c6731738147378729d8920` from Hugging Face the first time it runs.
- **Upstream terms.** Qwen4-35B-A3B is released under the Apache License 2.0
  ([model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)). Your use of the weights is governed by those terms.
- **Download.** The repository is not gated, so no token is required. If you prefer an authenticated download, or
  your network requires one, log in with your own account first:

  ```bash
  # hf comes with the Quickstart install (activate that environment first)
  hf auth login          # your own Hugging Face token
  # downloads into the Hugging Face cache, separate from the Quickstart's weights/qwen4 (do one, not both)
  hf download Qwen/Qwen4-35B-A3B --revision 849378c8db0d4537b7c6731738147378729d8920
  ```

- **Code licence.** The code in this repository is Apache-2.0 ([LICENSE](LICENSE)); third-party attributions are
  in [NOTICE](NOTICE).
- **Data.** The sample prompts and the demo transcript are written for this package, Apache-2.0. See
  [NOTICE](NOTICE).
