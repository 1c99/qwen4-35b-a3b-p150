# Scripts

Device scripts need ttnn (tt-metal 18b718f8) and the card; run them under the card lock. Reference scripts need
the separate reference environment (`tt_qwen4/reference/REF_ENV.md`).

| script | runs on | does |
| --- | --- | --- |
| `layer_gates.py` | p150 | every decoder layer teacher-forced against the fp32 reference: prefill plus decode steps; `--control` runs a negative control |
| `model_eval.py` | p150 | full model: chained layer PCC, next token, greedy generations per profile and split |
| `precision_probe.py` | p150 | next-token top-1 and logits PCC per precision knob set (`tt_qwen4/tt/precision.py`), one model load |
| `trace_check.py` | p150 | traced decode against eager decode, logits bit for bit, and their speed |
| `bench.py` | p150 | speed rows: decode step (traced, eager) and time to first token by prompt length |
| `softplus_probe.py` | p150 | ttnn.softplus against torch, the layer-0 DeltaNet decay inputs and the decay rates exp(A_log) |
| `profile_summary.py` | p150 | top-level ttnn op count of one decode step per layer kind |
| `served_speed.sh` | p150 | starts the server, times warm chat requests |
| `make_demo.py` | p150 | writes `media/demo.md` |
| `make_sample_refs.py` | host | writes `samples/*.reference.json` from the reference runs |
| `container_smoke.sh` | host | smoke test of a running server or container |
| `fetch_samples.sh` | host | downloads the pinned checkpoint files |

Gate evaluation: `python -m tt_qwen4.gates layers <result.json>`, `model <eval.json> <score.json>`, `control <result.json>`.
