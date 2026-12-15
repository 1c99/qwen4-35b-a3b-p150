# Python API

> **Release v0.1.** The frozen gates, the fp32 reference outputs (`*.reference.json`) and the goldens are not in
> this release; they ship with the accuracy results in v0.2. Commands below that compare with them (the smoke
> test's reference check, the device accuracy tests) need those files.


```python
from tt_qwen4.api import Qwen4

with Qwen4.open("<snapshot of Qwen/Qwen4-35B-A3B>", cache_root="<ttnn tensor cache dir>", profile="accurate") as llm:
    r = llm.chat([{"role": "user", "content": "Name three primary colours."}], max_tokens=64, enable_thinking=False)
    print(r["text"], r["ttft_s"], r["decode_tok_s"])
    print(llm.complete("The capital of France is", max_tokens=8)["text"])
```

- `Qwen4.open(weights_dir, cache_root=None, trace=True, profile=None)` opens the p150, loads the 40-layer text
  decoder (9.9 s measured on the WAVEFIVE test PC with the tensor cache filled and the checkpoint in the
  page cache) and closes the card on exit. The first open converts the bf16 checkpoint into the ttnn tensor cache
  (about 26 GB, 74.0 s measured with a cold page cache), in a subdirectory of `cache_root` named after the
  checkpoint revision.
- `chat(messages, max_tokens=128, enable_thinking=None)` renders the checkpoint's own chat template and decodes
  greedily. `complete(prompt, max_tokens=128)` continues raw text.
- Both return `text`, `prompt_tokens`, `completion_tokens`, `finish_reason` (`stop` or `length`), `ttft_s` and
  `decode_tok_s`.
- The context is capped at 2048 tokens (prompt plus new tokens); a longer request raises `ValueError`.
- Profiles (`tt_qwen4.tt.profiles`, default `fast`): `fast` feeds the prompt as one chunked prefill; `accurate` feeds it token by
  token through the traced decode graph. Decode is the same traced graph in both.

Lower level: `tt_qwen4.runtime.load(weights_dir, mesh, cache_root, trace, profile)` returns a `Generator` with
`prefill`, `step`, `generate` and `teacher_forced`.
