# Python API

> **Release v0.1.** The frozen gates, the fp32 reference outputs (`*.reference.json`) and the goldens are not in
> this release. Commands below that compare with them (the smoke test's reference check, the device
> accuracy tests) need those files.

## Install

`tt` on one p150a is the only backend, so this needs tt-metal. `ttnn`, and the tt-metal `models/` code this package
imports, come from tt-metal's `python_env` at `18b718f8cc9c9f15ecec754e28489d1dc915dd81` (v0.81.0-rc1); this package
declares neither.

You need Linux with the p150a's driver, firmware and hugepages already set up (`tt-smi` shows the card; see
"Prerequisites" in [tt-metal's INSTALLING.md](https://github.com/tenstorrent/tt-metal/blob/18b718f8cc9c9f15ecec754e28489d1dc915dd81/INSTALLING.md)),
and about 140 GB of free disk for the weights (114 GB) and the tensor cache (26 GB). The port was measured on Ubuntu
24.04.5.

Once, build tt-metal at the pinned commit (tt-metal's own source install):

```bash
git clone https://github.com/tenstorrent/tt-metal.git ~/tt-metal
cd ~/tt-metal
git checkout 18b718f8cc9c9f15ecec754e28489d1dc915dd81     # v0.81.0-rc1
git submodule update --init --recursive
sudo ./install_dependencies.sh
./build_metal.sh
./create_venv.sh
```

In every new shell:

```bash
export TT_METAL_HOME=$HOME/tt-metal PYTHONPATH=$HOME/tt-metal
source $TT_METAL_HOME/python_env/bin/activate
```

Then install this package into that environment. It has `uv` but no `pip`:

```bash
git clone https://github.com/1c99/qwen4-35b-a3b-p150 ~/qwen4-35b-a3b-p150
cd ~/qwen4-35b-a3b-p150
uv pip install -e ".[server]"
code/scripts/fetch_samples.sh weights/qwen4     # the pinned checkpoint, about 114 GB
```

Then save the example below as `chat.py` in this folder and run `python chat.py`, or start the HTTP server
(`SERVING.md`). Worker dispatch, which a p150a needs on this tt-metal, is the default here.

## Use

```python
from tt_qwen4.api import Qwen4

with Qwen4.open("weights/qwen4", cache_root="tt_cache", profile="fast") as llm:   # the snapshot and the tensor cache
    r = llm.chat([{"role": "user", "content": "Name three primary colours."}], max_tokens=64, enable_thinking=False)
    print(r["text"], r["ttft_s"], r["decode_tok_s"])
    print(llm.complete("The capital of France is", max_tokens=8)["text"])
```

- `Qwen4.open(weights_dir, cache_root=None, trace=True, profile=None)` opens the p150, loads the 40-layer text
  decoder (9.9 s measured on the test PC with the tensor cache filled and the checkpoint in the
  page cache) and closes the card on exit. The first open converts the bf16 checkpoint into the ttnn tensor cache
  (about 26 GB, 74.0 s measured with a cold page cache), in a subdirectory of `cache_root` named after the
  checkpoint: the commit for a Hugging Face cache snapshot, `local-<hash>` for a plain folder such as `weights/qwen4`.
- `chat(messages, max_tokens=128, enable_thinking=None)` renders the checkpoint's own chat template and decodes
  greedily. `complete(prompt, max_tokens=128)` continues raw text.
- Both return `text`, `prompt_tokens`, `completion_tokens`, `finish_reason` (`stop` or `length`), `ttft_s` and
  `decode_tok_s`.
- The context is capped at 2048 tokens (prompt plus new tokens); a longer request raises `ValueError`.
- Profiles (`tt_qwen4.tt.profiles`, default `fast`): `fast` feeds the prompt as one chunked prefill; `accurate` feeds it token by
  token through the traced decode graph. Decode is the same traced graph in both.

Lower level: `tt_qwen4.runtime.load(weights_dir, mesh, cache_root, trace, profile)` returns a `Generator` with
`prefill`, `step`, `generate` and `teacher_forced`.
