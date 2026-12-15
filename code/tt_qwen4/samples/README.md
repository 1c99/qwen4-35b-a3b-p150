# Samples

> **Release v0.1.** The `*.reference.json` files described here are not in this release; they ship with the
> accuracy results in v0.2.


- `prompts.json`: the gate split, 8 raw-text prompts written for this package.
- `heldout_chat.json`: the held-out split, 8 chat questions written for this package, rendered at run time with
  the checkpoint's own chat template (thinking off). The template is not shipped here.
- `<split>_<n>.reference.json`: per prompt, the token ids, the fp32 CPU reference's top-5 next tokens, a
  continuation (the device's greedy tokens from the run the gates were frozen from), and the fp32 reference's argmax after
  every prefix of prompt + continuation. The reference is the official transformers Qwen4 decoder layers, run one
  layer at a time in fp32 on the CPU (`tt_qwen4.reference.stream_ref`). `test_e2e_device.py` reads these files.

All files here are Apache-2.0, like the port code.
