"""Token sequences for the reference goldens.

gate split (seqs.json): seq0 is a ~120-token passage (layer gates: prefill plus decode positions), seqs 1.. are the
raw-text sample prompts (next-token and greedy agreement).
held-out split (seqs_heldout.json, with --heldout): seq0 is the same passage, seqs 1.. are chat questions rendered
with the checkpoint's own chat template (thinking off)."""

import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

PASSAGE = (
    "The lighthouse stood at the end of a long stone pier, its white tower streaked with rust where the sea spray "
    "had worked at the paint for decades. Every evening the keeper climbed the spiral stairs, wound the clockwork "
    "that turned the great lens, and lit the lamp before the sun touched the water. Ships that passed in the night "
    "counted the flashes to know which harbour they were near, because each lighthouse along the coast had its own "
    "rhythm: three short flashes, a pause, then one long sweep of light across the waves."
)


def main(weights, out, split="gate"):
    tok = Tokenizer.from_file(str(Path(weights) / "tokenizer-compat" / "tokenizer.json"))
    samples = Path(__file__).resolve().parents[1] / "samples"
    if split == "gate":
        texts = json.loads((samples / "prompts.json").read_text())
    else:
        from ..api import _template

        tpl = _template((Path(weights) / "tokenizer-compat" / "chat_template.jinja").read_text())
        texts = [tpl.render(messages=[{"role": "user", "content": q}], add_generation_prompt=True,
                            enable_thinking=False, tools=None)
                 for q in json.loads((samples / "heldout_chat.json").read_text())]
    seqs = [tok.encode(PASSAGE).ids] + [tok.encode(p, add_special_tokens=False).ids for p in texts]
    Path(out).write_text(json.dumps(seqs))
    print([len(s) for s in seqs])


if __name__ == "__main__":
    main(*sys.argv[1:4])
