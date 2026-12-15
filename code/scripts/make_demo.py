"""Write media/demo.md: a few chat questions answered on the p150 (greedy, accurate profile), with the measured time
to first token and decode rate of each answer.

  python code/scripts/make_demo.py --weights W --cache C --out media/demo.md
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

QUESTIONS = [
    "Explain in two sentences why the sky is blue.",
    "Write a Python function that checks whether a string is a palindrome.",
    "What is 37 multiplied by 43? Answer with the number.",
    "Give three tips for writing clear technical documentation.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from tt_qwen4.api import Qwen4

    lines = ["# Demo transcript", "",
             f"Recorded {time.strftime('%Y-%m-%d')} on one p150a: Qwen4-35B-A3B text decoder, accurate profile, "
             f"greedy decoding, thinking off, at most {a.max_tokens} new tokens. Generated text, not edited.", ""]
    with Qwen4.open(a.weights, a.cache, trace=True, profile="accurate") as llm:
        for q in QUESTIONS:
            r = llm.chat([{"role": "user", "content": q}], a.max_tokens, enable_thinking=False)
            lines += [f"**User:** {q}", "", "**Assistant:**", "", r["text"].strip(), "",
                      f"_{r['prompt_tokens']} prompt tokens, {r['completion_tokens']} new tokens "
                      f"({r['finish_reason']}); time to first token {r['ttft_s']:.2f} s, decode "
                      f"{r['decode_tok_s']:.1f} tokens/s._", ""]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(lines))
    print(a.out)


if __name__ == "__main__":
    main()
