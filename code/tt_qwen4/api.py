"""Python API: text in, greedy text out, on one p150.

    from tt_qwen4.api import Qwen4
    with Qwen4.open("<weights dir>", cache_root="<ttnn tensor cache dir>") as llm:
        print(llm.chat([{"role": "user", "content": "Name three primary colours."}], max_tokens=64)["text"])

The prompt format is the checkpoint's own `tokenizer-compat/chat_template.jinja`, rendered with jinja2, and the
tokenizer is the checkpoint's `tokenizer-compat/tokenizer.json`; neither ships with this package.
"""

import contextlib
import json
from pathlib import Path

MAX_NEW_TOKENS = 1024
DEFAULT_REPO = "Qwen/Qwen4-35B-A3B"
DEFAULT_REVISION = "849378c8db0d4537b7c6731738147378729d8920"
ALLOW_PATTERNS = ["config.json", "generation_config.json", "model-*.safetensors", "model.safetensors.index.json",
                  "tokenizer-compat/*"]


def resolve_weights(weights_dir=None, revision=None):
    """A local snapshot directory: the given one, else the pinned revision from the Hugging Face cache (downloading
    the allow-listed files, about 114 GB, if they are not there)."""
    if weights_dir:
        return Path(weights_dir)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(DEFAULT_REPO, revision=revision or DEFAULT_REVISION, allow_patterns=ALLOW_PATTERNS))


class Qwen4:
    def __init__(self, generator, weights_dir):
        from tokenizers import Tokenizer

        self.gen = generator
        d = Path(weights_dir) / "tokenizer-compat"
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.template = _template((d / "chat_template.jinja").read_text())
        from .tt.model import MAX_CONTEXT

        self.max_context = MAX_CONTEXT

    @classmethod
    @contextlib.contextmanager
    def open(cls, weights_dir, cache_root=None, trace=True, profile=None, trace_region_size=512 * 1024 * 1024):
        from . import runtime
        from .tt.device import open_p150

        with open_p150(trace_region_size=trace_region_size if trace else 0) as mesh:
            llm = cls(runtime.load(weights_dir, mesh, cache_root, trace=trace, profile=profile), weights_dir)
            try:
                yield llm
            finally:
                if llm.gen.tracer is not None:
                    llm.gen.tracer.release()

    def render(self, messages, enable_thinking=None):
        return self.template.render(messages=messages, add_generation_prompt=True, enable_thinking=enable_thinking,
                                    tools=None)

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def complete(self, prompt, max_tokens=128):
        return self._generate(self.encode(prompt), max_tokens)

    def chat(self, messages, max_tokens=128, enable_thinking=None):
        return self._generate(self.encode(self.render(messages, enable_thinking)), max_tokens)

    def _generate(self, ids, max_tokens):
        if not 1 <= max_tokens <= MAX_NEW_TOKENS:
            raise ValueError(f"max_tokens must be in [1, {MAX_NEW_TOKENS}]")
        if len(ids) + max_tokens > self.max_context:
            raise ValueError(f"prompt ({len(ids)} tokens) + max_tokens ({max_tokens}) exceeds the {self.max_context}"
                             " token context of this port")
        g = self.gen.generate(ids, max_tokens)
        out = [t for t in g.tokens if t not in self.gen.stop_ids]
        return {"text": self.tok.decode(out, skip_special_tokens=True), "prompt_tokens": len(ids),
                "completion_tokens": len(g.tokens), "finish_reason": g.stop, "ttft_s": g.ttft_s,
                "decode_tok_s": g.decode_tok_s}


def _template(src):
    import jinja2
    from jinja2 import nodes
    from jinja2.ext import Extension

    class Generation(Extension):
        """HF chat templates mark assistant spans with {% generation %} ... {% endgeneration %}; render the body."""

        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

        def _body(self, caller):
            return caller()

    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True,
                             extensions=["jinja2.ext.loopcontrols", Generation])
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **kw)

    def raise_exception(msg):
        raise ValueError(msg)

    env.globals["raise_exception"] = raise_exception
    return env.from_string(src)
