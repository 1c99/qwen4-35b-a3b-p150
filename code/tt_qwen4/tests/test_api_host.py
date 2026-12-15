from tt_qwen4.api import _template

TEMPLATE = (
    "{%- for m in messages -%}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor -%}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}"
)


def test_template_renders_generation_prompt_and_thinking_switch():
    t = _template(TEMPLATE)
    msgs = [{"role": "user", "content": "hi"}]
    on = t.render(messages=msgs, add_generation_prompt=True, enable_thinking=None, tools=None)
    off = t.render(messages=msgs, add_generation_prompt=True, enable_thinking=False, tools=None)
    assert on.endswith("<|im_start|>assistant\n") and off.endswith("</think>\n\n")


def test_generation_tag_renders_its_body():
    t = _template("{% for m in messages %}{% generation %}[{{ m.content }}]{% endgeneration %}{% endfor %}")
    assert t.render(messages=[{"content": "a"}, {"content": "b"}]) == "[a][b]"
