import pytest
from fastapi.testclient import TestClient

from tt_qwen4.server.app import create_app


class FakeModel:
    def __init__(self):
        self.calls = []

    def _r(self, text):
        return {"text": text, "prompt_tokens": 5, "completion_tokens": 3, "finish_reason": "stop", "ttft_s": 0.4,
                "decode_tok_s": 10.0}

    def complete(self, prompt, mt):
        self.calls.append(("complete", prompt, mt))
        return self._r("Paris")

    def chat(self, msgs, mt, think):
        self.calls.append(("chat", msgs, mt, think))
        if msgs[-1]["content"] == "too long":
            raise ValueError("prompt exceeds the 2048 token context")
        return self._r("red, green, blue")


@pytest.fixture
def client_and_model():
    fake = FakeModel()
    with TestClient(create_app(lambda cfg, stack: fake)) as c:
        yield c, fake


def test_health_and_models(client_and_model):
    c, _ = client_and_model
    assert c.get("/health").json()["status"] == "ok"
    assert c.get("/v1/models").json()["data"][0]["id"] == "qwen4-35b-a3b-p150"


def test_completion_shape(client_and_model):
    c, fake = client_and_model
    r = c.post("/v1/completions", json={"prompt": "The capital of France is", "max_tokens": 4})
    assert r.status_code == 200
    j = r.json()
    assert j["choices"][0]["text"] == "Paris" and j["usage"]["total_tokens"] == 8
    assert fake.calls[-1] == ("complete", "The capital of France is", 4)


def test_chat_text_parts_and_thinking_flag(client_and_model):
    c, fake = client_and_model
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "Name "}, {"type": "text", "text": "colours"}]}],
            "chat_template_kwargs": {"enable_thinking": False}}
    j = c.post("/v1/chat/completions", json=body).json()
    assert j["choices"][0]["message"]["content"] == "red, green, blue"
    assert fake.calls[-1] == ("chat", [{"role": "user", "content": "Name colours"}], 128, False)


@pytest.mark.parametrize("body", [
    {"prompt": "x", "temperature": 0.7},
    {"prompt": "x", "stream": True},
    {"prompt": "x", "max_tokens": 0},
    {"prompt": "x", "max_tokens": True},
    {"prompt": ""},
    {"prompt": "x", "top_p": 0.9},
])
def test_completion_rejects(client_and_model, body):
    c, fake = client_and_model
    assert c.post("/v1/completions", json=body).status_code == 400
    assert not fake.calls


@pytest.mark.parametrize("msgs", [
    [],
    [{"role": "tool", "content": "x"}],
    [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:"}}]}],
    [{"role": "user", "content": 3}],
])
def test_chat_rejects(client_and_model, msgs):
    c, _ = client_and_model
    assert c.post("/v1/chat/completions", json={"messages": msgs}).status_code == 400


def test_model_value_error_is_a_400(client_and_model):
    c, _ = client_and_model
    r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "too long"}]})
    assert r.status_code == 400 and "context" in r.json()["detail"]


def test_failed_start_reports_503():
    def boom(cfg, stack):
        raise RuntimeError("no device")

    with TestClient(create_app(boom)) as c:
        r = c.get("/health")
        assert r.status_code == 503 and "no device" in r.json()["detail"]
        assert c.post("/v1/completions", json={"prompt": "x"}).status_code == 503


def test_config_rejects_unknown_backend_and_reads_profile():
    from tt_qwen4.server.app import config_from_env

    assert config_from_env({"QWEN4_PROFILE": "fast"})["profile"] == "fast"
    with pytest.raises(ValueError):
        config_from_env({"QWEN4_BACKEND": "cpu"})


def test_profiles_resolve():
    from tt_qwen4.tt.profiles import resolve

    assert resolve(None) == "fast" and resolve("accurate") == "accurate"
    with pytest.raises(ValueError):
        resolve("turbo")


def test_mesh_shape_parsing_and_one_card_only():
    from tt_qwen4.server.app import config_from_env, parse_mesh_shape

    assert parse_mesh_shape(None) == parse_mesh_shape("1x1") == parse_mesh_shape("(1, 1)") == (1, 1)
    with pytest.raises(ValueError):
        config_from_env({"TT_MESH_SHAPE": "1x4"})
    with pytest.raises(ValueError):
        parse_mesh_shape("four")


def test_revision_env_precedence():
    from tt_qwen4.server.app import config_from_env

    assert config_from_env({"TT_WEIGHTS_REVISION": "a", "TT_MODEL_WEIGHTS_REVISION": "b"})["revision"] == "b"
    assert config_from_env({})["revision"] is None

