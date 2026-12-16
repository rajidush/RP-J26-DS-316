"""
Tests for the in-process runtime (ticket pp2-validation/16, ADR 0011): llama-cpp-python runs the GGUFs inside
Component 3's process, behind the same model call as LM Studio, with the grammar the controller checks.
Every test fakes llama-cpp-python, except the one live test, which needs it installed and the GGUF present.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component3_socratic_educator.src import config, model_client  # noqa: E402
from component3_socratic_educator.src import in_process_runtime as ipr  # noqa: E402
from component3_socratic_educator.src.grammar_decoder import (  # noqa: E402
    _GRAMMAR, _QUESTION, INQUIRE_LINE, INQUIRE_SCHEMA, INTERCEPT_OPENERS, INTERCEPT_SCHEMA,
    GrammarConstrainedGenerator, inquire_prompt, inquire_violation)
from component3_socratic_educator.src.schemas import RiskCategory  # noqa: E402

INQUIRE_FORMAT = {"type": "json_schema", "json_schema": {"name": "inquire_line", "strict": True,
                                                         "schema": INQUIRE_SCHEMA}}


class FakeLlama:
    """Stands in for llama_cpp.Llama: records how it was made and called, answers a fixed text."""
    made = []

    def __init__(self, **kwargs):
        self.kwargs, self.calls = kwargs, []
        FakeLlama.made.append(self)

    def create_chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        return {"choices": [{"message": {"content": '{"line": "What happened just before?"}'}}]}


@pytest.fixture
def gguf_dir(tmp_path, monkeypatch):
    """A models folder holding every configured GGUF (empty files), searched first."""
    for rel in config.GGUF_FILES.values():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b"")
    monkeypatch.setenv("C3_GGUF_DIR", str(tmp_path))
    FakeLlama.made = []
    return tmp_path


def runtime():
    return ipr.InProcessRuntime(loader=FakeLlama, grammar_from_schema=lambda schema: ("grammar", json.dumps(schema)))


# ---------------------------------------------------------------- the backend switch
def test_lm_studio_stays_the_default_backend(monkeypatch):
    monkeypatch.delenv("C3_MODEL_BACKEND", raising=False)
    assert config.model_backend() == "lmstudio"


def test_the_in_process_backend_takes_the_same_call_as_lm_studio(monkeypatch):
    seen = {}

    class Runtime:
        def chat(self, prompt, model, max_tokens, temperature, response_format):
            seen.update(prompt=prompt, model=model, max_tokens=max_tokens, temperature=temperature,
                        response_format=response_format)
            return "text", 0.1

    monkeypatch.setenv("C3_MODEL_BACKEND", "in_process")
    monkeypatch.setattr(ipr, "RUNTIME", Runtime())
    monkeypatch.setattr(model_client.urllib.request, "urlopen", lambda *a, **k: pytest.fail("LM Studio was called"))
    assert model_client.call_local_model("Hi", max_tokens=7, temperature=0, response_format=INQUIRE_FORMAT,
                                         model="gemma3-1b-it-base") == ("text", 0.1)
    assert seen == {"prompt": "Hi", "model": "gemma3-1b-it-base", "max_tokens": 7, "temperature": 0,
                    "response_format": INQUIRE_FORMAT}


def test_the_lm_studio_backend_never_loads_a_model_in_process(monkeypatch):
    monkeypatch.setenv("C3_MODEL_BACKEND", "lmstudio")
    monkeypatch.setattr(ipr, "RUNTIME", None)   # any use of it would fail

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "hello"}}]}).encode()

    monkeypatch.setattr(model_client.urllib.request, "urlopen", lambda *a, **k: Response())
    assert model_client.call_local_model("Hi")[0] == "hello"


def test_an_unknown_backend_is_refused(monkeypatch):
    monkeypatch.setenv("C3_MODEL_BACKEND", "ollama")
    with pytest.raises(ValueError, match="lmstudio, in_process"):
        config.model_backend()


# ---------------------------------------------------------------- loading the GGUFs
def test_each_model_loads_once_with_the_configured_settings_and_its_load_time_is_kept(gguf_dir):
    rt = runtime()
    for _ in range(3):
        rt.chat("Hi", "gemma3-1b-it-base", 20, 0, None)
    rt.chat("Hi", "gemma3-1b-inquire-adapted", 20, 0, None)
    assert len(FakeLlama.made) == 2
    made = FakeLlama.made[0].kwargs
    assert made["model_path"] == str(gguf_dir / config.GGUF_FILES["gemma3-1b-it-base"])
    assert made["n_ctx"] == config.IN_PROCESS_CONTEXT and made["n_gpu_layers"] == config.IN_PROCESS_GPU_LAYERS
    assert set(rt.load_seconds) == {"gemma3-1b-it-base", "gemma3-1b-inquire-adapted"}


def test_every_inquire_arm_and_the_intercept_model_has_a_gguf():
    assert {config.LOCAL_MODEL_ID, *config.INQUIRE_MODEL_IDS.values()} <= set(config.GGUF_FILES)


def test_the_gguf_folders_are_searched_in_order(tmp_path, monkeypatch):
    first, second = tmp_path / "a", tmp_path / "b"
    rel = config.GGUF_FILES["gemma3-1b-it-base"]
    (second / rel).parent.mkdir(parents=True)
    (second / rel).write_bytes(b"")
    monkeypatch.setattr(config, "gguf_dirs", lambda: [first, second])
    assert ipr.gguf_path("gemma3-1b-it-base") == second / rel
    (first / rel).parent.mkdir(parents=True)
    (first / rel).write_bytes(b"")
    assert ipr.gguf_path("gemma3-1b-it-base") == first / rel


@pytest.mark.parametrize("problem", ["no gguf", "unknown model", "no llama_cpp", "load fails"])
def test_a_missing_or_failing_model_is_unavailable(problem, tmp_path, monkeypatch):
    monkeypatch.setenv("C3_GGUF_DIR", str(tmp_path))
    monkeypatch.setattr(config, "gguf_dirs", lambda: [tmp_path])
    model = "not-a-model" if problem == "unknown model" else "gemma3-1b-it-base"
    if problem in ("no llama_cpp", "load fails"):
        rel = config.GGUF_FILES[model]
        (tmp_path / rel).parent.mkdir(parents=True)
        (tmp_path / rel).write_bytes(b"")

    def loader(**kwargs):
        if problem == "no llama_cpp":
            raise ImportError("No module named 'llama_cpp'")
        raise ValueError("Failed to load model from file")

    rt = ipr.InProcessRuntime(loader=loader, grammar_from_schema=lambda s: s)
    with pytest.raises(ipr.ModelUnavailable):
        rt.chat("Hi", model, 20, 0, None)


def test_a_missing_gguf_gives_the_same_fallback_as_an_unreachable_server(tmp_path, monkeypatch):
    """Spec story 62: the same fallback lines and reasons as an unreachable LM Studio."""
    monkeypatch.setattr(config, "gguf_dirs", lambda: [tmp_path])   # no GGUF anywhere
    in_process = ipr.InProcessRuntime(loader=FakeLlama, grammar_from_schema=lambda s: s)

    def missing(prompt, **kwargs):
        return in_process.chat(prompt, kwargs.get("model") or config.LOCAL_MODEL_ID, kwargs.get("max_tokens", 60),
                               kwargs.get("temperature"), kwargs.get("response_format"))

    def unreachable(prompt, **kwargs):
        raise ConnectionRefusedError("LM Studio is not running")

    for arm in ("control", "adapted"):
        lines = [GrammarConstrainedGenerator(model_call=call, inquire_arm=arm).generate_with_source(
            "INQUIRE", RiskCategory.VIOLENCE, move="clarify", age_band="11-13", easier=False,
            child_reply="idk", previous_line="What happened?") for call in (missing, unreachable)]
        assert lines[0] == lines[1] and lines[0].reason == "model_unreachable"
    intercept = [GrammarConstrainedGenerator(model_call=call).generate_with_source("INTERCEPT", RiskCategory.VIOLENCE)
                 for call in (missing, unreachable)]
    assert intercept[0] == intercept[1] and intercept[0].source == "fallback"


# ---------------------------------------------------------------- one grammar definition
def test_decoding_is_held_to_the_schema_the_caller_sends(gguf_dir):
    built = []
    rt = ipr.InProcessRuntime(loader=FakeLlama, grammar_from_schema=lambda schema: built.append(schema) or "g")
    text, _ = rt.chat(inquire_prompt("clarify", "11-13", False, "What happened?", "idk"), "gemma3-1b-it-base",
                      100, 0, INQUIRE_FORMAT)
    assert built == [INQUIRE_SCHEMA] and FakeLlama.made[0].calls[0]["grammar"] == "g"
    assert FakeLlama.made[0].calls[0]["max_tokens"] == 100 and FakeLlama.made[0].calls[0]["temperature"] == 0
    assert text == '{"line": "What happened just before?"}'
    rt.chat("again", "gemma3-1b-it-base", 100, 0, INQUIRE_FORMAT)
    assert len(built) == 1   # a grammar is built once per schema


def test_no_response_format_means_no_grammar(gguf_dir):
    rt = runtime()
    rt.chat("Say hello.", "gemma3-1b-it-base", 8, None, None)
    call = FakeLlama.made[0].calls[0]
    assert "grammar" not in call and "temperature" not in call   # None leaves the runtime's default, as LM Studio


def test_the_grammars_decoding_enforces_are_built_from_the_strings_the_controller_checks():
    """One definition (spec): the schema pattern and the controller's regex are the same text."""
    assert INQUIRE_SCHEMA["properties"]["line"]["pattern"] == f"^{INQUIRE_LINE}$" == _GRAMMAR["INQUIRE"].pattern
    assert INTERCEPT_SCHEMA["properties"]["opener"]["enum"] == list(INTERCEPT_OPENERS)
    assert INTERCEPT_SCHEMA["properties"]["question"]["pattern"] == f"^{_QUESTION}$"
    assert _GRAMMAR["INTERCEPT"].pattern.endswith(f" {_QUESTION}$")


@pytest.mark.parametrize("schema", [INQUIRE_SCHEMA, INTERCEPT_SCHEMA], ids=["inquire", "intercept"])
def test_the_converted_grammar_has_only_escapes_llama_cpp_can_parse(schema):
    """8 Dec 2026: a backslash-dot in the INQUIRE pattern became an invalid GBNF escape, and sampling crashed."""
    llama_cpp = pytest.importorskip("llama_cpp")
    import re
    gbnf = llama_cpp.LlamaGrammar.from_json_schema(json.dumps(schema), verbose=False)._grammar
    literals = re.findall(r'"((?:[^"\\]|\\.)*)"', gbnf)
    bad = [e for lit in literals for e in re.findall(r"\\(.)", lit) if e not in 'nrt"\\x[]u']
    assert not bad, bad


def test_the_inquire_pattern_writes_the_full_stop_in_a_class():
    assert "\\." not in INQUIRE_LINE and "[.]" in INQUIRE_LINE


@pytest.mark.parametrize("fmt", [{"type": "json_schema", "json_schema": {"schema": {"type": "object"}}},
                                 {"type": "json_object", "schema": {"type": "object"}}])
def test_both_response_format_spellings_give_the_schema(fmt):
    assert ipr.schema_of(fmt) == {"type": "object"}


def test_an_unknown_response_format_is_refused():
    with pytest.raises(ValueError):
        ipr.schema_of({"type": "text"})


# ---------------------------------------------------------------- live: a real in-process call (skipped by default)
@pytest.mark.live_model
@pytest.mark.in_process
def test_real_in_process_lines_always_match_the_controller_grammar():
    rt = ipr.InProcessRuntime()
    for child in ("idk", "I was playing a game", "leave it"):
        raw, _ = rt.chat(inquire_prompt("clarify", "11-13", False, "What happened?", child), "gemma3-1b-it-base",
                         100, 0, INQUIRE_FORMAT)
        line = json.loads(raw)["line"]
        assert _GRAMMAR["INQUIRE"].match(line), line
        assert inquire_violation(line, "clarify", child) in (None, "unstated_emotion", "option_question",
                                                             "leading_tag_question", "third_person",
                                                             "alert_language", "category_named",
                                                             "invites_description", "forbidden_word")
