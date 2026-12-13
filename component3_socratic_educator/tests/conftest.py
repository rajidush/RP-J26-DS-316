"""
Keeps the unit tests deterministic since 5 Oct, when INTERCEPT started calling
the live model (src/model_client.py). By default every test runs with the model
call blocked, so GrammarConstrainedGenerator.generate() takes its template
fallback whether or not LM Studio happens to be running.

Tests that really want the live model are marked `@pytest.mark.live_model`;
they skip when LM Studio is not reachable.
"""
import sys
import urllib.request
from pathlib import Path

import pytest

# Repo root on sys.path so `component3_socratic_educator.*` imports work no
# matter which folder pytest is launched from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component3_socratic_educator.src.model_client import LM_STUDIO_URL


def pytest_configure(config):
    config.addinivalue_line("markers", "live_model: needs LM Studio running on 127.0.0.1:1234")
    config.addinivalue_line("markers", "in_process: with live_model, needs llama-cpp-python and the GGUF instead "
                                       "of LM Studio (ticket 16)")


def _lm_studio_up() -> bool:
    try:
        urllib.request.urlopen(LM_STUDIO_URL.split("/v1/")[0] + "/v1/models", timeout=2)
        return True
    except OSError:
        return False


def _in_process_ready() -> bool:
    try:
        import llama_cpp  # noqa: F401
        from component3_socratic_educator.src.in_process_runtime import gguf_path
        gguf_path("gemma3-1b-it-base")
        return True
    except Exception:
        return False


@pytest.fixture(autouse=True)
def _block_live_model(request, monkeypatch):
    if request.node.get_closest_marker("live_model"):
        if request.node.get_closest_marker("in_process"):
            if not _in_process_ready():
                pytest.skip("llama-cpp-python or the GGUF is not available")
            return
        if not _lm_studio_up():
            pytest.skip("LM Studio not reachable on 127.0.0.1:1234")
        return

    def _offline(*_a, **_k):
        raise ConnectionError("live model blocked in unit tests (mark the test live_model to allow it)")

    # The decoder is imported under two names: component3_socratic_educator.src.*
    # by most tests, src.* by the dataset test. Patch whichever are loaded.
    for name, module in list(sys.modules.items()):
        if name.endswith("src.grammar_decoder"):
            monkeypatch.setattr(module, "call_local_model", _offline)
