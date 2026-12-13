
# model_client.py -- standalone test that the local SLM responds from code.
# Used by grammar_decoder.py for INTERCEPT; `response_format` carries the
# JSON schema that LM Studio enforces while generating (ADR 0004).

import time
import urllib.request
import json

from . import config

# 127.0.0.1, not "localhost": on Windows "localhost" resolves to ::1 first, LM Studio
# listens on IPv4 only, and the refused IPv6 connect cost ~2 s per call (13 Oct).
LM_STUDIO_URL = "http://127.0.0.1:1234/v1/chat/completions"

def call_local_model(prompt: str, timeout: float = 30.0, response_format: dict | None = None,
                     max_tokens: int = 60, temperature: float | None = None,
                     model: str | None = None) -> tuple[str, float]:
    # `model` names the GGUF/served model; INTERCEPT and the judge use config.LOCAL_MODEL_ID.
    # config.model_backend() picks LM Studio's server or the in-process runtime (ticket 16, ADR 0011);
    # both take this call and return (text, seconds), and both raise when no model can answer.
    if config.model_backend() == "in_process":
        from . import in_process_runtime   # loads llama-cpp-python only when this backend is chosen
        return in_process_runtime.RUNTIME.chat(prompt, model or config.LOCAL_MODEL_ID, max_tokens, temperature,
                                               response_format)
    payload = {
        "model": model or config.LOCAL_MODEL_ID,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }
    if temperature is not None:          # None leaves the server's default
        payload["temperature"] = temperature
    if response_format is not None:
        payload["response_format"] = response_format
    req = urllib.request.Request(
        LM_STUDIO_URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.time()
    # Without a timeout a stalled server hangs the whole FSM session; on timeout
    # the caller (grammar_decoder.generate) falls back to the template pool.
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read())
    elapsed = time.time() - start
    return data["choices"][0]["message"]["content"], elapsed

if __name__ == "__main__":
    text, seconds = call_local_model("Say hello in one short sentence.")
    print(f"Response ({seconds:.2f}s): {text}")