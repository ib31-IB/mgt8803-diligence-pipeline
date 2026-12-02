"""One place that decides which LLM the pipeline calls, and makes structured-output calls.

Provider, picked from environment variables (first match wins):
  LLM_BASE_URL + LLM_API_KEY   any OpenAI-compatible API (Cohere, Groq, ...)
  GEMINI_API_KEY               Google Gemini, free tier          (default model below)
  OPENAI_API_KEY               OpenAI
Override the model with LLM_MODEL.

parse(system, user, schema) sends one Chat Completions request whose answer must match
a Pydantic schema (JSON-schema structured output), and returns (parsed object, model).
Rate-limit (429) and server errors are retried with waits, which free tiers need.

Check the setup:  python llm.py
"""

import os
import random
import sys
import threading
import time

import openai

PROVIDERS = {
    # Free-tier Flash models are often "high demand" (503); Flash-Lite is the fallback.
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "key_env": "GEMINI_API_KEY", "model": "gemini-3.8-flash",
               "fallbacks": ["gemini-3.5-flash-lite"], "workers": 2},
    "openai": {"base_url": None, "key_env": "OPENAI_API_KEY", "model": "gpt-5.5",
               "fallbacks": [], "workers": 8},
}

MAX_RETRIES = 6
BUSY_SKIP_SECONDS = 15 * 60          # how long to skip a model after it reports overload
_busy_until = {}                      # model -> time it may be tried again
MIN_SECONDS_BETWEEN_CALLS = float(os.environ.get("LLM_MIN_INTERVAL", "0"))


def _config():
    if os.environ.get("LLM_BASE_URL"):
        return {"name": "custom", "base_url": os.environ["LLM_BASE_URL"],
                "api_key": os.environ.get("LLM_API_KEY", ""),
                "model": os.environ.get("LLM_MODEL", ""), "fallbacks": [],
                "workers": int(os.environ.get("LLM_WORKERS", 2))}
    for name, p in PROVIDERS.items():
        if os.environ.get(p["key_env"]):
            model = os.environ.get("LLM_MODEL", p["model"])
            return {"name": name, "base_url": p["base_url"], "api_key": os.environ[p["key_env"]],
                    "model": model, "fallbacks": [m for m in p["fallbacks"] if m != model],
                    "workers": int(os.environ.get("LLM_WORKERS", p["workers"]))}
    return None


CONFIG = _config()
MODEL = CONFIG["model"] if CONFIG else None
WORKERS = CONFIG["workers"] if CONFIG else 1
_client = None
_lock = threading.Lock()
_last_call = [0.0]


def require():
    """Exit with setup instructions if no provider is configured."""
    if not CONFIG or not CONFIG["model"]:
        sys.exit("No LLM configured. Set GEMINI_API_KEY (free: aistudio.google.com) or "
                 "OPENAI_API_KEY in your shell, e.g.  export GEMINI_API_KEY=...")


def describe():
    return f"{CONFIG['name']} / {CONFIG['model']}" if CONFIG else "no LLM configured"


def client():
    global _client
    require()
    if _client is None:
        _client = openai.OpenAI(base_url=CONFIG["base_url"], api_key=CONFIG["api_key"],
                                max_retries=0, timeout=300)
    return _client


def _pace():
    """Optional spacing between calls (LLM_MIN_INTERVAL seconds) for strict per-minute limits."""
    if MIN_SECONDS_BETWEEN_CALLS <= 0:
        return
    with _lock:
        wait = _last_call[0] + MIN_SECONDS_BETWEEN_CALLS - time.time()
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()


def _call(model, system, user, schema, max_tokens):
    _pace()
    return client().chat.completions.parse(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format=schema,
        max_completion_tokens=max_tokens,
    )


def parse(system, user, schema, max_tokens=16000):
    """One structured-output request. Returns (parsed Pydantic object, model name).

    A busy model (503) is skipped for the next fallback right away; rate limits (429),
    other server errors and network errors are retried with growing waits.
    """
    models = [m for m in [CONFIG["model"]] + CONFIG.get("fallbacks", [])
              if time.time() >= _busy_until.get(m, 0)] or [CONFIG["model"]]
    completion = None
    for attempt in range(MAX_RETRIES + 1):
        error = None
        for model in models:
            try:
                completion = _call(model, system, user, schema, max_tokens)
                break                                 # success
            except openai.InternalServerError as e:
                error = e
                if getattr(e, "status_code", None) != 503:
                    break                             # other server error: wait, retry
                # 503 = model overloaded: skip it for a while (failed calls still count
                # against free-tier rate limits) and try the next model right away
                if model != models[-1]:
                    _busy_until[model] = time.time() + BUSY_SKIP_SECONDS
            except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError) as e:
                error = e
                break                                 # wait, then retry
        if completion is not None:
            break
        if attempt == MAX_RETRIES:
            raise RuntimeError(f"gave up after {MAX_RETRIES} retries: {error}") from error
        wait = min(90, 5 * 2 ** attempt) + random.uniform(0, 3)
        print(f"    ({type(error).__name__}; retrying in {wait:.0f}s)", flush=True)
        time.sleep(wait)
    choice = completion.choices[0]
    if choice.finish_reason == "length":
        raise RuntimeError("the response was cut off (max tokens)")
    if getattr(choice.message, "refusal", None):
        raise RuntimeError(f"the model refused: {choice.message.refusal}")
    if choice.message.parsed is None:
        raise RuntimeError("the model did not return valid JSON for the schema")
    return choice.message.parsed, completion.model or CONFIG["model"]


if __name__ == "__main__":
    from pydantic import BaseModel

    class Check(BaseModel):
        answer: str
        number: int

    require()
    print("Provider:", describe())
    parsed, model = parse("Reply in the requested JSON format.",
                          "What is the capital of France, and 6 times 7?", Check)
    print("OK:", parsed, "| model:", model)
