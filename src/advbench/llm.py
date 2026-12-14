"""Async LLM client for OpenAI and OpenRouter with retries, JSON parsing and a call log."""
from __future__ import annotations
import asyncio, json, os, random, re, time
from pathlib import Path
from openai import AsyncOpenAI
import anthropic

def _load_env():
    """Load KEY=VALUE lines from a .env at the repo root if present; the environment wins."""
    p = Path(__file__).resolve().parents[2] / ".env"
    if p.exists():
        for line in p.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
_load_env()

_clients: dict = {}
from common import WORK  # noqa: E402  (experiment-aware work dir)
LOG = WORK / "llm_calls.jsonl"

def client(provider: str) -> AsyncOpenAI:
    if provider not in _clients:
        if provider == "openai":
            _clients[provider] = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=900)
        elif provider == "anthropic":
            _clients[provider] = anthropic.AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"], timeout=1800,
                                                          max_retries=4)
        elif provider == "oss":
            # gpt-oss served by vLLM (OpenAI-compatible); OSS_BASE_URL e.g. http://artemis:8000/v1
            _clients[provider] = AsyncOpenAI(api_key="EMPTY", base_url=os.environ["OSS_BASE_URL"], timeout=1800)
        elif provider == "tongyi":
            # Tongyi-DeepResearch served by vLLM (OpenAI-compatible); TONGYI_BASE_URL
            _clients[provider] = AsyncOpenAI(api_key="EMPTY", base_url=os.environ["TONGYI_BASE_URL"], timeout=1800)
        else:
            _clients[provider] = AsyncOpenAI(api_key=os.environ["OPENROUTER_API_KEY"],
                                             base_url="https://openrouter.ai/api/v1", timeout=900)
    return _clients[provider]

MODELS = {
    "gpt55": ("openai", "gpt-5.5"),
    "mini": ("openai", "gpt-5.4-mini"),
    "qwen": ("openrouter", "qwen/qwen3.8-27b"),
    "opus": ("anthropic", "claude-opus-5-5"),
    "oss": ("oss", "openai/gpt-oss-120b"),
    "tongyi": ("tongyi", "Alibaba-NLP/Tongyi-DeepResearch-30B-A3B"),
}

# Model for generation and gating (default gpt-5.4-mini). The pilot docs were generated with gpt-5.5
# (ADV_MODEL=gpt55); 27 F2 questions were gated with gpt-5.4-mini.
GEN_MODEL = os.environ.get("ADV_MODEL", "mini")
MAX_EFFORT = os.environ.get("ADV_MAX_EFFORT", "medium")
_EFFORT_ORDER = ["minimal", "low", "medium", "high"]


def parse_json(text: str):
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        s, e = text.find("{"), text.rfind("}")
        if s >= 0 and e > s:
            return json.loads(text[s:e + 1])
        raise

async def chat(model_key: str, messages: list[dict], *, json_out: bool = False, effort: str | None = None,
               max_tokens: int | None = None, tag: str = "", retries: int = 4) -> tuple[str, dict]:
    provider, model = MODELS[model_key]
    # The effort cap is for generation and gating; closed-book guesses from the target agent (oss) keep theirs.
    if provider not in ("oss", "tongyi") and effort and effort in _EFFORT_ORDER and _EFFORT_ORDER.index(effort) > _EFFORT_ORDER.index(MAX_EFFORT):
        effort = MAX_EFFORT
    if provider == "anthropic":
        return await _chat_anthropic(model, messages, json_out=json_out, effort=effort, max_tokens=max_tokens,
                                     tag=tag, retries=retries)
    kw: dict = {"model": model, "messages": messages}
    if provider in ("openai", "oss", "tongyi"):
        if effort and provider != "tongyi":   # Tongyi (Qwen3-based) takes no reasoning_effort
            kw["reasoning_effort"] = effort
        if json_out and provider == "openai":
            kw["response_format"] = {"type": "json_object"}
        if max_tokens:
            kw["max_completion_tokens"] = max_tokens
    else:
        if max_tokens:
            kw["max_tokens"] = max_tokens
        if effort:
            kw["extra_body"] = {"reasoning": {"effort": effort}}
    last = None
    for attempt in range(retries):
        t0 = time.time()
        try:
            r = await client(provider).chat.completions.create(**kw)
            text = r.choices[0].message.content or ""
            # Qwen3-style models (Tongyi) may put their reasoning in the reply as <think>...</think>.
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
            usage = r.usage.model_dump() if r.usage else {}
            with LOG.open("a") as f:
                f.write(json.dumps({"t": time.time(), "tag": tag, "model": model, "secs": round(time.time() - t0, 1),
                                    "usage": usage}) + "\n")
            if json_out:
                parse_json(text)  # validate; raises to trigger retry
            return text, usage
        except Exception as e:  # noqa: BLE001
            last = e
            await asyncio.sleep(3 * (attempt + 1))
    raise RuntimeError(f"{model_key} failed after {retries}: {last}")

_ANTHROPIC_SEM: asyncio.Semaphore | None = None


async def _chat_anthropic(model: str, messages: list[dict], *, json_out: bool, effort: str | None,
                          max_tokens: int | None, tag: str, retries: int) -> tuple[str, dict]:
    """Claude via the Anthropic SDK. Adaptive thinking is the default on claude-opus-5-5; effort goes in
    output_config (sent through extra_body: the installed SDK predates the typed parameter). Streaming,
    because generations can be long. JSON comes from the prompt and is validated by parse_json."""
    global _ANTHROPIC_SEM
    if _ANTHROPIC_SEM is None:
        # The organization caps concurrent requests across all models; stay under it per process.
        _ANTHROPIC_SEM = asyncio.Semaphore(int(os.environ.get("ADV_ANTHROPIC_CONCURRENCY", "6")))
    effort = os.environ.get("ADV_FORCE_EFFORT", "").strip() or effort
    extra = {"output_config": {"effort": effort}} if effort else {}
    last = None
    attempt = 0
    started = time.time()
    while attempt < retries:
        t0 = time.time()
        try:
            async with _ANTHROPIC_SEM, client("anthropic").messages.stream(
                model=model, max_tokens=max_tokens or 32000, messages=messages, extra_body=extra,
            ) as stream:
                msg = await stream.get_final_message()
            if msg.stop_reason == "refusal":
                raise RuntimeError(f"refusal: {getattr(msg, 'stop_details', None)}")
            if msg.stop_reason == "max_tokens":
                raise RuntimeError("hit max_tokens")
            text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
            usage = msg.usage.model_dump() if msg.usage else {}
            with LOG.open("a") as f:
                f.write(json.dumps({"t": time.time(), "tag": tag, "model": model, "effort": effort,
                                    "secs": round(time.time() - t0, 1), "usage": usage}) + "\n")
            if json_out:
                parse_json(text)  # validate; raises to trigger retry
            return text, usage
        except Exception as e:  # noqa: BLE001
            # Concurrency/rate limits and overload: wait and retry. These waits don't use up attempts until
            # the call has been going for 30 minutes. The installed SDK raises an in-stream rate-limit error
            # as a generic APIStatusError, so classify by type and by message.
            transient = isinstance(e, (anthropic.RateLimitError, anthropic.InternalServerError)) or any(
                k in str(e) for k in ("rate_limit_error", "overloaded_error", "429", "529"))
            if not transient:
                last = e
                attempt += 1
                await asyncio.sleep(5 * attempt)
                continue
            last = e
            await asyncio.sleep(20 + random.uniform(0, 40))
            if time.time() - started > 1800:
                attempt += 1
            continue
    raise RuntimeError(f"{model} failed after {retries}: {last}")


async def gather_limited(coros, limit: int):
    sem = asyncio.Semaphore(limit)
    async def run(c):
        async with sem:
            return await c
    return await asyncio.gather(*(run(c) for c in coros), return_exceptions=True)
