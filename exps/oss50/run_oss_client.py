"""Run BrowseComp-Plus's search_agent/oss_client.py unchanged, with two shims.

1. Dense-retrieval imports. searcher/searchers/__init__.py imports the FAISS searcher at module level,
   which needs torch, faiss and tevatron. These runs use only BM25, so that one module is stubbed.

2. Unparsed harmony output. vLLM 0.34's Responses API returns a gpt-oss turn as raw text when its
   harmony parser can't finish ("Harmony parser ended in a non-terminal state"). gpt-oss often writes
   tool calls without the `<|constrain|>json<|message|>` header, e.g.
       <|start|>assistant<|channel|>commentary to=functions.local_knowledge_base_retrieval{"user_query": "..."}<|call|>
   oss_client.py treats any text output as the final answer, so the run ends after that turn. The
   shim wraps client.responses.create:
     - a raw call with a function name and valid JSON arguments becomes a normal function_call item;
       oss_client then runs it (or returns its usual error for an unknown tool name);
     - a raw fragment with no usable call (e.g. "<|start|>assistant", "analysis to=") raises, so
       oss_client's own loop re-sends the same request (one iteration used).
   Every recovery is appended to $OSS_RECOVERY_LOG (JSONL) so its frequency can be reported.

  python run_oss_client.py <BrowseComp-Plus root> [oss_client.py args...]
"""
import json
import os
import re
import runpy
import sys
import threading
import time
import types
import uuid

bcp = sys.argv.pop(1)
sys.path[:0] = [bcp, f"{bcp}/search_agent"]


class _Unavailable:
    def __init__(self, *a, **k):
        raise RuntimeError("dense searchers are stubbed out in this environment (BM25 only)")


stub = types.ModuleType("searcher.searchers.faiss_searcher")
stub.FaissSearcher = stub.ReasonIrSearcher = _Unavailable
sys.modules["searcher.searchers.faiss_searcher"] = stub

# ---- BM25 parameters --------------------------------------------------------------------------
# BrowseComp-Plus's BM25Searcher never calls set_bm25, so it runs at Pyserini's defaults (k1=0.9,
# b=0.4). With OSS_BM25_K1 and OSS_BM25_B set, every searcher it creates uses those instead.
if os.environ.get("OSS_BM25_K1") and os.environ.get("OSS_BM25_B"):
    import searcher.searchers.bm25_searcher as _bm25  # noqa: E402

    _k1, _b = float(os.environ["OSS_BM25_K1"]), float(os.environ["OSS_BM25_B"])
    _orig_init = _bm25.BM25Searcher.__init__

    def _init(self, args, *a, **k):
        _orig_init(self, args, *a, **k)
        self.searcher.set_bm25(k1=_k1, b=_b)
        print(f"[run_oss_client] BM25 k1={_k1} b={_b}", file=sys.stderr, flush=True)

    _bm25.BM25Searcher.__init__ = _init

# ---- which client ------------------------------------------------------------------------------
# CLIENT_SCRIPT picks the BrowseComp-Plus client (default oss_client.py; e.g. tongyi_client.py). The
# dense-import stub and BM25 parameters apply to every client; the harmony recovery only to oss_client.
CLIENT = os.environ.get("CLIENT_SCRIPT", "oss_client.py")

# ---- harmony recovery -------------------------------------------------------------------------
import openai.resources.responses as _resp  # noqa: E402

RAW_CALL = re.compile(
    r"to=functions\.([A-Za-z0-9_\-]+)\s*(?:<\|constrain\|>\s*json\s*)?(?:<\|message\|>)?\s*(\{.*\})\s*(?:<\|call\|>)?\s*$",
    re.S,
)
_LOG = os.environ.get("OSS_RECOVERY_LOG")
_lock = threading.Lock()


def _log(kind: str, text: str, name: str | None = None) -> None:
    if not _LOG:
        return
    with _lock, open(_LOG, "a") as f:
        f.write(json.dumps({"t": time.time(), "kind": kind, "name": name, "raw": text[:500]}) + "\n")


def _is_raw_harmony(text: str) -> bool:
    return "<|channel|>" in text or text.lstrip().startswith("<|start|>") or "<|call|>" in text


class _Patched:
    """Stands in for the Response object: oss_client only calls model_dump(mode=...)."""

    def __init__(self, d: dict):
        self._d = d

    def model_dump(self, *a, **k):
        return self._d


_orig_create = _resp.Responses.create


def _create(self, *args, **kwargs):
    response = _orig_create(self, *args, **kwargs)
    d = response.model_dump(mode="python")
    out = d.get("output") or []
    changed = False
    for i, item in enumerate(out):
        if item.get("type") != "message":
            continue
        text = "".join(c.get("text", "") for c in item.get("content") or [] if isinstance(c, dict))
        if not _is_raw_harmony(text):
            continue
        m = RAW_CALL.search(text)
        args_ok = False
        if m:
            try:
                json.loads(m.group(2))
                args_ok = True
            except json.JSONDecodeError:
                pass
        if m and args_ok:
            out[i] = {"type": "function_call", "id": f"fc_{uuid.uuid4().hex[:16]}",
                      "call_id": f"call_{uuid.uuid4().hex[:16]}", "name": m.group(1),
                      "arguments": m.group(2), "status": "completed"}
            changed = True
            _log("recovered_call", text, m.group(1))
        else:
            _log("resample_fragment", text)
            raise RuntimeError("unparsed harmony fragment from vLLM; resampling this turn")
    return _Patched(d) if changed else response


if CLIENT == "oss_client.py":
    _resp.Responses.create = _create
# -----------------------------------------------------------------------------------------------

sys.argv[0] = f"{bcp}/search_agent/{CLIENT}"
runpy.run_path(sys.argv[0], run_name="__main__")
