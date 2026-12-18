"""Shared helpers for the gfx906 test scripts: Ollama HTTP API, rates, prompts.

Standard library only. All scripts take the server as --url.
"""

import json
import time
import urllib.request

DEFAULT_URL = "http://localhost:11434"
# Fixed sampling so that runs are comparable and repeatable
SAMPLING = {"temperature": 0, "seed": 42}
GIB = 2**30

_FILLER = (
    "The harbour town kept a ledger of every ship that entered the bay. "
    "Each entry named the vessel, its cargo, the master and the weather on arrival. "
    "Clerks copied the ledger twice a year and sent one copy inland by road. "
    "Over the decades the entries grew longer, because the port added new duties. "
    "Storms, repairs and quarrels over berths all found their way onto the pages. "
)


def call(url, path, body=None, timeout=1800):
    """One JSON request; GET without a body, POST with one."""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def stream_generate(url, body, timeout=1800):
    """POST /api/generate with streaming. Returns the final object of the
    stream plus "text" (the whole answer) and "ttft_s" (seconds until the
    first piece of text). Closing the connection early stops the server."""
    data = json.dumps(body | {"stream": True}).encode()
    req = urllib.request.Request(
        url + "/api/generate", data, {"Content-Type": "application/json"})
    start = time.monotonic()
    parts, first, last = [], None, {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for line in resp:
            if not line.strip():
                continue
            last = json.loads(line)
            if "error" in last:
                raise RuntimeError(last["error"])
            if last.get("response"):
                if first is None:
                    first = time.monotonic() - start
                parts.append(last["response"])
    if not last.get("done"):
        raise RuntimeError("stream ended without a final object")
    return last | {"text": "".join(parts), "ttft_s": first}


def rates(r):
    """Token rates from the counters of a finished request."""
    def tps(count, duration):
        if not r.get(duration) or r.get(count) is None:
            return None
        return round(r[count] / (r[duration] / 1e9), 1)

    ttft = r.get("ttft_s")
    return {
        "load_s": round(r.get("load_duration", 0) / 1e9, 1),
        "prompt_tok": r.get("prompt_eval_count"),
        "prompt_tps": tps("prompt_eval_count", "prompt_eval_duration"),
        "gen_tok": r.get("eval_count"),
        "gen_tps": tps("eval_count", "eval_duration"),
        "ttft_s": None if ttft is None else round(ttft, 2),
    }


def load_model(url, model, num_ctx, fetch=call):
    """Loads the model with this context size (an empty generate request)."""
    fetch(url, "/api/generate", {"model": model, "options": {"num_ctx": num_ctx}})


def require_full_gpu(url, model, fetch=call):
    """The loaded model must sit entirely in VRAM. A model that is partly on
    the CPU would distort every measurement and take system RAM."""
    for m in fetch(url, "/api/ps").get("models", []):
        if model in (m.get("name"), m.get("model")):
            size, vram = m.get("size", 0), m.get("size_vram", 0)
            if size <= 0 or vram != size:
                raise RuntimeError(
                    f"{model} is not fully on the GPU: {vram / GIB:.1f} of "
                    f"{size / GIB:.1f} GiB in VRAM")
            return {"size_gib": round(size / GIB, 1), "vram_gib": round(vram / GIB, 1)}
    raise RuntimeError(f"{model} is not loaded")


def filler_prompt(tokens):
    """Fixed English prose of about this many tokens (4 characters per token)."""
    chars = tokens * 4
    return (_FILLER * (chars // len(_FILLER) + 1))[:chars]
