"""One multimodal call -> reply text, for every provider, plus stored records and tolerant JSON parsing.

    provider     key (environment)                  default model         --model examples
    anthropic    ANTHROPIC_API_KEY                  claude-sonnet-5-5     claude-haiku-5-5, claude-fable-5-2
    gemini       GEMINI_API_KEY (or Vertex AI)      gemini-3.8-flash      gemini-4-argon
    openai       OPENAI_API_KEY                     gpt-6.1-terra         gpt-6-luna
    openrouter   OPENROUTER_API_KEY                 google/gemini-3.8-flash   qwen/qwen3.8-27b
    local        none (RADCONTOUR_API_KEY if needed) the server's first model  any vision model your server runs

The provider follows from the model name (``claude-*``, ``gemini-*`` / ``gemma-*``, ``gpt-*`` / ``o<digit>*``, a slug with
``/`` = OpenRouter), or is set explicitly. ``local`` is any OpenAI-compatible server on your own machine or network
(vLLM, SGLang, Ollama, LM Studio, llama.cpp, TGI): the scan never leaves it.

A call is (prompt text, [(caption, PIL image), ...]); captions are sent as text right before their image, the prompt
last. Every call is stored as a JSON record keyed by a hash of exactly what was sent (``Recorder``), so a finished run
can be replayed with no model and no key.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

EFFORTS = ("low", "medium", "high", "xhigh", "max")
PROVIDERS = ("anthropic", "gemini", "openai", "openrouter", "local")

KEY_VARS = {
    "anthropic": ("ANTHROPIC_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openai": ("OPENAI_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
    "local": ("RADCONTOUR_API_KEY",),
}
DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-5-5",
    "gemini": "gemini-3.8-flash",
    "openai": "gpt-6.1-terra",
    "openrouter": "google/gemini-3.8-flash",
    "local": "",
}
# Order in which providers are tried when no model is given: the first one with a key set wins.
AUTO_ORDER = ("anthropic", "gemini", "openai", "openrouter")
BASE_URLS = {"openai": "https://api.openai.com/v1", "openrouter": "https://openrouter.ai/api/v1"}
LOCAL_URL = "http://localhost:8000/v1"

# How a model writes coordinates: "pixel" (pixels of the image it was shown) or "grid" (normalized 0-1000, boxes as
# box_2d = [ymin, xmin, ymax, xmax]). Measured with ``radcontour calibrate`` on synthetic shapes; a model not listed
# follows its name (gemini / gemma -> grid, everything else -> pixel). Override with --coords or RADCONTOUR_COORDS.
COORDS = {
    "qwen3.5-397b-a17b": "grid", "qwen3.5-9b": "grid", "glm-4.6v": "grid", "muse-glimmer-30b": "grid",
    "qwen3-vl": "grid", "qwen3.8-27b": "pixel", "glm-5.3-flash": "pixel",
}


def load_dotenv_if_present() -> None:
    """Read a .env file from the working directory (or its parents) when python-dotenv is installed."""
    try:
        from dotenv import find_dotenv, load_dotenv
    except ImportError:
        return
    path = find_dotenv(usecwd=True)
    if path:
        load_dotenv(path, override=False)


def api_key(provider: str) -> str | None:
    for var in KEY_VARS.get(provider, ()):
        if os.environ.get(var):
            return os.environ[var]
    return None


def has_credentials(provider: str) -> bool:
    if provider == "gemini" and os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in ("1", "true", "yes"):
        return True
    return bool(api_key(provider))


def infer_provider(model: str) -> str:
    m = model.strip().lower()
    if "/" in m:
        return "openrouter"
    if m.startswith("claude"):
        return "anthropic"
    if m.startswith(("gemini", "gemma")):
        return "gemini"
    if m.startswith("gpt") or re.match(r"^o\d", m):
        return "openai"
    raise ValueError(f"cannot tell the provider of model {model!r}: pass --provider "
                     f"({', '.join(PROVIDERS)}) or --base-url for a local server")


def coord_convention(model: str) -> str:
    env = os.environ.get("RADCONTOUR_COORDS", "").lower()
    if env in ("grid", "pixel"):
        return env
    leaf = model.lower().rsplit("/", 1)[-1]
    for key, conv in COORDS.items():
        if leaf.startswith(key):
            return conv
    return "grid" if leaf.startswith(("gemini", "gemma")) else "pixel"


def local_models(base_url: str, key: str | None = None, timeout: float = 10.0) -> list:
    import httpx
    r = httpx.get(f"{base_url.rstrip('/')}/models", headers={"Authorization": f"Bearer {key or 'EMPTY'}"},
                  timeout=timeout)
    r.raise_for_status()
    return [m.get("id") for m in r.json().get("data", []) if m.get("id")]


@dataclass
class Reply:
    text: str
    stop_reason: str | None = None          # "end_turn", "max_tokens", "refusal", ...
    usage: dict = field(default_factory=dict)


@dataclass
class Backend:
    """Which provider a model is called through, with which key, and how its coordinates are read."""
    model: str | None = None
    provider: str = "auto"                  # auto | anthropic | gemini | openai | openrouter | local
    base_url: str | None = None             # OpenAI-compatible providers; a base URL alone means "local"
    coords: str = "auto"                    # auto | pixel | grid
    max_tokens: int | None = None           # output limit per call, thinking included (default 32000; local 16000)
    send_effort: str = "auto"               # OpenAI-compatible: auto | yes | no (many local servers reject the field)
    api_key: str | None = None              # overrides the provider's environment variable
    timeout: float = 900.0

    def __post_init__(self):
        load_dotenv_if_present()
        if self.provider == "auto":
            if self.base_url:
                self.provider = "local"
            elif self.model:
                self.provider = infer_provider(self.model)
            else:
                found = [p for p in AUTO_ORDER if has_credentials(p)]
                if not found:
                    raise RuntimeError(
                        "no model provider is configured. Set one API key (ANTHROPIC_API_KEY, GEMINI_API_KEY, "
                        "OPENAI_API_KEY or OPENROUTER_API_KEY; a .env file works), or point --base-url at a local "
                        "OpenAI-compatible server. To try the bundled examples without any key: "
                        "radcontour example chest_ct --offline")
                self.provider = found[0]
        if self.provider not in PROVIDERS:
            raise ValueError(f"unknown provider {self.provider!r}; choose from {PROVIDERS}")
        if self.provider == "local":
            self.base_url = (self.base_url or os.environ.get("RADCONTOUR_BASE_URL") or LOCAL_URL).rstrip("/")
        elif self.provider in BASE_URLS:
            self.base_url = (self.base_url or BASE_URLS[self.provider]).rstrip("/")
        self.api_key = self.api_key or api_key(self.provider)
        if not self.model:
            self.model = DEFAULT_MODELS[self.provider]
            if self.provider == "local":
                try:
                    self.model = local_models(self.base_url, self.api_key)[0]
                except Exception as e:
                    raise RuntimeError(f"no --model given and the local server at {self.base_url} did not list its "
                                       f"models ({e}); is it running?") from e
        if self.coords == "auto":
            self.coords = coord_convention(self.model)
        if self.max_tokens is None:
            self.max_tokens = 16000 if self.provider == "local" else 32000

    @property
    def grid(self) -> bool:
        return self.coords == "grid"

    @property
    def kind(self) -> str:                  # name used by earlier versions
        return self.provider

    def describe(self) -> str:
        where = f" at {self.base_url}" if self.provider in ("local", "openrouter") else ""
        return f"{self.model} via {self.provider}{where}, coordinates: {self.coords}"

    def fallback_efforts(self, effort: str | None, upstream: str | None) -> list:
        """Efforts to try for a contour call whose reply runs out of output tokens (thinking included)."""
        if not effort:
            return [upstream]
        down = ["high", upstream] if self.provider in ("anthropic", "openai") else ["medium", "low"]
        return list(dict.fromkeys([effort] + down))


# --------------------------------------------------------------------------- #
# Calls                                                                        #
# --------------------------------------------------------------------------- #
_slots = threading.BoundedSemaphore(int(os.environ.get("RADCONTOUR_MAX_CONCURRENT", "8")))
_clients: dict = {}
_lock = threading.Lock()


def png_bytes(img: Image.Image) -> bytes:
    if img.mode not in ("L", "RGB", "RGBA"):
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _anthropic(be: Backend, prompt: str, images: list, effort: str | None, max_tokens: int) -> Reply:
    import anthropic
    key = ("anthropic", be.api_key)
    with _lock:
        if key not in _clients:
            _clients[key] = anthropic.Anthropic(api_key=be.api_key, max_retries=6) if be.api_key \
                else anthropic.Anthropic(max_retries=6)
    content = []
    for cap, img in images:
        if cap:
            content.append({"type": "text", "text": cap})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                    "data": base64.standard_b64encode(png_bytes(img)).decode()}})
    content.append({"type": "text", "text": prompt})
    kw = {"model": be.model, "max_tokens": int(max_tokens), "messages": [{"role": "user", "content": content}]}
    if effort:
        kw["output_config"] = {"effort": effort}       # Claude 5.x: adaptive thinking, effort low .. max
    client = _clients[key].with_options(timeout=be.timeout)
    for attempt in range(3):                           # a stream dropped mid-way is restarted
        try:
            with client.messages.stream(**kw) as s:
                msg = s.get_final_message()
            break
        except anthropic.APIConnectionError as e:
            if attempt == 2:
                raise RuntimeError(f"connection error: {e}") from e
            time.sleep(2.0 * (attempt + 1))
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    u = msg.usage
    return Reply(text, msg.stop_reason, {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens})


def _gemini(be: Backend, prompt: str, images: list, effort: str | None, max_tokens: int) -> Reply:
    from google import genai
    from google.genai import types
    key = ("gemini", be.api_key)
    with _lock:
        if key not in _clients:   # an API key, or the Vertex AI variables + application default credentials
            opts = types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=6))
            _clients[key] = genai.Client(api_key=be.api_key, http_options=opts) if be.api_key \
                else genai.Client(http_options=opts)
    parts = []
    for cap, img in images:
        if cap:
            parts.append(types.Part.from_text(text=cap))
        parts.append(types.Part.from_bytes(data=png_bytes(img), mime_type="image/png"))
    parts.append(types.Part.from_text(text=prompt))
    cfg = {"max_output_tokens": max(int(max_tokens), 65536),       # thinking counts toward the limit
           "http_options": types.HttpOptions(timeout=int(max(be.timeout, 1500) * 1000))}
    m = be.model.lower()
    if effort and not m.startswith("gemma"):
        if m.startswith("gemini-2."):
            cfg["thinking_config"] = types.ThinkingConfig(
                thinking_budget={"low": 1024, "medium": 8192}.get(effort, -1))
        else:
            cfg["thinking_config"] = types.ThinkingConfig(
                thinking_level={"low": "LOW", "medium": "MEDIUM"}.get(effort, "HIGH"))
    resp = _clients[key].models.generate_content(model=be.model, contents=[types.Content(role="user", parts=parts)],
                                                 config=types.GenerateContentConfig(**cfg))
    cand = (resp.candidates or [None])[0]
    if cand is None:
        return Reply("", "refusal")
    reason = getattr(cand.finish_reason, "name", str(cand.finish_reason))
    stop = {"STOP": "end_turn", "MAX_TOKENS": "max_tokens"}.get(reason, "refusal" if reason in (
        "SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "IMAGE_SAFETY", "RECITATION") else reason.lower())
    text = "".join(p.text for p in ((cand.content.parts if cand.content else None) or []) if p.text and not p.thought)
    um = resp.usage_metadata
    return Reply(text, stop, {"input_tokens": getattr(um, "prompt_token_count", 0) or 0,
                              "output_tokens": (getattr(um, "candidates_token_count", 0) or 0)
                              + (getattr(um, "thoughts_token_count", 0) or 0)})


def openai_body(be: Backend, prompt: str, images: list, effort: str | None, max_tokens: int) -> dict:
    """The chat-completions request of one call (OpenAI, OpenRouter or a local server)."""
    parts = []
    for cap, img in images:
        if cap:
            parts.append({"type": "text", "text": cap})
        parts.append({"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + base64.standard_b64encode(png_bytes(img)).decode(), "detail": "high"}})
    parts.append({"type": "text", "text": prompt})
    body = {"model": be.model, "messages": [{"role": "user", "content": parts}]}
    body["max_completion_tokens" if be.provider == "openai" else "max_tokens"] = int(max_tokens)
    send = be.send_effort == "yes" or (be.send_effort == "auto" and be.provider in ("openai", "openrouter"))
    if effort and send:
        if be.provider == "openrouter":
            body["reasoning"] = {"effort": {"xhigh": "high", "max": "high"}.get(effort, effort)}
        else:
            body["reasoning_effort"] = {"max": "xhigh"}.get(effort, effort)
    return body


def _openai_compatible(be: Backend, prompt: str, images: list, effort: str | None, max_tokens: int) -> Reply:
    import httpx
    body = openai_body(be, prompt, images, effort, max_tokens)
    headers = {"Authorization": f"Bearer {be.api_key or 'EMPTY'}"}
    err = None
    for attempt in range(8):
        try:
            r = httpx.post(f"{be.base_url}/chat/completions", json=body, headers=headers, timeout=be.timeout)
            if r.status_code in (400, 401, 402, 403, 404, 413, 422):
                raise RuntimeError(f"HTTP {r.status_code} from {be.base_url}: {r.text[:400]}")
            if r.status_code == 200:
                data = r.json()
                if data.get("choices"):
                    break
                err = f"no choices: {str(data)[:200]}"
            else:
                err = f"HTTP {r.status_code}: {r.text[:200]}"
        except (httpx.TransportError, json.JSONDecodeError) as e:
            err = f"transport: {e}"
        if attempt == 7:
            raise RuntimeError(f"request to {be.base_url} failed after 8 attempts: {err}")
        time.sleep(min(120.0, 4.0 * 2 ** attempt) * (0.5 + random.random()))
    ch = data["choices"][0]
    text = (ch.get("message") or {}).get("content") or ""
    text = re.sub(r"(?s)<think>.*?</think>", "", text).strip()    # some open models leave their reasoning inline
    fin = ch.get("finish_reason") or ""
    u = data.get("usage") or {}
    return Reply(text, {"stop": "end_turn", "length": "max_tokens", "content_filter": "refusal"}.get(fin, fin or None),
                 {"input_tokens": u.get("prompt_tokens", 0) or 0, "output_tokens": u.get("completion_tokens", 0) or 0})


def call(be: Backend, prompt: str, images: list, effort: str | None = None, max_tokens: int | None = None) -> Reply:
    """One multimodal call. Raises RuntimeError on an empty reply or a refusal (the caller may retry)."""
    fn = {"anthropic": _anthropic, "gemini": _gemini}.get(be.provider, _openai_compatible)
    with _slots:
        reply = fn(be, prompt, images, effort, max_tokens or be.max_tokens)
    if reply.stop_reason == "refusal":
        raise RuntimeError("model refused")
    if not reply.text.strip():
        raise RuntimeError(f"empty reply (stop_reason={reply.stop_reason}, e.g. max_tokens spent on thinking)")
    return reply


# --------------------------------------------------------------------------- #
# Records: every call is stored as JSON and replayed when its inputs match     #
# --------------------------------------------------------------------------- #
class Recorder:
    """Stores each call's reply under out_dir/records/<name>.json with a signature of (model, coordinates, effort,
    prompt, image pixels). A record whose signature matches is reused instead of calling the model, so a finished
    run replays exactly, with no network access and no API key, and an interrupted run resumes where it stopped."""

    def __init__(self, root: Path, be: Backend, offline: bool = False, log=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.be = be
        self.offline = offline
        self.log = log
        self.calls = 0
        self.reused = 0
        self.usage = {"input_tokens": 0, "output_tokens": 0}
        self._lock = threading.Lock()

    def signature(self, prompt: str, images: list, effort: str | None) -> str:
        h = hashlib.sha256(json.dumps([self.be.model, self.be.coords, effort, prompt]).encode())
        for cap, img in images:
            h.update((cap or "").encode())
            h.update(f"{img.mode}{img.size}".encode())
            h.update(img.tobytes())
        return h.hexdigest()[:20]

    def ask(self, name: str, prompt: str, images: list, effort: str | None, max_tokens: int | None = None,
            efforts: list | None = None, accept=None) -> dict:
        """-> {"reply", "stop_reason", "effort_used"}. *efforts*: fallback chain tried in order when a call fails for
        lack of output tokens or *accept(reply)* is False; the signature is that of the first effort."""
        path = self.root / f"{name}.json"
        sig = self.signature(prompt, images, effort)
        if path.exists():
            rec = json.loads(path.read_text())
            if rec.get("signature") == sig:
                with self._lock:
                    self.reused += 1
                return rec
        if self.offline:
            raise RuntimeError(f"offline mode: no stored reply matches {path.name} (the inputs differ from the "
                               "recorded run, or it was recorded with another model)")
        chain = efforts or [effort]
        t0 = time.time()
        for i, eff in enumerate(chain):
            try:
                rep = call(self.be, prompt, images, eff, max_tokens)
            except RuntimeError as e:
                if "max_tokens" in str(e) and i < len(chain) - 1:
                    continue
                raise
            if accept is None or accept(rep) or i == len(chain) - 1:
                break
        rec = {"signature": sig, "model": self.be.model, "effort_used": eff, "stop_reason": rep.stop_reason,
               "usage": rep.usage, "seconds": round(time.time() - t0, 1), "n_images": len(images), "reply": rep.text}
        tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(rec, indent=1))
        tmp.replace(path)
        with self._lock:
            self.calls += 1
            for k in self.usage:
                self.usage[k] += int(rep.usage.get(k) or 0)
        if self.log:
            self.log(f"  call {name}: {len(images)} images, {rep.usage.get('output_tokens', 0)} output tokens, "
                     f"{rec['seconds']} s")
        return rec


# --------------------------------------------------------------------------- #
# Tolerant JSON parsing                                                        #
# --------------------------------------------------------------------------- #
def parse_json(text: str) -> dict:
    """The JSON object in a reply (code fences and surrounding prose allowed); {} when none can be read."""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.DOTALL)
    for cand in ([m.group(1)] if m else []) + [t, t[t.find("{"):t.rfind("}") + 1] if "{" in t else ""]:
        try:
            d = json.loads(cand)
            if isinstance(d, dict):
                return d
        except (json.JSONDecodeError, TypeError):
            pass
    return {}


def json_objects(text: str) -> list:
    """Every complete top-level-or-nested JSON object in *text*, innermost first; used to salvage replies that were
    cut off or mis-nested (the entries that arrived complete are kept)."""
    out, stack, in_str, esc = [], [], False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            stack.append(i)
        elif ch == "}" and stack:
            start = stack.pop()
            try:
                out.append(json.loads(text[start:i + 1]))
            except json.JSONDecodeError:
                pass
    return out


# --------------------------------------------------------------------------- #
# Coordinate conventions                                                       #
# --------------------------------------------------------------------------- #
GRID = 1000.0
BOX_KEYS = ("box_2d", "bbox_2d", "box", "bbox", "box2d")


def box_entry(entry) -> list | None:
    if not isinstance(entry, dict):
        return None
    for k in BOX_KEYS:
        v = entry.get(k)
        if isinstance(v, (list, tuple)) and len(v) >= 4:
            try:
                return [float(x) for x in v[:4]]
            except (TypeError, ValueError):
                return None
    return None


def boxes_to_pixels(boxes: list, sizes: list, grid: bool) -> list:
    """Reply boxes -> pixel [x1, y1, x2, y2]. Grid replies are box_2d [ymin, xmin, ymax, xmax] on 0-1000; they are
    rescaled only if no value exceeds 1000 (otherwise the model answered in pixels and is only reordered)."""
    if not grid:
        return [list(b) for b in boxes]
    rescale = all(abs(v) <= GRID for b in boxes for v in b)
    out = []
    for (a, b, c, d), (W, H) in zip(boxes, sizes):
        sx, sy = (W / GRID, H / GRID) if rescale else (1.0, 1.0)
        out.append([b * sx, a * sy, d * sx, c * sy])
    return out


def loops_to_pixels(loops_per_view: list, sizes: list, grid: bool) -> list:
    """Points are [x, y] on every backend; grid replies are rescaled all-or-nothing across the reply."""
    if not grid or not all(abs(v) <= GRID for loops in loops_per_view for lp in loops for p in lp["points"] for v in p):
        return loops_per_view
    return [[{**lp, "points": [[p[0] * W / GRID, p[1] * H / GRID] for p in lp["points"]]} for lp in loops]
            for loops, (W, H) in zip(loops_per_view, sizes)]
