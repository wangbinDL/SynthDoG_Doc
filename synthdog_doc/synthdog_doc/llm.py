"""Minimal LLM gateway client (OpenAI-chat and Anthropic-native protocols, text + images).

Keys are read from ~/.config/modelproxy/keys/<name>.env (MP_KEY / MODELPROXY_API_KEY) and never printed.
"""
import base64
import io
import json
import mimetypes
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

MP_DIR = Path(os.environ.get("CCG_CONFIG_DIR", str(Path.home() / ".config/modelproxy")))
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class TerminalResponseError(RuntimeError):
    """A completed model outcome must not become a service retry."""


REFUSAL_STOPS = {'refusal', 'content_filter', 'safety', 'blocked', 'blocklist',
                 'prohibited_content', 'image_safety', 'recitation'}


def _finish(text, stop, seen, model, usage):
    if str(stop).lower() in REFUSAL_STOPS:
        raise TerminalResponseError(f'model refused stop={stop}')
    if not text.strip():
        raise TerminalResponseError(f'empty response stop={stop}')
    return text, {'model': seen or model, 'stop': stop, 'usage': usage}


def _read_env(path, names):
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[7:].strip()
            for n in names:
                if line.startswith(n + "="):
                    return line.split("=", 1)[1].strip().strip("\"'")
    except OSError:
        pass
    return None


def key_and_base(name="main"):
    if name.startswith(("http://", "https://")):        # self-hosted OpenAI-compatible server (vLLM), no auth
        return os.environ.get("SDD_LOCAL_KEY", "EMPTY"), name.rstrip("/")
    p = MP_DIR / "keys" / f"{name}.env"
    k = _read_env(p, ["MP_KEY", "MODELPROXY_API_KEY", "ANTHROPIC_API_KEY"])
    b = _read_env(p, ["MP_BASE"]) or "https://mp.z01.normandyfunc.com"
    if not k:
        raise RuntimeError(f"no key in {p}")
    return k, b.rstrip("/")


def _image_payload(path, max_side=None, max_bytes=None):
    data = Path(path).read_bytes()
    info = {'source_bytes': len(data), 'transformed': False}
    if max_side is not None or max_bytes is not None:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as source:
            info['source_size'] = list(source.size)
            too_large = (max_side is not None and max(source.size) > max_side)
            too_heavy = (max_bytes is not None and len(data) > max_bytes)
            if too_large or too_heavy:
                converted = source.convert('RGB')
                if too_large:
                    converted.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                for quality in (95, 90, 85, 80, 70):
                    buffer = io.BytesIO()
                    converted.save(buffer, format='JPEG', quality=quality, subsampling=0)
                    data = buffer.getvalue()
                    if max_bytes is None or len(data) <= max_bytes:
                        break
                if max_bytes is not None and len(data) > max_bytes:
                    raise ValueError('image cannot fit the API byte limit without further resizing')
                info.update(transformed=True, sent_size=list(converted.size), jpeg_quality=quality)
    # sniff the format from the bytes: file names are not reliable (and the Claude API rejects a wrong media_type)
    if data[:3] == b"\xff\xd8\xff":
        mt = "image/jpeg"
    elif data[:8] == b"\x89PNG\r\n\x1a\n":
        mt = "image/png"
    elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        mt = "image/webp"
    elif data[:6] in (b"GIF87a", b"GIF89a"):
        mt = "image/gif"
    else:
        mt = mimetypes.guess_type(str(path))[0] or "image/png"
    info.update(sent_bytes=len(data), media_type=mt)
    return mt, base64.b64encode(data).decode(), info


def _img_b64(path, max_side=None):
    mt, b64, _ = _image_payload(path, max_side=max_side)
    return mt, b64


def _sse(resp):
    buf = []
    for raw in resp:
        line = raw.decode("utf-8", "replace").rstrip("\n").rstrip("\r")
        if line.startswith("data:"):
            buf.append(line[5:].strip())
        elif line == "" and buf:
            yield "\n".join(buf)
            buf = []
    if buf:
        yield "\n".join(buf)


def is_gemini(model):
    return model.startswith("gemini")


def _gemini(base, k, model, prompt, images, system, max_tokens, effort, timeout, temperature):
    """Google-native generateContent through the gateway (the protocol that accepts images for Gemini)."""
    parts = [{"text": prompt}]
    for p in images:
        mt, b64 = _img_b64(p)
        parts.append({"inline_data": {"mime_type": mt, "data": b64}})
    cfg = {"maxOutputTokens": max_tokens}
    if effort:
        cfg["thinkingConfig"] = {"thinkingLevel": "HIGH" if effort in ("high", "xhigh", "max") else effort.upper()}
    elif temperature is not None:
        cfg["temperature"] = temperature
    body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": cfg}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    req = urllib.request.Request(f"{base}/gemini/v1beta/models/{model}:streamGenerateContent?alt=sse",
                                 data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json", "authorization": f"Bearer {k}"})
    chunks, stop, usage, seen = [], None, {}, None
    with OPENER.open(req, timeout=timeout) as r:
        for pl in _sse(r):
            if not pl or pl == "[DONE]":
                continue
            ev = json.loads(pl)
            if ev.get("error"):
                raise RuntimeError(f"stream error: {ev['error']}")
            if (ev.get("promptFeedback") or {}).get("blockReason"):
                raise TerminalResponseError(f"model refused stop=blocked:{ev['promptFeedback']['blockReason']}")
            for c in ev.get("candidates") or []:
                for prt in (c.get("content") or {}).get("parts") or []:
                    if "text" in prt and not prt.get("thought"):
                        chunks.append(prt["text"])
                stop = c.get("finishReason") or stop
            seen = ev.get("modelVersion") or seen
            usage.update(ev.get("usageMetadata") or {})
    text = "".join(chunks)
    return _finish(text, stop, seen, model, usage)


def gemini_model_for_key(name="mid", logical="gemini-4-argon"):
    """Gateway model id of a Gemini model for a key: the key file pins "logical=actual,..." in MP_AGY_PIN."""
    pin = _read_env(MP_DIR / "keys" / f"{name}.env", ["MP_AGY_PIN"]) or ""
    for item in pin.split(","):
        a, _, b = item.partition("=")
        if a.strip() == logical and b.strip():
            return b.strip()
    return logical


_RATE = {}   # model -> [lock, next free send time, interval]


def set_rate(model, rps):
    """Client-side request pacing for a model in this process (gateway RPS limits answer bursts with HTTP 429)."""
    _RATE[model] = [threading.Lock(), 0.0, 1.0 / rps]


def _pace(model):
    r = _RATE.get(model)
    if r:
        with r[0]:
            t = max(time.time(), r[1])
            r[1] = t + r[2]
        time.sleep(max(0.0, t - time.time()))


def is_claude(model):
    return model.startswith("claude") or "opus" in model or "fable" in model or "sonnet" in model


# Route pools of the mid key (measured 2026-11-29, /data/synthdog-doc/scale-2m): the four Sol routes add up almost
# linearly (~240 packs / min each at 192 requests in flight); one route answers HTTP 429 "service capacity limit" at
# 256. Call a pool as model="pool:<name>"; each process caps the requests in flight per route (set_pool_cap).
POOLS = {"sol": ["Midtrain-gpt-6.1-sol", "gpt-6.1-sol-midstemuyufan", "gpt-6.1-sol:mindracode-azure-eastus2",
                 "gpt-6.1-sol-chenyuyang-zaoti"],
         "deepseek": ["deepseek-v4.1-flash-zaoti"]}
POOL_MAX_SECS = {"sol": 300, "deepseek": 600}
POOL_429_WAITS = 30   # capacity 429s waited out per request before they count as retries (2M lanes: per-route token
                      # rate limit 1M tokens / 60 s; with retries counted, a10 lost 185 packs)   # whole-request limit (timeout= only bounds the gap between bytes)
_POOL = {}   # pool -> [Condition, {route: [in flight, cap, cooldown until]}]
# Azure content-filter refusals (prompt or image): another route of the pool may not filter, so they are retried there
_FILTERED = re.compile(r"content manag|content.{0,40}not allowed|content filter|responsibleai", re.I | re.S)
# HTTP 400s that are not about the request: the gateway gave up reading a body that arrived too slowly (b16 / a17,
# 2026-12-01 night: 24 and 15 a wave, failed for good until then) -- another route takes the request
_TRANSIENT_400 = re.compile(r"request body timed out|arriving too slowly", re.I)


# Capacity sharing between the lanes of the 2M run (scale2m/run_waves.sh): a lane that generates keeps a marker file
# in SOL_SHARE_DIR (its driver refreshes it); a process of lane SOL_SHARE_ME runs every pool at cap / (number of lanes
# generating), so one lane alone takes the routes' full capacity and two lanes split it. Markers older than 90 minutes
# do not count (a driver that died). Re-read every 20 s; requests already in flight are not cut.
_SHARE = {"div": 1}


def _share_watch():
    d, me = os.environ.get("SOL_SHARE_DIR"), os.environ.get("SOL_SHARE_ME", "")
    if not d:
        return

    def loop():
        while True:
            try:
                now = time.time()
                act = {f for f in os.listdir(d) if not f.startswith(".")
                       and now - os.path.getmtime(os.path.join(d, f)) < 5400}
                _SHARE["div"] = max(1, len(act | ({me} if me else set())))
            except OSError:
                pass
            time.sleep(20)
    threading.Thread(target=loop, daemon=True, name="pool-share").start()


_share_watch()


def set_pool_cap(pool, cap):
    """Requests in flight per route of a pool in this process. With several processes give each its share of the
    per-route cap (192 for Sol); a paused route's share is never moved to the other routes (that pushes them into
    the capacity 429)."""
    _POOL[pool] = [threading.Condition(), {r: [0, cap, 0.0] for r in POOLS[pool]}]


def _acquire(pool, avoid=()):
    if pool not in _POOL:
        set_pool_cap(pool, 32)
    cv, routes = _POOL[pool]
    with cv:
        while True:
            now = time.time()
            div = _SHARE["div"]
            free = [r for r, (n, c, cd) in routes.items() if n < max(1, c // div) and cd <= now]
            pick = [r for r in free if r not in avoid] or free
            if pick:
                r = min(pick, key=lambda x: (routes[x][0] / routes[x][1], random.random()))
                routes[r][0] += 1
                return r
            cv.wait(1.0)


def _release(pool, route, cooldown=0.0):
    cv, routes = _POOL[pool]
    with cv:
        routes[route][0] -= 1
        if cooldown:
            routes[route][2] = max(routes[route][2], time.time() + cooldown)
        cv.notify_all()


def _call_pool(pool, prompt, images, system, max_tokens, effort, key, timeout, retries, temperature, json_mode):
    """One request on the least loaded route of a pool. HTTP 503 / connection errors / timeouts and Azure content-filter
    refusals (and a body the gateway timed out reading) are retried on another route; a capacity 429 also rests that
    route for 20 s."""
    k, base = key_and_base(key)
    last, tried = None, []
    attempt = waits = 0
    while attempt < max(retries, 1):
        route = _acquire(pool, avoid=tried[-1:])
        cooldown, capacity = 0.0, False
        try:
            if is_claude(route):
                text, meta = _claude(base, k, route, prompt, images, system, max_tokens, effort, timeout, temperature)
            else:
                text, meta = _openai(base, k, route, prompt, images, system, max_tokens, effort, timeout, temperature,
                                     json_mode, max_secs=POOL_MAX_SECS.get(pool))
            meta["route"] = route
            return text, meta
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:400]
            last = f"HTTP {e.code} on {route}: {body}"
            if e.code == 429:              # "capacity limit ... 1000000 tokens per 60 seconds. Please retry after N
                m = re.search(r"retry after (\d+)", body)           # seconds": that route rests N s (this process)
                cooldown, capacity = (float(m.group(1)) + 1 if m else 20.0), True
            elif e.code in (401, 403, 404) or (e.code == 400 and not _FILTERED.search(body) and not _TRANSIENT_400.search(body)):
                raise RuntimeError(f"pool:{pool} failed: {last}") from None
        except Exception as e:  # noqa: BLE001
            last = f"{route}: {e!r}"
        finally:
            _release(pool, route, cooldown)
        tried.append(route)
        if capacity and waits < POOL_429_WAITS:   # a token-rate 429 is the route resting, not a failure: another route
            waits += 1                            # (or this one after its rest) takes the request, no retry counted
            time.sleep(0.5 + random.random())
            continue
        attempt += 1
        time.sleep(min(30, 2 * 2 ** attempt + random.random() * 2))
    raise RuntimeError(f"pool:{pool} failed: {last}")


def call(model, prompt, images=(), system=None, max_tokens=8000, effort=None, key="main",
         timeout=900, retries=4, temperature=None, json_mode=False):
    """Return (text, meta). images: list of file paths (sent in order before the prompt text).
    json_mode: ask an OpenAI-protocol model for a syntactically valid JSON object (response_format json_object).
    model="pool:<name>" spreads requests over the routes of POOLS[name]; meta["route"] says which one answered."""
    if model.startswith("pool:"):
        return _call_pool(model[5:], prompt, images, system, max_tokens, effort, key, timeout, retries, temperature,
                          json_mode)
    k, base = key_and_base(key)
    last = None
    attempt = rate_waits = 0
    while attempt < retries:
        _pace(model)
        try:
            if is_gemini(model):
                return _gemini(base, k, model, prompt, images, system, max_tokens, effort, timeout, temperature)
            if is_claude(model):
                return _claude(base, k, model, prompt, images, system, max_tokens, effort, timeout, temperature)
            return _openai(base, k, model, prompt, images, system, max_tokens, effort, timeout, temperature, json_mode)
        except TerminalResponseError:
            raise
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:400]
            last = f"HTTP {e.code}: {body}"
            if e.code in (400, 401, 403, 404) and not (is_gemini(model) and "API key not valid" in body):
                break                          # (the Gemini gateway intermittently answers a valid key with this 400)
            if e.code == 429 and "RPS limit" in body and rate_waits < 60:
                rate_waits += 1                        # request-rate limit: a short pause, not counted as an attempt
                time.sleep(1 + random.random() * 2)
                continue
        except Exception as e:  # noqa: BLE001
            last = repr(e)
            if any(marker in last.lower() for marker in ('refusal', 'content_filter', 'safety', 'policy_violation')):
                raise TerminalResponseError(last) from e
        time.sleep(min(90, 4 * 2 ** attempt + random.random() * 3))
        attempt += 1
    raise RuntimeError(f"{model} failed: {last}")


def _claude(base, k, model, prompt, images, system, max_tokens, effort, timeout, temperature):
    content = []
    image_preprocessing = []
    for p in images:
        # Official ODB contains oversized PNGs. Preserve eligible originals;
        # only convert images which the endpoint would reject before inference.
        mt, b64, info = _image_payload(p, max_side=8000, max_bytes=7_500_000)
        image_preprocessing.append(info)
        content.append({"type": "image", "source": {"type": "base64", "media_type": mt, "data": b64}})
    content.append({"type": "text", "text": prompt})
    body = {"model": model, "max_tokens": max_tokens, "stream": True,
            "messages": [{"role": "user", "content": content}]}
    if system:
        body["system"] = system
    if effort:
        body["thinking"] = {"type": "adaptive"}
        body["output_config"] = {"effort": effort}
    elif temperature is not None:
        body["temperature"] = temperature
    req = urllib.request.Request(f"{base}/v1/messages", data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json", "x-api-key": k,
                                          "anthropic-version": "2023-06-01", "accept": "text/event-stream",
                                          "x-fr-strict": "1"})
    chunks, stop, usage, seen = [], None, {}, None
    with OPENER.open(req, timeout=timeout) as r:
        for p in _sse(r):
            if not p or p == "[DONE]":
                continue
            ev = json.loads(p)
            t = ev.get("type")
            if t == "message_start":
                seen = (ev.get("message") or {}).get("model")
                usage.update((ev.get("message") or {}).get("usage") or {})
            elif t == "content_block_delta" and (ev.get("delta") or {}).get("type") == "text_delta":
                chunks.append(ev["delta"]["text"])
            elif t == "message_delta":
                stop = (ev.get("delta") or {}).get("stop_reason") or stop
                usage.update(ev.get("usage") or {})
            elif t == "error":
                raise RuntimeError(f"stream error: {ev.get('error')}")
    text = "".join(chunks)
    text, meta = _finish(text, stop, seen, model, usage)
    meta['image_preprocessing'] = image_preprocessing
    return text, meta


def _openai(base, k, model, prompt, images, system, max_tokens, effort, timeout, temperature, json_mode=False,
            max_secs=None):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    if images:
        content = []
        for p in images:
            mt, b64 = _img_b64(p)
            content.append({"type": "image_url", "image_url": {"url": f"data:{mt};base64,{b64}"}})
        content.append({"type": "text", "text": prompt})
        msgs.append({"role": "user", "content": content})
    else:
        msgs.append({"role": "user", "content": prompt})
    body = {"model": model, "max_tokens": max_tokens, "stream": True, "messages": msgs,
            "stream_options": {"include_usage": True}}   # token usage for cost accounting
    if effort in ("nothink", "think"):                     # Qwen-style chat template switch (vLLM)
        body["chat_template_kwargs"] = {"enable_thinking": effort == "think"}
    elif effort:
        body["reasoning_effort"] = effort
    if temperature is not None and "astra" not in model and "sol" not in model:
        body["temperature"] = temperature
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json", "authorization": f"Bearer {k}",
                                          "accept": "text/event-stream", "x-fr-strict": "1"})
    chunks, stop, usage, seen = [], None, {}, None
    end = time.time() + max_secs if max_secs else None
    with OPENER.open(req, timeout=timeout) as r:
        for p in _sse(r):
            if end and time.time() > end:
                raise TimeoutError(f"stream still running after {max_secs} s")
            if p == "[DONE]" or not p:
                continue
            ev = json.loads(p)
            if ev.get("error"):
                raise RuntimeError(f"stream error: {ev['error']}")
            seen = ev.get("model") or seen
            usage.update(ev.get("usage") or {})
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content"):
                    chunks.append(d["content"])
                stop = ch.get("finish_reason") or stop
    text = "".join(chunks)
    if effort == "think" and "</think>" in text:          # self-hosted server without a reasoning parser
        text = text.rsplit("</think>", 1)[1]
    return _finish(text, stop, seen, model, usage)


def _fix_escapes(s):
    r"""Repair LaTeX backslashes inside JSON string literals.

    Models often emit "\\frac" correctly but sometimes "\frac" (parsed as form-feed + "rac") or "\(".
    Inside string literals: keep valid escapes; treat \\b \\f \\n \\r \\t followed by a letter as a LaTeX
    command (\\beta, \\frac, \\nabla, \\rho, \\theta) and escape the backslash; escape any other invalid one.
    """
    out, i, n, in_str = [], 0, len(s), False
    while i < n:
        c = s[i]
        if not in_str:
            if c == '"':
                in_str = True
            out.append(c)
            i += 1
            continue
        if c == '"':
            in_str = False
            out.append(c)
            i += 1
            continue
        if c != "\\":
            out.append(c)
            i += 1
            continue
        nx = s[i + 1] if i + 1 < n else ""
        if nx in ('"', "\\", "/"):
            out.append(c + nx)
            i += 2
        elif nx == "u" and all(ch in "0123456789abcdefABCDEF" for ch in s[i + 2:i + 6]) and len(s[i + 2:i + 6]) == 4:
            out.append(s[i:i + 6])
            i += 6
        elif nx in "bfnrt" and nx:
            after = s[i + 2] if i + 2 < n else ""
            if after.isalpha():
                out.append("\\\\" + nx)
            else:
                out.append(c + nx)
            i += 2
        else:
            out.append("\\\\")
            i += 1
    return "".join(out)


def _balance_brackets(s):
    """Repair the most common LLM JSON slip -- a stray or missing closing bracket -- by dropping closers that do not
    match the open bracket (outside strings) and appending the missing ones at the end."""
    out, stack, in_str, esc = [], [], False, False
    pairs = {"}": "{", "]": "["}
    for c in s:
        if in_str:
            out.append(c)
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c in "{[":
            stack.append(c)
        elif c in "}]":
            if not stack or stack[-1] != pairs[c]:
                continue                       # stray closer
            stack.pop()
        out.append(c)
    out += ["}" if b == "{" else "]" for b in reversed(stack)]
    return "".join(out)


def _loads_lenient(s):
    try:
        return json.loads(_fix_escapes(s), strict=False)
    except json.JSONDecodeError:
        return json.loads(_balance_brackets(_fix_escapes(s)), strict=False)


def extract_json(text):
    """Extract the first JSON object/array from a model response (tolerates ```json fences)."""
    s = text.strip()
    if "```" in s:
        parts = s.split("```")
        for part in parts[1::2]:
            part = part.strip()
            if part.startswith("json"):
                part = part[4:].strip()
            try:
                return _loads_lenient(part)
            except Exception:  # noqa: BLE001
                continue
    for open_c, close_c in (("{", "}"), ("[", "]")):
        i = s.find(open_c)
        j = s.rfind(close_c)
        if i != -1 and j > i:
            try:
                return _loads_lenient(s[i:j + 1])
            except Exception:  # noqa: BLE001
                continue
    raise ValueError("no JSON found in response")
