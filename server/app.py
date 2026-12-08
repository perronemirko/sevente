# AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
# Copyright (c) 2026 Mirko Perrone
# Full text + terms: see LICENSE (aatel.org mirko perrone)
# NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
#
# app.py: OpenAI-compatible FastAPI server over the q4_serve engine daemon.
#   The C++ daemon loads the model ONE time and stays resident; this server
#   just forwards JSON-lines requests and reads JSON-lines responses.
#   Run:  uvicorn server.app:app --host 0.0.0.0 --port 8000
#   Env:  Q4_MODEL=/path/to/shard1.gguf  Q4_SERVE_BIN=./build/q4_serve  Q4_GPU=0
#   Env:  Q4_CTX=2048  Q4_MODEL_ID=q4  Q4_LOG=engine.log  Q4_MTP=1
#   Env:  Q4_EXPERT_LIST=used.q4exp  Q4_EXPERT_VRAM_GB=10  (only with Q4_GPU=1 / --gpu-full:
#         promote in VRAM only the experts from the calibration list; optional VRAM cap in GB)
#   Env:  Q4_PROMOTE_EVERY=4096  (runtime expert promotion: after every N tokens served, rebalance
#         experts between VRAM and host pinned RAM by usage count; writes updated used.q4exp.
#         0 = disabled (default). Only with --gpu-full.)
#   Env:  Q4_PROMOTE_PATH=used.q4exp  (path to write the updated expert list; default "used.q4exp")
#   Env:  Q4_KV_HOST=1  (only with Q4_GPU=1 / --gpu-full: keep the KV cache in host RAM (pinned,
#         zero-copy via PCIe) instead of VRAM; frees VRAM for more experts, costs PCIe traffic/token)
#   Env:  Q4_KV_Q8=1  (any path: store the KV cache quantized Q8 per segment (head_dim): one float
#         scale + int8 per element, ~3.7x less memory, negligible error. Works on the CPU forward and
#         the GPU-resident forward alike.)
#   Env:  Q4_MMAP=1  (push the WHOLE model in VRAM with ONE bulk cudaMemcpyAsync after cudaHostRegister
#         of the mmap'd GGUF: fastest load, bypasses the expert-list/budget logic; implies --gpu-full,
#         so MTP is disabled. Use when the model takes too long to load per-tensor.)
#   Env:  Q4_CORS=*  (comma-separated allowed origins for the browser; "*" = any. Needed when the
#         page is served from a different origin than this server, otherwise the browser's
#         OPTIONS preflight gets 405.)
#   Env:  Q4_FORWARD_PARAMS=1  (also forward top_p/top_k/min_p/seed/frequency_penalty/
#         presence_penalty/repeat_penalty to the daemon in the JSON request. Default 0: the daemon
#         must read these keys, otherwise they are ignored anyway.)
import os
import re
import sys
import json
import time
import uuid
import asyncio
import threading
import subprocess
from collections import OrderedDict

_MODEL = os.environ.get("Q4_MODEL", "")
_BIN = os.environ.get("Q4_SERVE_BIN", "./build_cuda/q4_serve_cuda")
_GPU_FULL = os.environ.get("Q4_GPU", "0") == "1"
_CTX = int(os.environ.get("Q4_CTX", "2048"))
_MODEL_ID = os.environ.get("Q4_MODEL_ID", "q4")
_LOG = os.environ.get("Q4_LOG", "")   # optional: daemon stderr -> this file
_LOGF = None                          # open handle for the log file
# _MMAP must be defined BEFORE _MTP (it was used before assignment -> NameError at import).
_MMAP = os.environ.get("Q4_MMAP", "0") == "1"
# --mmap implies --gpu-full (bulk resident forward), so MTP is disabled in that case too.
# MTP: CPU = acceso di default (Q4_MTP=0 lo spegne). GPU-full = SOLO con Q4_MTP=1 esplicito (--mtp imposta Q4_MTP_GPU=1 nel
# daemon): senza verifica batch non da' speedup. --mmap: sempre spento.
if _MMAP:
    _MTP = False
elif _GPU_FULL:
    _MTP = os.environ.get("Q4_MTP", "0") == "1"
else:
    _MTP = os.environ.get("Q4_MTP", "1") == "1"
# Il daemon riusa lo stato solo se il nuovo prompt ha come prefisso ESATTO i token gia' elaborati. La UI toglie <think>...</think>
# dalla cronologia, quindi il prefisso si romperebbe a ogni turno: qui ricordiamo il testo grezzo generato e lo reinseriamo.
# Costo: il ragionamento resta nel contesto (con Q4_CTX piccolo conviene Q4_KEEP_THINK=0).
_KEEP_THINK = os.environ.get("Q4_KEEP_THINK", "1") == "1"
_RAW = OrderedDict()          # testo senza <think> (come lo rimanda la UI) -> testo grezzo generato
_EXPERT_LIST = os.environ.get("Q4_EXPERT_LIST", "")
_EXPERT_VRAM_GB = os.environ.get("Q4_EXPERT_VRAM_GB", "")
_PROMOTE_EVERY = os.environ.get("Q4_PROMOTE_EVERY", "0")
_PROMOTE_PATH = os.environ.get("Q4_PROMOTE_PATH", "used.q4exp")
_KV_HOST = os.environ.get("Q4_KV_HOST", "0") == "1"
_KV_Q8 = os.environ.get("Q4_KV_Q8", "0") == "1"
_FWD = os.environ.get("Q4_FORWARD_PARAMS", "0") == "1"
_CORS = [o.strip() for o in os.environ.get("Q4_CORS", "*").split(",") if o.strip()]
# Prefill throughput: the forward is launch-bound (hundreds of tiny kernels per token). The CUDA
# graph (Q4_GRAPH) replays the whole per-token body as ONE launch per pos-bucket, and Q4_FUSE
# fuses the matvec. Together they push prefill toward the hardware ceiling (~8460 tok/s on a
# 4090). Default ON: prefill is the hot path. --mmap (bulk resident) is incompatible with the
# graph capture path, so when mmap is set we leave graph/fuse off.
_GRAPH = os.environ.get("Q4_GRAPH", "1") == "1"
_FUSE = os.environ.get("Q4_FUSE", "1") == "1"
# Batched prefill chunk size (port from Strata): tokens per batched-matvec launch.
# 0 = use engine default (256). Only affects the GPU-resident forward.
_PREFILL_CHUNK = os.environ.get("Q4_PREFILL_CHUNK", "0")
_SAMPLING = ("top_p", "top_k", "min_p", "seed",
             "frequency_penalty", "presence_penalty", "repeat_penalty")
_proc = None
_CAN_CANCEL = False           # the daemon announces "cancel=1" in its READY line
_lock = threading.Lock()      # guards daemon start-up
_alock = asyncio.Lock()       # the daemon speaks a strict request/response protocol: ONE generation at a time


def _log(msg):
    # Righe de log del server/app: timestamp + tag. Flushinga stderr -> uvicorn log.
    # Q4_LOG file (Q4_LOGF) raccano la daemon stderr; qui si' logga la PYTHON side
    # (routing, prefill reuse, tool calls) so the two streams stay separable.
    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    sys.stderr.write("%s [app] %s\n" % (ts, msg))
    sys.stderr.flush()


def _start():
    global _proc, _LOGF       # _LOGF was assigned here without 'global' -> UnboundLocalError
    with _lock:
        if _proc is not None and _proc.poll() is None:
            return
        args = [_BIN, _MODEL, "--ctx", str(_CTX)]
        if _MMAP:
            # bulk single-transfer load: whole model in VRAM, bypasses expert-list/budget logic.
            args.append("--mmap")
        elif _GPU_FULL:
            args.append("--gpu-full")
            if _EXPERT_LIST:
                args += ["--expert-list", _EXPERT_LIST]
            if _EXPERT_VRAM_GB:
                args += ["--expert-vram-gb", _EXPERT_VRAM_GB]
            if _KV_HOST:
                args.append("--kv-host")
        # --kv-q8 applies to BOTH the CPU forward and the GPU-resident forward: quantize the KV
        # cache (Q8 per head-segment) to save memory, on any path.
        if _KV_Q8:
            args.append("--kv-q8")
        if _MTP:
            args.append("--mtp")
        # Prefill throughput: graph + fuse collapse the per-token launch overhead. Skip when
        # --mmap (bulk resident) is active: that path bypasses the graph capture.
        if _GRAPH and not _MMAP:
            args.append("--graph")
        if _FUSE and not _MMAP:
            args.append("--fuse")
        # Route daemon stderr to a log file (Q4_LOG) or inherit it into the uvicorn log.
        if _LOG and _LOGF is None:
            try:
                _LOGF = open(_LOG, "a", buffering=1)
            except Exception:
                _LOGF = None
        err = _LOGF if _LOGF else None   # None => inherit (goes to uvicorn stderr)
        # errors="replace": the C++ daemon emits raw bytes (json_escape passes
        # any byte >=0x20 through). A malformed/split multi-byte token must not
        # crash the pipe; decode bad bytes as U+FFFD instead of raising.
        # Pass promote settings to the daemon via environment (the C++ reads them with getenv).
        _env = os.environ.copy()
        _env["Q4_PROMOTE_EVERY"] = _PROMOTE_EVERY
        _env["Q4_PROMOTE_PATH"] = _PROMOTE_PATH
        _env["Q4_PREFILL_CHUNK"] = _PREFILL_CHUNK
        _proc = subprocess.Popen(args, stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=err,
                                 bufsize=1, encoding="utf-8", errors="replace",
                                 env=_env)
        line = _proc.stdout.readline()
        if not line or not line.startswith("READY"):
            rc = _proc.poll()
            raise RuntimeError("engine daemon not ready (rc=%s) | log tail: %s" % (rc, _tail()))


def _tail(n=2000):
    # Last bytes of the daemon log, to surface the real crash cause.
    if not _LOG or not os.path.isfile(_LOG):
        return ""
    try:
        with open(_LOG, "rb") as f:
            f.seek(0, 2)
            sz = f.tell()
            f.seek(max(0, sz - n))
            return f.read().decode("utf-8", "replace")
    except Exception:
        return ""


def _send(prompt, max_tokens, temperature, extra=None, stream=False):
    if _proc is None or _proc.poll() is not None:
        rc = _proc.returncode if _proc else None
        raise RuntimeError("engine daemon dead (rc=%s) | log tail: %s" % (rc, _tail()))
    req = {"prompt": prompt, "max_tokens": int(max_tokens), "temperature": float(temperature)}
    if stream:
        req["stream"] = True
    if extra:
        req.update(extra)
    try:
        _proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        _proc.stdin.flush()
    except (BrokenPipeError, OSError):
        raise RuntimeError("engine daemon closed the pipe | log tail: %s" % _tail())


def _read():
    resp = _proc.stdout.readline()
    if not resp:
        raise RuntimeError("engine daemon produced no output (rc=%s) | log tail: %s"
                           % (_proc.poll(), _tail()))
    try:
        obj = json.loads(resp)
        if "error" in obj and "text" not in obj and "delta" not in obj and not obj.get("done"):
            raise RuntimeError("engine: " + obj["error"])
        return obj
    except ValueError:
        raise RuntimeError("bad engine response: %r" % resp[:200])


def _ask(prompt, max_tokens, temperature, extra=None):
    _send(prompt, max_tokens, temperature, extra)
    return _read()


def _ask_stream(prompt, max_tokens, temperature, extra=None):
    # Generator: yields parsed JSON objects from the daemon, one per emitted line.
    # The daemon prints {"delta":...,"tokens":1} per token, then a final
    # {"done":true,...} line carrying finish_reason + timings.
    _send(prompt, max_tokens, temperature, extra, stream=True)
    while True:
        obj = _read()
        yield obj
        if obj.get("done"):
            return


def _blocking(prompt, max_tokens, temperature, extra):
    _start()
    return _ask(prompt, max_tokens, temperature, extra)


def _drain(it, loop):
    # The client left (Stop button, closed tab) or a stop sequence was hit, but the daemon keeps
    # generating and would pollute the NEXT request with leftover lines. Read and discard
    # everything up to {"done":true}, then free the lock.
    # NOTE: the daemon has no cancel command, so this lasts until it finishes by itself.
    try:
        for _ in it:
            pass
    except Exception:
        pass
    try:
        loop.call_soon_threadsafe(_alock.release)
    except RuntimeError:
        pass


def _text(c):
    # OpenAI "content" can also be a list of parts: keep only the text parts.
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if isinstance(p, dict))
    return "" if c is None else str(c)


def _strip_think(s):
    # stessa regola della UI (stripThink in index.html)
    return re.sub(r"<think>[\s\S]*?(?:</think>|\Z)", "", s).strip()


def _remember(raw):
    if not _KEEP_THINK or "<think>" not in raw:
        return
    k = _strip_think(raw)
    if not k:
        return
    _RAW.pop(k, None)
    _RAW[k] = raw
    while len(_RAW) > 32:
        _RAW.popitem(last=False)


def _render_tools(tools):
    # Block dei tools: renderato ONE time at the VERY TOP, byte-identical across turns.
    # This is the stable prefix the daemon reuses (see [prefix] reuse in q4_serve): if the
    # tool schema were re-serialized per turn or placed after the history, the prefix would
    # break and every call would redo the whole prefill as the context grows.
    if not tools:
        return ""
    lines = ["Available tools. To call one, output exactly:",
             "<tool_call>{\"name\": \"<tool>\", \"arguments\": {<json>}}</tool_call>",
             "Call at most one tool per turn; otherwise answer normally."]
    for t in tools:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        name = fn.get("name", "")
        if not name:
            continue
        desc = fn.get("description", "")
        params = fn.get("parameters", {}) or {}
        lines.append("- %s: %s | args(json): %s" % (name, desc, json.dumps(params, ensure_ascii=False)))
    return "\n".join(lines)


def _json_args(v):
    # OpenAI arguments come as a JSON string; accept dict too. Return a parsed object.
    if isinstance(v, (dict, list)):
        return v
    try:
        return json.loads(v)
    except (TypeError, ValueError):
        return {}


def _chat_to_prompt(messages, tools=None):
    # Qwen4 chat template: control tokens <|im_start|>/<|im_end|>.
    # Adjust if the GGUF ships an official chat_template.
    parts = []
    # Stable tool block first: identical bytes every turn -> the daemon keeps it in the
    # KV cache and only prefills the new tail (the growing part), not the whole context.
    tb = _render_tools(tools)
    if tb:
        parts.append("<|im_start|>system\n%s<|im_end|>\n" % tb)
    for m in messages:
        role = m.get("role", "user")
        c = _text(m.get("content", ""))
        if role == "tool":
            # tool result: feed it back as a tool message so the next turn sees the output.
            parts.append("<|im_start|>tool\n%s<|im_end|>\n" % c)
            continue
        if _KEEP_THINK and role == "assistant" and "<think>" not in c:
            c = _RAW.get(c.strip(), c)   # ripristina il ragionamento: prefisso identico ai token gia' nel daemon
        # assistant tool_calls -> render them as the <tool_call> the model would have emitted,
        # so the history stays byte-stable and the prefill prefix is preserved.
        if role == "assistant" and m.get("tool_calls"):
            calls = "".join('<tool_call>%s</tool_call>\n' % json.dumps(
                {"name": tc.get("function", {}).get("name", ""),
                 "arguments": _json_args(tc.get("function", {}).get("arguments", "{}"))},
                ensure_ascii=False) for tc in m["tool_calls"])
            c = (c + "\n" if c else "") + calls
        parts.append("<|im_start|>%s\n%s<|im_end|>\n" % (role, c))
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def _extract_tool_calls(text):
    # Parse <tool_call>{"name":..,"arguments":{..}}</tool_call> from the model output.
    out = []
    for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL):
        try:
            obj = json.loads(m.group(1))
        except ValueError:
            continue
        name = obj.get("name", "")
        if not name:
            continue
        args = obj.get("arguments", {})
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        out.append({"id": "call_" + uuid.uuid4().hex[:8], "type": "function",
                    "function": {"name": name, "arguments": args}})
    return out


def _strip_tool_calls(text):
    # Remove the tool-call markers from the visible content (the UI shows tool_calls separately).
    return re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL).strip()


def _partial_open_len(buf, start):
    # Length of a trailing fragment of buf that is a strict prefix of OPEN (a split marker).
    # The streaming filter holds it back so a <tool_call> broken across deltas is not shown.
    OPEN = "<tool_call>"
    for k in range(min(len(OPEN) - 1, len(buf) - start), 0, -1):
        if buf[len(buf) - k:] == OPEN[:k]:
            return k
    return 0


class _Stop:
    # Cuts the text at the first stop sequence. While streaming it holds back the tail that
    # could still be the beginning of a stop sequence.
    def __init__(self, seqs):
        self.seqs = [s for s in seqs if s]
        self.hold = max((len(s) for s in self.seqs), default=1) - 1
        self.buf = ""
        self.hit = False

    def feed(self, text):
        if self.hit:
            return ""
        if not self.seqs:
            return text
        self.buf += text
        idx = [i for i in (self.buf.find(s) for s in self.seqs) if i >= 0]
        if idx:
            out, self.buf, self.hit = self.buf[:min(idx)], "", True
            return out
        if len(self.buf) > self.hold:
            cut = len(self.buf) - self.hold
            out, self.buf = self.buf[:cut], self.buf[cut:]
            return out
        return ""

    def flush(self):
        out, self.buf = ("" if self.hit else self.buf), ""
        return out


def _stops(v):
    if isinstance(v, str):
        v = [v]
    return [s for s in (v or []) if isinstance(s, str) and s][:16]


def _opts(body):
    # max_tokens absent / 0 / negative = no limit: generate until EOS or a full context.
    try:
        mt = int(body.get("max_tokens", body.get("max_completion_tokens")) or 0)
    except (TypeError, ValueError):
        mt = 0
    if mt <= 0:
        mt = _CTX
    try:
        temp = float(body.get("temperature"))
    except (TypeError, ValueError):
        temp = 0.0
    extra = {k: body[k] for k in _SAMPLING if _FWD and body.get(k) is not None}
    # tools: pass through to _chat_to_prompt so the stable block is byte-identical every turn.
    tools = body.get("tools") or []
    if not isinstance(tools, list):
        tools = []
    return mt, temp, _stops(body.get("stop")), extra, tools


def _finish(r):
    return {"max_tokens": "length", "length": "length", "eos": "stop"}.get(r, r or "stop")


def _usage(ntok, prefill_ms, decode_ms):
    return {"prompt_tokens": 0, "completion_tokens": ntok, "total_tokens": ntok,
            "prefill_ms": prefill_ms, "decode_ms": decode_ms}


def _sse(obj):
    return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"


def _chunk(cid, choices, **kw):
    return _sse({"id": cid, "object": "chat.completion.chunk", "created": int(time.time()),
                 "model": _MODEL_ID, "choices": choices, **kw})


async def _complete(prompt, mt, temp, stops, extra, tools=None):
    # prompt_len + prefill_ms in the log show the cache effect: with a stable prefix the
    # daemon reuses it, so prefill_ms stays small even as the context grows.
    _log("complete prompt_chars=%d tools=%d max_tokens=%d temp=%.3f" % (len(prompt), len(tools or []), mt, temp))
    async with _alock:
        try:
            res = await run_in_threadpool(_blocking, prompt, mt, temp, extra)
        except Exception as e:
            _log("complete engine error: %s" % str(e))
            return {"text": "ERR: " + str(e), "finish": "error", "tool_calls": [], "usage": _usage(0, 0.0, 0.0)}
    st = _Stop(stops)
    raw = st.feed(res.get("text", "")) + st.flush()
    _remember(raw)
    finish = "stop" if st.hit else _finish(res.get("finish_reason"))
    tool_calls = _extract_tool_calls(raw)
    text = _strip_tool_calls(raw)
    pf = res.get("prefill_ms", 0.0)
    _log("complete finish=%s tokens=%d prefill_ms=%.1f decode_ms=%.1f tool_calls=%d"
        % (finish, res.get("tokens", 0), pf, res.get("decode_ms", 0.0), len(tool_calls)))
    return {"text": text, "finish": finish, "tool_calls": tool_calls,
            "usage": _usage(res.get("tokens", 0), pf, res.get("decode_ms", 0.0))}


async def _stream(prompt, mt, temp, stops, extra, tools=None):
    cid = "chatcmpl-" + uuid.uuid4().hex[:16]
    _log("stream prompt_chars=%d tools=%d max_tokens=%d temp=%.3f" % (len(prompt), len(tools or []), mt, temp))
    await _alock.acquire()
    it = None
    finished = False
    try:
        await run_in_threadpool(_start)
        it = _ask_stream(prompt, mt, temp, extra)
        yield _chunk(cid, [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])
        st = _Stop(stops)
        final = None
        n = 0
        acc = []
        # Tool-call filter: the model emits <tool_call>{...}</tool_call> inline. Suppress those
        # bytes from the visible content stream (hold back a partial marker), and collect the
        # full raw so we can parse the calls at the end and emit them as a structured delta.
        raw = ""
        in_call = False
        hold = ""
        OPEN, CLOSE = "<tool_call>", "</tool_call>"
        def emit_content(s):
            # feed through the tool-call state machine; return only visible content
            nonlocal raw, in_call, hold
            raw += s
            buf = hold + s
            out = ""
            i = 0
            while i < len(buf):
                if in_call:
                    j = buf.find(CLOSE, i)
                    if j < 0:
                        i = len(buf); break
                    i = j + len(CLOSE); in_call = False
                else:
                    j = buf.find(OPEN, i)
                    if j < 0:
                        # keep a possible partial OPEN at the tail in hold
                        k = _partial_open_len(buf, i)
                        out += buf[i:len(buf) - k] if k else buf[i:]
                        hold = buf[len(buf) - k:] if k else ""
                        i = len(buf)
                    else:
                        out += buf[i:j]
                        i = j + len(OPEN); in_call = True
            if not in_call and not hold:
                pass
            return out
        while True:
            obj = await run_in_threadpool(next, it, None)
            if obj is None:
                finished = True
                break
            if obj.get("done"):
                finished = True
                final = obj
                break
            n += 1
            piece = st.feed(obj.get("delta", ""))
            if piece:
                acc.append(piece)
                vis = emit_content(piece)
                if vis:
                    yield _chunk(cid, [{"index": 0, "delta": {"content": vis}, "finish_reason": None}])
            if st.hit:
                break
        tail = st.flush()
        if tail:
            acc.append(tail)
            vis = emit_content(tail)
            if vis:
                yield _chunk(cid, [{"index": 0, "delta": {"content": vis}, "finish_reason": None}])
        # flush any held-back non-call tail
        if hold and not in_call:
            yield _chunk(cid, [{"index": 0, "delta": {"content": hold}, "finish_reason": None}])
        _remember("".join(acc))
        f = final or {}
        fin = "stop" if st.hit else _finish(f.get("finish_reason"))
        tool_calls = _extract_tool_calls(raw)
        if tool_calls:
            # OpenAI streams tool_calls as delta fragments; emit them whole in one chunk.
            yield _chunk(cid, [{"index": 0, "delta": {"tool_calls": [
                {"index": i, "id": tc["id"], "type": "function",
                 "function": {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}}
                for i, tc in enumerate(tool_calls)], "finish_reason": None}}])
        yield _chunk(cid, [{"index": 0, "delta": {}, "finish_reason": fin}])
        yield _chunk(cid, [], usage=_usage(f.get("tokens", n), f.get("prefill_ms", 0.0), f.get("decode_ms", 0.0)))
        yield "data: [DONE]\n\n"
    except Exception as e:
        yield _sse({"id": cid, "object": "chat.completion.chunk", "model": _MODEL_ID,
                    "choices": [], "finish_reason": "error",
                    "error": {"message": str(e), "type": "server_error"}})
        yield "data: [DONE]\n\n"
    finally:
        if it is not None and not finished:
            threading.Thread(target=_drain, args=(it, asyncio.get_running_loop()), daemon=True).start()
        else:
            _alock.release()


from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

app = FastAPI()
# CORS: answers the browser's OPTIONS preflight (it was returning 405).
app.add_middleware(CORSMiddleware, allow_origins=_CORS, allow_methods=["*"],
                   allow_headers=["*"], expose_headers=["*"])
_STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


@app.get("/", response_class=HTMLResponse)
def index():
    path = os.path.join(_STATIC, "index.html")
    return FileResponse(path, media_type="text/html")


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/static/{name:path}")
def static(name: str):
    path = os.path.join(_STATIC, name)
    if not os.path.isfile(path):
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(path)


@app.get("/health")
def health():
    try:
        _start()
    except Exception as e:
        return {"ok": False, "error": str(e)}
    return {"ok": _proc is not None and _proc.poll() is None}


@app.get("/v1/models")
def models():
    return {"object": "list",
            "data": [{"id": _MODEL_ID, "object": "model", "created": 0, "owned_by": "q4"}]}


@app.post("/v1/completions")
async def completions(request: Request):
    _log("POST /v1/completions")
    body = await request.json()
    prompt = body.get("prompt", "")
    if isinstance(prompt, list):
        prompt = prompt[0] if prompt else ""
    mt, temp, stops, extra, _tools = _opts(body)
    r = await _complete(prompt, mt, temp, stops, extra)
    return {"id": "cmpl-" + uuid.uuid4().hex[:16], "object": "text_completion",
            "created": int(time.time()), "model": _MODEL_ID,
            "choices": [{"index": 0, "finish_reason": r["finish"], "text": r["text"]}],
            "usage": r["usage"]}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    _log("POST /v1/chat/completions")
    body = await request.json()
    mt, temp, stops, extra, tools = _opts(body)
    # tools go through _chat_to_prompt: the block is byte-stable -> the daemon keeps it in
    # the KV cache and only prefills the new tail, not the whole growing context.
    prompt = _chat_to_prompt(body.get("messages", []), tools)
    if body.get("stream"):
        return StreamingResponse(_stream(prompt, mt, temp, stops, extra, tools),
                                 media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    r = await _complete(prompt, mt, temp, stops, extra, tools)
    msg = {"role": "assistant", "content": r["text"]}
    if r.get("tool_calls"):
        msg["tool_calls"] = r["tool_calls"]
    return {"id": "chatcmpl-" + uuid.uuid4().hex[:16], "object": "chat.completion",
            "created": int(time.time()), "model": _MODEL_ID,
            "choices": [{"index": 0, "finish_reason": r["finish"], "message": msg}],
            "usage": r["usage"]}