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
#   Env:  Q4_KV_HOST=1  (only with Q4_GPU=1 / --gpu-full: keep the KV cache in host RAM (pinned,
#         zero-copy via PCIe) instead of VRAM; frees VRAM for more experts, costs PCIe traffic/token)
#   Env:  Q4_KV_Q8=1  (any path: store the KV cache quantized Q8 per segment (head_dim): one float
#         scale + int8 per element, ~3.7x less memory, negligible error. Works on the CPU forward and
#         the GPU-resident forward alike.)
#   Env:  Q4_MMAP=1  (push the WHOLE model in VRAM with ONE bulk cudaMemcpyAsync after cudaHostRegister
#         of the mmap'd GGUF: fastest load, bypasses the expert-list/budget logic; implies --gpu-full,
#         so MTP is disabled. Use when the model takes too long to load per-tensor.)
import os
import json
import threading
import subprocess

_MODEL = os.environ.get("Q4_MODEL", "")
_BIN = os.environ.get("Q4_SERVE_BIN", "./build_cuda/q4_serve_cuda")
_GPU_FULL = os.environ.get("Q4_GPU", "0") == "1"
_CTX = int(os.environ.get("Q4_CTX", "2048"))
_MODEL_ID = os.environ.get("Q4_MODEL_ID", "q4")
_LOG = os.environ.get("Q4_LOG", "")   # optional: daemon stderr -> this file
_LOGF = None                          # open handle for the log file
# --mmap implies --gpu-full (bulk resident forward), so MTP is disabled in that case too.
_MTP = os.environ.get("Q4_MTP", "1") == "1" and not _GPU_FULL and not _MMAP
_EXPERT_LIST = os.environ.get("Q4_EXPERT_LIST", "")
_EXPERT_VRAM_GB = os.environ.get("Q4_EXPERT_VRAM_GB", "")
_KV_HOST = os.environ.get("Q4_KV_HOST", "0") == "1"
_KV_Q8 = os.environ.get("Q4_KV_Q8", "0") == "1"
_MMAP = os.environ.get("Q4_MMAP", "0") == "1"
_proc = None
_lock = threading.Lock()


def _start():
    global _proc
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
        # Route daemon stderr to a log file (Q4_LOG) or inherit it into the uvicorn log.
        if _LOG:
            try:
                _LOGF = open(_LOG, "a", buffering=1)
            except Exception:
                _LOGF = None
        err = _LOGF if _LOGF else None   # None => inherit (goes to uvicorn stderr)
        # errors="replace": the C++ daemon emits raw bytes (json_escape passes
        # any byte >=0x20 through). A malformed/split multi-byte token must not
        # crash the pipe; decode bad bytes as U+FFFD instead of raising.
        _proc = subprocess.Popen(args, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=err,
                                bufsize=1, encoding="utf-8", errors="replace")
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


def _ask(prompt, max_tokens, temperature):
    if _proc is None or _proc.poll() is not None:
        rc = _proc.returncode if _proc else None
        raise RuntimeError("engine daemon dead (rc=%s) | log tail: %s" % (rc, _tail()))
    req = json.dumps({"prompt": prompt, "max_tokens": int(max_tokens),
                      "temperature": float(temperature)}, ensure_ascii=False)
    try:
        _proc.stdin.write(req + "\n")
        _proc.stdin.flush()
    except (BrokenPipeError, OSError):
        raise RuntimeError("engine daemon closed the pipe | log tail: %s" % _tail())
    resp = _proc.stdout.readline()
    if not resp:
        rc = _proc.poll()
        raise RuntimeError("engine daemon produced no output (rc=%s) | log tail: %s" % (rc, _tail()))
    try:
        return json.loads(resp)
    except ValueError:
        raise RuntimeError("bad engine response: %r" % resp[:200])


def _ask_stream(prompt, max_tokens, temperature):
    # Generator: yields parsed JSON objects from the daemon, one per emitted line.
    # The daemon prints {"delta":...,"tokens":1} per token, then a final
    # {"done":true,...} line carrying finish_reason + timings.
    if _proc is None or _proc.poll() is not None:
        rc = _proc.returncode if _proc else None
        raise RuntimeError("engine daemon dead (rc=%s) | log tail: %s" % (rc, _tail()))
    req = json.dumps({"prompt": prompt, "max_tokens": int(max_tokens),
                      "temperature": float(temperature), "stream": True}, ensure_ascii=False)
    try:
        _proc.stdin.write(req + "\n")
        _proc.stdin.flush()
    except (BrokenPipeError, OSError):
        raise RuntimeError("engine daemon closed the pipe | log tail: %s" % _tail())
    while True:
        resp = _proc.stdout.readline()
        if not resp:
            rc = _proc.poll()
            raise RuntimeError("engine daemon produced no output (rc=%s) | log tail: %s" % (rc, _tail()))
        try:
            obj = json.loads(resp)
        except ValueError:
            raise RuntimeError("bad engine response: %r" % resp[:200])
        yield obj
        if obj.get("done"):
            return


def _chat_to_prompt(messages):
    # Qwen4 chat template: control tokens <|im_start|>/<|im_end|>.
    # Adjust if the GGUF ships an official chat_template.
    parts = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        parts.append("<|im_start|>%s\n%s<|im_end|>\n" % (role, content))
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, StreamingResponse

app = FastAPI()
_STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


@app.get("/", response_class=HTMLResponse)
def index():
    path = os.path.join(_STATIC, "index.html")
    return FileResponse(path, media_type="text/html")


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
            "data": [{"id": _MODEL_ID, "object": "model", "owned_by": "q4"}]}


@app.post("/v1/completions")
async def completions(request: Request):
    body = await request.json()
    prompt = body.get("prompt", "")
    if isinstance(prompt, list):
        prompt = prompt[0]
    max_tokens = body.get("max_tokens", 256)
    temperature = body.get("temperature", 0.0)
    try:
        _start()
        res = _ask(prompt, max_tokens, temperature)
        text = res.get("text", "")
        finish = res.get("finish_reason", "max_tokens")
        ntok = res.get("tokens", 0)
        prefill_ms = res.get("prefill_ms", 0.0)
        decode_ms = res.get("decode_ms", 0.0)
    except Exception as e:
        text = "ERR: " + str(e)
        finish = "error"
        ntok = 0
        prefill_ms = 0.0
        decode_ms = 0.0
    return {
        "id": "cmp-1", "object": "completion", "model": _MODEL_ID,
        "choices": [{
            "index": 0, "finish_reason": finish, "text": text,
        }],
        "usage": {"prompt_tokens": 0, "completion_tokens": ntok, "total_tokens": ntok,
                  "prefill_ms": prefill_ms, "decode_ms": decode_ms},
    }


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    messages = body.get("messages", [])
    max_tokens = body.get("max_tokens", 256)
    temperature = body.get("temperature", 0.0)
    stream = bool(body.get("stream", False))
    prompt = _chat_to_prompt(messages)

    if stream:
        def _sse():
            # OpenAI-style SSE chunks: delta content per token, then a final
            # usage chunk carrying finish_reason + prefill/decode timings.
            try:
                _start()
                for obj in _ask_stream(prompt, max_tokens, temperature):
                    if obj.get("done"):
                        payload = {
                            "id": "chat-1", "object": "chat.completion", "model": _MODEL_ID,
                            "choices": [],
                            "usage": {"completion_tokens": obj.get("tokens", 0),
                                      "prefill_ms": obj.get("prefill_ms", 0.0),
                                      "decode_ms": obj.get("decode_ms", 0.0)},
                            "finish_reason": obj.get("finish_reason", "max_tokens"),
                        }
                        yield "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"
                        yield "data: [DONE]\n\n"
                        return
                    delta = obj.get("delta", "")
                    chunk = {
                        "id": "chat-1", "object": "chat.completion", "model": _MODEL_ID,
                        "choices": [{"index": 0, "delta": delta}],
                    }
                    yield "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"
            except Exception as e:
                err = {"id": "chat-1", "object": "chat.completion", "model": _MODEL_ID,
                       "choices": [], "finish_reason": "error", "error": str(e)}
                yield "data: " + json.dumps(err, ensure_ascii=False) + "\n\n"
                yield "data: [DONE]\n\n"
        return StreamingResponse(_sse(), media_type="text/event-stream")

    try:
        _start()
        res = _ask(prompt, max_tokens, temperature)
        text = res.get("text", "")
        finish = res.get("finish_reason", "max_tokens")
        ntok = res.get("tokens", 0)
        prefill_ms = res.get("prefill_ms", 0.0)
        decode_ms = res.get("decode_ms", 0.0)
    except Exception as e:
        text = "ERR: " + str(e)
        finish = "error"
        ntok = 0
        prefill_ms = 0.0
        decode_ms = 0.0
    return {
        "id": "chat-1", "object": "chat.completion", "model": _MODEL_ID,
        "choices": [{
            "index": 0, "finish_reason": finish,
            "message": {"role": "assistant", "content": text},
        }],
        "usage": {"prompt_tokens": 0, "completion_tokens": ntok, "total_tokens": ntok,
                  "prefill_ms": prefill_ms, "decode_ms": decode_ms},
    }
