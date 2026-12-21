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
#   Env:  Q4_EXPERT_LIST=used.q4exp  Q4_EXPERT_VRAM_PCT=70  Q4_EXPERT_VRAM_GB=20  (only with Q4_GPU=1 / --gpu-full:
#         promote in VRAM only the experts from the calibration list; optional VRAM cap in % or GB)
#   Env:  Q4_PROMOTE_EVERY=4096  (runtime expert promotion: after every N tokens served, rebalance
#         experts between VRAM and host pinned RAM by usage count; writes updated used.q4exp.
#         0 = disabled (default). Only with --gpu-full.)
#   Env:  Q4_PROMOTE_PATH=used.q4exp  (path to write the updated expert list; default "used.q4exp")
#   Env:  Q4_KV_HOST=1  (only with Q4_GPU=1 / --gpu-full: keep the KV cache in host RAM (pinned,
#         zero-copy via PCIe) instead of VRAM; frees VRAM for more experts, costs PCIe traffic/token)
#   Env:  Q4_DENSE_ON_RAM=1  (only with Q4_GPU=1 / --gpu-full: keep the dense (non-expert) trunk
#         weights in host pinned RAM (zero-copy via PCIe) instead of VRAM; frees VRAM at the cost of
#         PCIe traffic per dense-weight access. Default 0 = VRAM. Incompatible with --mmap.)
#   Env:  Q4_KV_Q8=1  (any path: store the KV cache quantized Q8 per segment (head_dim): one float
#         scale + int8 per element, ~3.7x less memory, negligible error. Works on the CPU forward and
#         the GPU-resident forward alike.)
#   Env:  Q4_KV_Q4=1  (any path: store the KV cache quantized Q4 per segment (head_dim): one float
#         scale + one nibble per element, ~6.5x less memory. HA LA PRECEDENCE su Q4_KV_Q8: si both
#         are set the cache e' Q4.)
#   Env:  Q4_MMAP=1  (push the WHOLE model in VRAM with ONE bulk cudaMemcpyAsync after cudaHostRegister
#         of the mmap'd GGUF: fastest load, bypasses the expert-list/budget logic; implies --gpu-full,
#         so MTP is disabled. Use when the model takes too long to load per-tensor.)
#   Env:  Q4_CORS=*  (comma-separated allowed origins for the browser; "*" = any. Needed when the
#         page is served from a different origin than this server, otherwise the browser's
#         OPTIONS preflight gets 405.)
#   Env:  Q4_FORWARD_PARAMS=1  (also forward top_p/top_k/min_p/seed/frequency_penalty/
#         presence_penalty/repeat_penalty to the daemon in the JSON request. Default 0: the daemon
#         must read these keys, otherwise they are ignored anyway.)
#   Env:  Q4_ADAPTIVE=1  (enable adaptive runtime: auto-generates adaptive_runtime.conf from
#         hardware probe, daemon reads [runtime] section and applies as env defaults. Default 1.)
#   Env:  Q4_ADAPTIVE_CONF=/path/to/conf  (explicit path to adaptive_runtime.conf; if not set,
#         auto-generates at src/adaptive_runtime/adaptive_runtime.conf via tools/make_adaptive_conf.sh)
#   Env:  Q4_LOGS=engine.log  (alias of Q4_LOG). The /logs page streams this file plus the app's own
#         lines over WebSocket (/ws/logs); the dashboard and the chat pill read /ws/stats.
#         WebSocket needs the "websockets" package: pip install websockets (or uvicorn[standard]).
#   Env:  Q4_DATA=q4_data  Q4_DB=q4_data/q4.db  (database SQLite: chat, ricerca, storico hardware, energia, token, upload)
#   Env:  Q4_HISTORY_DAYS=14  (giorni di storico dei campioni hardware)
#   Env:  Q4_MCP_CONFIG=q4_data/mcp.json  (server MCP in formato Claude Desktop; quelli con "command" solo da file)
#   Env:  Q4_MAX_TOOL_ROUNDS=8  Q4_APPROVAL_TIMEOUT=600  Q4_MCP_TIMEOUT=60  (giri di tool per risposta, attesa del consenso)
#   Env:  Q4_MAX_UPLOAD_MB=256  (limite degli upload)
#   Env:  Q4_VISION_URL=http://host:port/v1  Q4_VISION_MODEL=...  Q4_VISION_KEY=...  (facoltativo: modello con visione che
#         descrive immagini e fotogrammi video; il motore q4 e' solo testo)
#   Env:  Q4_ORIGINS=http://host:port,...  (origini extra ammesse su /api e /ws; di default solo la stessa origine)
import os
import re
import sys
import atexit
import base64
import urllib.request
import contextvars
import html
import json
import time
import uuid
import asyncio
import threading
import subprocess
from collections import OrderedDict, deque

try:                                   # uvicorn server.app:app  oppure  python app.py
    from . import q4_store as _store, q4_mcp as _mcp
except ImportError:
    import q4_store as _store
    import q4_mcp as _mcp
_store.init()
_CHAT_CTX = contextvars.ContextVar("q4_chat", default=None)   # chat della generazione in corso (per i conteggi)

_MODEL = os.environ.get("Q4_MODEL", "")
_BIN = os.environ.get("Q4_SERVE_BIN", "./build_cuda/q4_serve_cuda")
_GPU_FULL = os.environ.get("Q4_GPU", "0") == "1"
_CTX = int(os.environ.get("Q4_CTX", "2048"))
_MODEL_ID = os.environ.get("Q4_MODEL_ID", "q4")
_LOG = os.environ.get("Q4_LOG", "") or os.environ.get("Q4_LOGS", "")   # optional: daemon stderr -> this file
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
_CHAT_TEMPLATE = os.environ.get("Q4_TEMPLATE", "qwen").strip().lower()   # "qwen" (default) o "llama" (to=self/commentary/tool/user)
_RAW = OrderedDict()          # (contenuto, tool_calls) -> turno assistant ESATTO come generato (stessi token del daemon)
_EXPERT_LIST = os.environ.get("Q4_EXPERT_LIST", "")
_EXPERT_VRAM_PCT = os.environ.get("Q4_EXPERT_VRAM_PCT", "")
_EXPERT_VRAM_GB = os.environ.get("Q4_EXPERT_VRAM_GB", "")
_PROMOTE_EVERY = os.environ.get("Q4_PROMOTE_EVERY", "0")
_PROMOTE_PATH = os.environ.get("Q4_PROMOTE_PATH", "used.q4exp")
_KV_HOST = os.environ.get("Q4_KV_HOST", "0") == "1"
_KV_Q8 = os.environ.get("Q4_KV_Q8", "0") == "1"
_KV_Q4 = os.environ.get("Q4_KV_Q4", "0") == "1"
_DENSE_ON_RAM = os.environ.get("Q4_DENSE_ON_RAM", "0") == "1"
_FWD = os.environ.get("Q4_FORWARD_PARAMS", "1") == "1"
_CORS = [o.strip() for o in os.environ.get("Q4_CORS", "*").split(",") if o.strip()]
# Prefill throughput: the forward is launch-bound (hundreds of tiny kernels per token). The CUDA
# graph (Q4_GRAPH) replays the whole per-token body as ONE launch per pos-bucket, and Q4_FUSE
# fuses the matvec. Together they push prefill toward the hardware ceiling (~8460 tok/s on a
# 4090). Default ON: prefill is the hot path. --mmap (bulk resident) is incompatible with the
# graph capture path, so when mmap is set we leave graph/fuse off.
_GRAPH = os.environ.get("Q4_GRAPH", "1") == "1"
_FUSE = os.environ.get("Q4_FUSE", "1") == "1"
# Batched projection GEMM (forward_cuda.cu): default ON. Q4_PF_GEMM=0 forces the old k_matvec_batch path.
# Q4_PF_GEMM_DIAG=1 stamps per-prefill GEMM vs matvec path counts on the daemon stderr (goes to Q4_LOG).
_PF_GEMM = os.environ.get("Q4_PF_GEMM", "1") == "1"
_PF_GEMM_DIAG = os.environ.get("Q4_PF_GEMM_DIAG", "0") == "1"
# Batched prefill chunk size (port from Strata): tokens per batched-matvec launch.
# 0 = use engine default (256). Only affects the GPU-resident forward.
_PREFILL_CHUNK = os.environ.get("Q4_PREFILL_CHUNK", "0")
_SAMPLING = ("top_p", "top_k", "min_p", "seed",
             "frequency_penalty", "presence_penalty", "repeat_penalty")
_proc = None
_CAN_CANCEL = False           # the daemon announces "cancel=1" in its READY line
_lock = threading.Lock()      # guards daemon start-up
_wlock = threading.Lock()     # serializes writes to the daemon stdin (requests AND cancels)
_alock = asyncio.Lock()       # the daemon speaks a strict request/response protocol: ONE generation at a time


_LOGBUF = deque(maxlen=5000)   # (seq, line): app lines + engine lines, in arrival order
_LOGSEQ = 0
_LOGLOCK = threading.Lock()


def _push_log(text):
    global _LOGSEQ
    with _LOGLOCK:
        for ln in str(text).splitlines() or [""]:
            _LOGSEQ += 1
            _LOGBUF.append((_LOGSEQ, ln))


def _log(msg):
    # Righe de log del server/app: timestamp + tag. Flushinga stderr -> uvicorn log e le mette
    # nel buffer che alimenta /ws/logs. Il tag "[app]" le distingue dalle righe del motore.
    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    line = "%s [app] %s" % (ts, msg)
    sys.stderr.write(line + "\n")
    sys.stderr.flush()
    _push_log(line)


def _tail_engine_log():
    # Segue il file Q4_LOG (stderr del daemon) e ne mette le righe nel buffer. Parte dalle ultime
    # 64 KB, aspetta che il file esista e regge troncamento e rotazione.
    path = _LOG
    f = None
    ino = None
    part = ""
    while True:
        try:
            if f is None:
                if not os.path.isfile(path):
                    time.sleep(1)
                    continue
                f = open(path, "r", encoding="utf-8", errors="replace")
                st = os.fstat(f.fileno())
                ino = st.st_ino
                f.seek(max(0, st.st_size - 65536))
                if st.st_size > 65536:
                    f.readline()
                part = ""
            line = f.readline()
            if line:
                part += line
                if part.endswith("\n"):
                    _push_log(part.rstrip("\r\n"))
                    part = ""
                continue
            time.sleep(0.2)
            try:
                st = os.stat(path)
                if st.st_ino != ino or st.st_size < f.tell():
                    if st.st_ino != ino:
                        f.close()
                        f = None
                    else:
                        f.seek(0)
            except OSError:
                f.close()
                f = None
        except Exception:
            try:
                if f:
                    f.close()
            except Exception:
                pass
            f = None
            time.sleep(1)


if _LOG:
    threading.Thread(target=_tail_engine_log, daemon=True, name="q4-log-tail").start()


def _start():
    global _proc, _LOGF, _CAN_CANCEL       # _LOGF was assigned here without 'global' -> UnboundLocalError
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
            if _EXPERT_VRAM_PCT  and not _EXPERT_VRAM_GB:
                args += ["--expert-vram-pct", _EXPERT_VRAM_PCT]
            if _EXPERT_VRAM_GB and not _EXPERT_VRAM_PCT:
                args += ["--expert-vram-gb", _EXPERT_VRAM_GB]
            if _KV_HOST:
                args.append("--kv-host")
            if _DENSE_ON_RAM:
                args.append("--dense-on-ram")
        # --kv-q8/--kv-q4 apply to BOTH the CPU forward and the GPU-resident forward: quantize the KV
        # cache (Q8 or Q4 per head-segment) to save memory, on any path. Q4 wins if both are set.
        if _KV_Q8:
            args.append("--kv-q8")
        if _KV_Q4:
            args.append("--kv-q4")
        if _MTP:
            args.append("--mtp")
        # Prefill throughput: graph + fuse collapse the per-token launch overhead. Skip when
        # --mmap (bulk resident) is active: that path bypasses the graph capture.
        if _GRAPH and not _MMAP:
            args.append("--graph")
        if _FUSE and not _MMAP:
            args.append("--fuse")
        # Batched projection GEMM: only meaningful on the GPU-resident forward (not --mmap).
        if not _MMAP:
            if not _PF_GEMM:
                args.append("--no-gemm")
            if _PF_GEMM_DIAG:
                args.append("--gemm-diag")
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
        # Adaptive runtime configuration: auto-generate conf if missing, then pass to daemon.
        # The daemon reads [runtime] section and applies as env defaults (overwrite=0),
        # so explicit Q4_* env vars always win over the conf file.
        _ADAPTIVE_CONF = os.environ.get("Q4_ADAPTIVE_CONF", "")
        _ADAPTIVE = os.environ.get("Q4_ADAPTIVE", "1")  # default: enabled
        
        # Auto-generate adaptive_runtime.conf if not specified and doesn't exist
        if not _ADAPTIVE_CONF:
            _default_conf = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                         "src", "adaptive_runtime", "adaptive_runtime.conf")
            _gen_script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                       "tools", "make_adaptive_conf.sh")
            if not os.path.isfile(_default_conf) and os.path.isfile(_gen_script):
                try:
                    _log("adaptive: generating %s via %s" % (_default_conf, _gen_script))
                    subprocess.run(["bash", _gen_script, _default_conf],
                                   check=True, capture_output=True, timeout=10)
                    _log("adaptive: config generated successfully")
                except subprocess.CalledProcessError as e:
                    _log("adaptive: generation failed: %s" % e.stderr.decode() if e.stderr else str(e))
                except subprocess.TimeoutExpired:
                    _log("adaptive: generation timed out")
                except Exception as e:
                    _log("adaptive: generation error: %s" % str(e))
            if os.path.isfile(_default_conf):
                _ADAPTIVE_CONF = _default_conf
        
        if _ADAPTIVE_CONF:
            _env["Q4_ADAPTIVE_CONF"] = _ADAPTIVE_CONF
            _log("adaptive: using config %s" % _ADAPTIVE_CONF)
        if _ADAPTIVE:
            _env["Q4_ADAPTIVE"] = _ADAPTIVE
            _log("adaptive: enabled=%s" % _ADAPTIVE)
        _proc = subprocess.Popen(args, stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=err,
                                 bufsize=1, encoding="utf-8", errors="replace",
                                 env=_env)
        # The handshake skips any pre-READY noise on the daemon stdout: the safetensors
        # converter (resolve_model_path) used to inherit the pipe and print "safetensors
        # tensori: N" / "wrote ..." before READY, which broke the strict check (rc=None).
        # The C++ now redirects that output to stderr, but stay tolerant: skip lines until
        # READY, bail only if the daemon dies or closes the pipe.
        line = ""
        skipped = 0
        while True:
            line = _proc.stdout.readline()
            if not line:
                break
            if line.startswith("READY"):
                break
            skipped += 1
            _log("startup: skipped pre-READY stdout line: %r" % line.strip()[:200])
        if not line or not line.startswith("READY"):
            rc = _proc.poll()
            # No READY at all (EOF or the binary exited) usually means Q4_SERVE_BIN is
            # NOT a daemon: q4_serve_q36 is a one-shot CLI test tool (prints the text
            # and exits). The daemon protocol binary is q4_serve / q4_serve_cuda.
            hint = ""
            if skipped:
                hint = (" | %d pre-READY lines skipped: Q4_SERVE_BIN=%s is likely the one-shot "
                        "CLI test tool, not the daemon; use q4_serve_cuda (see serve_*.conf)"
                        % (skipped, _BIN))
            raise RuntimeError("engine daemon not ready (rc=%s) | log tail: %s%s" % (rc, _tail(), hint))
        # Il daemon moderno annuncia il supporto al cancel nella riga READY ("... cancel=1").
        _CAN_CANCEL = "cancel=1" in line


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
        with _wlock:
            _proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            _proc.stdin.flush()
    except (BrokenPipeError, OSError):
        raise RuntimeError("engine daemon closed the pipe | log tail: %s" % _tail())


def _cancel():
    # Interrompe la generazione in corso (e le richieste gia' accodate) nel daemon:
    # il reader thread di q4_serve riconosce {"cancel":true} e imposta g_cancel_upto.
    # Il daemon chiude comunque con la riga finale (finish_reason "cancelled"), quindi
    # il protocollo richiesta/risposta resta allineato. Ritorna True se il cancel e' partito.
    if _proc is None or _proc.poll() is not None or not _CAN_CANCEL:
        return False
    try:
        with _wlock:
            _proc.stdin.write('{"cancel":true}\n')
            _proc.stdin.flush()
        _log("cancel: sent {\"cancel\":true} to daemon")
        return True
    except (BrokenPipeError, OSError):
        return False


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
    # The client left (Stop button, closed tab) or a stop sequence was hit. Il cancel e' gia'
    # stato inviato da _stream()/_cancel(): il daemon termina con {"done":true,
    # "finish_reason":"cancelled"}. Qui leggiamo e scartiamo fino a quella riga per non
    # inquinare la PROSSIMA richiesta, poi liberiamo il lock.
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


_TOOLS_HEAD = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
_TOOLS_TAIL = ("</tools>\n\nIf you choose to call a function, use exactly this format:\n"
               "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
               "</parameter>\n</function>\n</tool_call>")
_FN_RE = re.compile(r"(?:<tool_call>\s*)?<function=([^>\n]+)>(.*?)</function>(?:\s*</tool_call>)?", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.DOTALL)
_MARKS = ("<tool_call>", "<function=")

# --- Formato Llama (template Jinja: < |start|>assistant to=self/commentary/tool/user< |message|>...< |eom|>/< |eot|>, tool call in <atem:function_calls>) ---
# The model emits the markers with or without inner spaces (<|message|> vs < |message|>): accept both.
_LLAMA_SP = r"\s*\|\s*"
_LLAMA_HDR_RE = re.compile(r"(?:<%sstart%s>assistant\s*)?to=([^\s<]+)\s*<%smessage%s>" % (_LLAMA_SP, _LLAMA_SP, _LLAMA_SP, _LLAMA_SP))
_LLAMA_END_RE = re.compile(r"<%seom%s>|<%seot%s>" % (_LLAMA_SP, _LLAMA_SP, _LLAMA_SP, _LLAMA_SP))
_LLAMA_START_RE = re.compile(r"<%sstart%s>" % (_LLAMA_SP, _LLAMA_SP))
_LLAMA_PATCH_RE = re.compile(r"<%spatch%s>|<%svideo%s>" % (_LLAMA_SP, _LLAMA_SP, _LLAMA_SP, _LLAMA_SP))
_LLAMA_ATEM_RE = re.compile(r"<atem:function_calls>(.*?)</atem:function_calls>", re.DOTALL)
_LLAMA_INVOKE_RE = re.compile(r'<atem:invoke(?:\s+name)?="([^"]+)"\s*>(.*?)</atem:invoke>', re.DOTALL)
_LLAMA_PARAM_RE = re.compile(r'<atem:parameter\s+name="([^"]+)"\s*>(.*?)</atem:parameter', re.DOTALL)


def _is_llama_prompt(prompt):
    return _CHAT_TEMPLATE == "llama"
    # return bool(_LLAMA_START_RE.search(prompt or "")) or (prompt or "").rstrip().endswith("< |start|>assistant")


def _is_llama_raw(raw):
    if _CHAT_TEMPLATE != "llama":
        return False
    return bool(_LLAMA_START_RE.search(raw)) or "<atem:function_calls>" in raw or bool(_LLAMA_HDR_RE.search(raw))
    # return bool(_LLAMA_START_RE.search(raw)) or "<atem:function_calls>" in raw or bool(_LLAMA_HDR_RE.search(raw))


def _llama_segments(raw):
    # [(recipient, body, completed)] - completed = terminato da < |eom|>/< |eot|> o seguito da un altro header.
    headers = list(_LLAMA_HDR_RE.finditer(raw))
    segs = []
    for i, h in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(raw)
        body = raw[h.end():end]
        m = _LLAMA_END_RE.search(body)
        if m:
            body = body[:m.start()]
        segs.append((h.group(1), body, bool(m) or i + 1 < len(headers)))
    return segs


def _clean_llama_text(s):
    s = _LLAMA_HDR_RE.sub("", s)
    s = _LLAMA_END_RE.sub("", s)
    return _LLAMA_PATCH_RE.sub("", s).strip()


def _atem_value(v, schema):
    v = html.unescape(v)
    if v.startswith("\n"):
        v = v[1:]
    if v.endswith("\n"):
        v = v[:-1]
    types = (schema or {}).get("type") if isinstance(schema, dict) else None
    types = types if isinstance(types, list) else [types]
    if "string" in types:
        return v
    if schema is not None:
        try:
            return json.loads(v)
        except ValueError:
            return v
    if v[:1] in ("{", "["):
        try:
            return json.loads(v)
        except ValueError:
            pass
    return v


def _extract_atem(text, schemas, default_name=None):
    # schemas None = estrai tutto; dict = solo nomi dichiarati (gli altri blocchi restano testo).
    if "<atem:function_calls>" not in text:
        return text, []
    calls, out, last = [], [], 0
    for m in _LLAMA_ATEM_RE.finditer(text):
        block_calls = []
        for inv in _LLAMA_INVOKE_RE.finditer(m.group(1)):
            name = html.unescape(inv.group(1))
            if schemas is not None and name not in schemas:
                continue
            props = ((schemas or {}).get(name) or {}).get("properties", {}) if schemas else {}
            args = {}
            for pm in _LLAMA_PARAM_RE.finditer(inv.group(2)):
                args[html.unescape(pm.group(1))] = _atem_value(pm.group(2), props.get(html.unescape(pm.group(1))))
            block_calls.append({"id": "call_" + uuid.uuid4().hex[:8], "type": "function",
                               "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
        out.append(text[last:m.start()])
        if block_calls:
            calls.extend(block_calls)
        else:
            out.append(m.group(0))
        last = m.end()
    out.append(text[last:])
    return "".join(out), calls


def _parse_llama(raw, tools=None):
    # (ragionamento, testo visibile, tool_calls) da un testo in formato Llama.
    schemas = None if tools is None else {_fn(t).get("name"): _fn(t).get("parameters") for t in tools or []}
    segs = _llama_segments(raw)
    if not segs:
        if "<think>" in raw:   # prompt Llama ma risposta in stile Qwen: fallback <think>
            if "</think>" in raw:
                r, c = raw.split("</think>", 1)
                r = r.replace("<think>", "")
            else:
                r, c = raw.replace("<think>", ""), ""
            vis, calls = _extract_atem(c, schemas)
            return r.strip(), _clean_llama_text(vis), calls
        vis, calls = _extract_atem(raw, schemas)
        return "", _clean_llama_text(vis), calls
    reasoning, visible, calls = [], [], []
    for recipient, body, _done in segs:
        if recipient == "self":
            if body.strip():
                reasoning.append(body.strip())
        elif recipient in ("commentary", "user"):
            vis, c = _extract_atem(body, schemas)
            calls.extend(c)
            if vis.strip():
                visible.append(_clean_llama_text(vis))
        else:  # destinatario = nome della funzione: solo la chiamata, niente testo visibile
            _vis, c = _extract_atem(body, schemas, default_name=recipient)
            calls.extend(c)
    return "\n\n".join(reasoning).strip(), "\n\n".join(visible).strip(), calls


def _split_llama(raw, final, tools=None):
    # Come _split ma per segmenti Llama: in streaming si mostra solo il segmento completato.
    schemas = None if tools is None else {_fn(t).get("name"): _fn(t).get("parameters") for t in tools or []}
    segs = _llama_segments(raw)
    if not segs:
        if "<think>" in raw:   # prompt Llama ma risposta in stile Qwen: fallback <think>
            i = raw.find("</think>")
            if i < 0:
                return raw[:len(raw) - (0 if final else _hold(raw, ("</think>",)))].lstrip(), ""
            return raw[:i].lstrip(), raw[i + len("</think>"):].lstrip()
        if final:
            vis, _c = _extract_atem(raw, schemas)
            return "", _clean_llama_text(vis)
        # Header incompleto (es. solo "< |start|>assistant"): trattieni tutto da qui in poi.
        cuts = [m.start() for m in _LLAMA_START_RE.finditer(raw)]
        cuts += [i for i in (raw.find("<atem:function_calls>"),) if i >= 0]
        if raw.lstrip().startswith("to="):
            cuts.append(0)
        if cuts:
            return "", _clean_llama_text(raw[:min(cuts)])
        return "", _clean_llama_text(raw[:len(raw) - _hold(raw, ("< |start|>", "<|start|>", "<atem:function_calls>", "to="))])
    reasoning, visible = [], []
    for recipient, body, completed in segs:
        if not completed and not final:
            continue
        if recipient == "self":
            if body.strip():
                reasoning.append(body.strip())
        elif recipient in ("commentary", "user"):
            vis, _c = _extract_atem(body, schemas)
            if vis.strip():
                visible.append(_clean_llama_text(vis))
    return "\n\n".join(reasoning).strip(), "\n\n".join(visible).strip()


def _fn(t):
    return t.get("function", t) if isinstance(t, dict) else {}


def _render_tools(tools):
    # Formato nativo Qwen4 (tokenizer-compat/chat_template.jinja).
    if not tools:
        return ""
    body = "".join(json.dumps({"type": "function", "function": _fn(t)}, ensure_ascii=False) + "\n" for t in tools)
    return _TOOLS_HEAD + body + _TOOLS_TAIL


def _json_args(v):
    if isinstance(v, dict):
        return v
    try:
        v = json.loads(v)
    except (TypeError, ValueError):
        return {}
    return v if isinstance(v, dict) else {}


def _render_calls(calls):
    out = ""
    for tc in calls or []:
        f = _fn(tc)
        out += "<tool_call>\n<function=%s>\n" % f.get("name", "")
        for k, v in _json_args(f.get("arguments", "{}")).items():
            v = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            out += "<parameter=%s>\n%s\n</parameter>\n" % (k, v)
        out += "</function>\n</tool_call>"
    return out


def _head(prompt):
    # come finisce il prompt: il testo generato comincia subito dopo
    if prompt.endswith("<think></think>"):
        return "<think></think>"
    if prompt.endswith("<think>"):
        return "<think>"
    if prompt.endswith("< |start|>assistant"):
        return "< |start|>assistant"
    return ""


def _render_calls_llama(calls):
    out = ""
    for tc in calls or []:
        f = _fn(tc)
        out += '<atem:function_calls>\n<atem:invoke="%s">\n' % html.escape(str(f.get("name", "")), quote=True)
        for k, v in _json_args(f.get("arguments", "{}")).items():
            if isinstance(v, bool):
                s = "true" if v else "false"
            elif v is None:
                s = "null"
            elif isinstance(v, (dict, list)):
                s = json.dumps(v, ensure_ascii=False)
            else:
                s = str(v)
            out += '<atem:parameter name="%s">%s</atem:parameter\n' % (html.escape(str(k), quote=True), html.escape(s, quote=False))
        out += "</atem:invoke>\n</atem:function_calls>"
    return out


def _render_calls_for(prompt, calls):
    return _render_calls_llama(calls) if _is_llama_prompt(prompt) else _render_calls(calls)


def _remember(prompt, raw, content, calls):
    # Salva il turno assistant IDENTICO a quello generato (spazi inclusi): al turno dopo il prompt lo riproduce
    # byte per byte, cosi' il daemon riusa il prefisso (stato + KV) invece di rifare il prefill di ragionamento e risposta.
    if not _KEEP_THINK:
        return
    k = (content.strip(), _render_calls_for(prompt, calls))
    _RAW.pop(k, None)
    _RAW[k] = _head(prompt) + raw
    while len(_RAW) > 256:
        _RAW.popitem(last=False)


def _chat_to_prompt(messages, tools=None, effort="high"):
    if _CHAT_TEMPLATE == "llama":
        return _chat_to_prompt_llama(messages, tools, effort)
    tb = _render_tools(tools)
    parts = ["<|im_start|>system\nReasoning effort is set to %s.%s<|im_end|>\n" % (effort, "\n\n" + tb if tb else "")]
    for m in messages:
        role = m.get("role", "user")
        role = "system" if role == "developer" else role
        c = _text(m.get("content", ""))
        if role == "tool":
            parts.append("<|im_start|>tool\n%s\n<|im_end|>\n" % c)
        elif role == "assistant":
            r = m.get("reasoning_content") or m.get("reasoning") or ""
            if "</think>" in c:
                r, c = c.split("</think>", 1)
                r = r.replace("<think>", "")
            c = c.strip()
            calls = _render_calls(m.get("tool_calls"))
            saved = (m.get("_raw") or _RAW.get((c, calls))) if _KEEP_THINK else None
            if saved is not None:   # esattamente quello che il modello aveva generato
                parts.append("<|im_start|>assistant\n%s<|im_end|>\n" % saved)
            else:
                parts.append("<|im_start|>assistant\n<think>%s</think>%s%s<|im_end|>\n" % (r.strip(), c, calls))
        else:
            parts.append("<|im_start|>%s\n%s<|im_end|>\n" % (role, c))
    parts.append("<|im_start|>assistant\n<think>" + ("</think>" if effort == "off" else ""))
    return "".join(parts)


def _llama_fn_line(name, fn, deferred):
    desc = fn.get("description") or ""
    p = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
    if deferred:
        desc = (desc + " " if desc else "") + "[deferred: use tool_search to load full schema]"
        return '\n{"name": %s, "description": %s, "defer_loading": true}' % (json.dumps(name, ensure_ascii=False), json.dumps(desc, ensure_ascii=False))
    if not p:
        p = {"type": "object", "properties": {}, "additionalProperties": False}
    elif "additionalProperties" not in p:
        p = dict(p)
        p["additionalProperties"] = False
    return '\n{"name": %s, "description": %s, "parameters": %s}' % (
        json.dumps(name, ensure_ascii=False), json.dumps(desc, ensure_ascii=False), json.dumps(p, ensure_ascii=False))


def _render_llama_tools(tools):
    if not tools:
        return ""
    lines = []
    for tool in tools:
        if isinstance(tool, dict) and tool.get("type") == "namespace":
            lines.append('\n{"name": %s, "description": %s}' % (json.dumps(tool.get("name", ""), ensure_ascii=False),
                                                                json.dumps(tool.get("description") or "", ensure_ascii=False)))
            for m in tool.get("tools") or []:
                mfn = _fn(m)
                lines.append(_llama_fn_line(tool.get("name", "") + "." + mfn.get("name", ""), mfn, bool(mfn.get("defer_loading"))))
        else:
            fn = _fn(tool)
            lines.append(_llama_fn_line(fn.get("name", ""), fn, bool(fn.get("defer_loading"))))
    head = ("In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
            "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
            "<atem:function_calls>\n<atem:invoke=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
            "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
            "Here are the functions available in JSONSchema format:\n")
    tail = ("\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
            "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
            "to=example_tool_name_1.example_function_name_1\n\n"
            "<atem:function_calls>\n<atem:invoke=\"example_tool_name_1.example_function_name_1\">\n"
            "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter\n</atem:invoke>\n</atem:function_calls>\n\n"
            "to=example_tool_name_2.example_function_name_2\n\n"
            "<atem:function_calls>\n<atem:invoke=\"example_tool_name_2.example_function_name_2\">\n"
            "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter\n</atem:invoke>\n</atem:function_calls>\n\n"
            "Tool Use Constraints:\n"
            "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.")
    return head + "".join(lines) + tail


def _chat_to_prompt_llama(messages, tools=None, effort="high"):
    # Port del template Jinja Llama: system con istruzioni + tools + reasoning strength + destinatari validi,
    # poi un segmento per messaggio. Il ragionamento va in to=self, il testo con tool call in to=commentary,
    # le chiamate in to=<nome> con <atem:function_calls>, la risposta finale in to=user.
    effort_map = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
    eff = effort if effort in effort_map else "high"
    instructions, rest = "", list(messages or [])
    if rest and rest[0].get("role") in ("system", "developer"):
        instructions = _text(rest[0].get("content", ""))
        for a, b in (("Reasoning effort", "Reasoning strength"), ("Reasoning Effort", "Reasoning Strength"),
                     ("reasoning effort", "reasoning strength"), ("REASONING EFFORT", "REASONING STRENGTH")):
            instructions = instructions.replace(a, b)
        rest = rest[1:]
    parts = ["You are an open source large language model trained by Meta Superintelligence Labs",
             "Knowledge cutoff: 2026-02-28.", "Current date: %s." % time.strftime("%Y-%m-%d")]
    if instructions:
        parts.append(instructions)
    tb = _render_llama_tools(tools)
    if tb:
        parts.append(tb)
    if eff != "off":
        parts.append("Reasoning strength: %d." % effort_map[eff])
    recips, names = ["self", "commentary"], []
    for tool in tools or []:
        if isinstance(tool, dict) and tool.get("type") == "namespace":
            names.append(tool.get("name", "") + ".*")
        elif not names:
            names.append("[func_name] (e.g., %s)" % (_fn(tool).get("name", "") or "function"))
    for n in sorted(set(names)):
        recips.append(n)
    recips.append("user")
    parts.append("Use the appropriate recipient for each message:\n\n"
                 "- \"self\": private reasoning and tool planning.\n"
                 "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
                 + ("- \"tool\" or \"[tool name]\": the name of the tool to call.\n" if tools else "")
                 + "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
                 + "# Valid recipients: %s." % ", ".join('"%s"' % r for r in recips))
    out = ["< |start|>system< |message|>" + "\n\n".join(parts) + "< |eot|>\n"]
    by_id = {}
    for m in messages or []:
        for tc in m.get("tool_calls") or []:
            if tc.get("id"):
                by_id[tc["id"]] = _fn(tc).get("name", "")
    for m in rest:
        role, c = m.get("role", "user"), _text(m.get("content", ""))
        if role in ("system", "developer"):
            out.append("< |start|>%s< |message|>%s< |eot|>\n" % (role, c))
        elif role == "user":
            out.append("< |start|>user< |message|>%s< |eot|>\n" % c)
        elif role == "tool":
            name = m.get("name") or by_id.get(m.get("tool_call_id") or "") or "tool"
            out.append('< |start|>tool %s< |message|><tool_output name="%s">\n%s\n</tool_output>< |eot|>\n' % (name, html.escape(name, quote=True), c))
        elif role == "assistant":
            r = m.get("reasoning_content") or m.get("reasoning") or ""
            if "</think>" in c:
                r, c = c.split("</think>", 1)
                r = r.replace("<think>", "")
            c, calls = c.strip(), m.get("tool_calls") or []
            saved = (m.get("_raw") or _RAW.get((c, _render_calls_llama(calls)))) if _KEEP_THINK else None
            if saved is not None:   # esattamente quello che il modello aveva generato
                out.append(saved + "< |eot|>\n")
                continue
            segs = []
            if r.strip():
                segs.append(("self", r.strip()))
            if calls:
                if c:
                    segs.append(("commentary", c))
                for tc in calls:
                    segs.append((_fn(tc).get("name", ""), _render_calls_llama([tc])))
            elif c:
                segs.append(("user", c))
            for i, (rec, body) in enumerate(segs):
                out.append("< |start|>assistant to=%s< |message|>%s%s\n" % (rec, body, "< |eot|>" if i == len(segs) - 1 else "< |eom|>"))
    out.append("< |start|>assistant")
    return "".join(out)


def _parse_args(body, schema):
    props = (schema or {}).get("properties", {})
    args = {}
    for k, v in _PARAM_RE.findall(body):
        t = props.get(k, {}).get("type")
        types = t if isinstance(t, list) else [t]
        if "string" not in types or v == "null" and "null" in types:
            try:
                v = json.loads(v)
            except ValueError:
                pass
        args[k] = v
    return args


def _extract_tool_calls(text, tools):
    # Ritorna (testo_visibile, tool_calls). Solo funzioni dichiarate nella richiesta; il resto rimane testo.
    schemas = {_fn(t).get("name"): _fn(t).get("parameters") for t in tools or []}
    calls = []

    def add(name, args):
        calls.append({"id": "call_" + uuid.uuid4().hex[:8], "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
        return ""

    def xml(m):
        name = m.group(1).strip()
        return add(name, _parse_args(m.group(2), schemas[name])) if name in schemas else m.group(0)

    def hermes(m):   # ripiego: il modello ha scritto JSON invece di XML
        try:
            o = json.loads(m.group(1))
        except ValueError:
            return m.group(0)
        return add(o["name"], _json_args(o.get("arguments", {}))) if o.get("name") in schemas else m.group(0)

    if schemas:
        text = _FN_RE.sub(xml, text)
        text = re.sub(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", hermes, text, flags=re.DOTALL)
    return text.strip(), calls


def _hold(s, marks):
    # lunghezza della coda di s che potrebbe essere l'inizio di un marker
    for k in range(max(len(m) for m in marks) - 1, 0, -1):
        if any(len(s) >= k and s.endswith(m[:k]) for m in marks if len(m) > k):
            return k
    return 0


def _split(raw, thinking, tools, final, llama=False):
    # (ragionamento, contenuto) mostrabili finora
    if llama or _is_llama_raw(raw):
        return _split_llama(raw, final, tools)
    r, c = "", raw
    if thinking:
        i = raw.find("</think>")
        if i < 0:
            return raw[:len(raw) - (0 if final else _hold(raw, ("</think>",)))].lstrip(), ""
        r, c = raw[:i].lstrip(), raw[i + len("</think>"):]
    if tools:
        cut = [i for i in (c.find(m) for m in _MARKS) if i >= 0]
        if cut:
            c = c[:min(cut)]
        elif not final:
            c = c[:len(c) - _hold(c, _MARKS)]
    return r, c.lstrip()


def _result(raw, thinking, tools, finished=True, llama=False):
    if tools is None:                  # /v1/completions: testo grezzo, intatto
        return "", raw, []
    if llama or _is_llama_raw(raw):
        if not finished:                # troncato dentro un segmento: niente tool call finche' non e' completo
            r, c = _split_llama(raw, False, tools)
            return r, c, []
        return _parse_llama(raw, tools)
    r, c = "", raw
    if thinking and "</think>" in raw:
        r, c = raw.split("</think>", 1)
    elif thinking and not finished:    # troncato dentro il ragionamento
        r, c = raw, ""
    c, calls = _extract_tool_calls(c, tools)
    return r.strip(), c, calls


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
    if not isinstance(tools, list) or body.get("tool_choice") == "none":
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
            _m_begin(len(prompt))
            res = await run_in_threadpool(_blocking, prompt, mt, temp, extra)
        except asyncio.CancelledError:
            # Client disconnesso (stop): ferma il daemon, poi il thread in threadpool
            # legge la riga "done" (finish_reason cancelled) e il protocollo resta allineato.
            _m_clear()
            _log("complete: client disconnect -> cancel")
            _cancel()
            raise
        except Exception as e:
            _m_clear()
            _log("complete engine error: %s" % str(e))
            return {"text": "ERR: " + str(e), "finish": "error", "tool_calls": [], "usage": _usage(0, 0.0, 0.0)}
    st = _Stop(stops)
    raw = st.feed(res.get("text", "")) + st.flush()
    finish = "stop" if st.hit else _finish(res.get("finish_reason"))
    thinking = prompt.endswith("<think>")
    reasoning, text, tool_calls = _result(raw, thinking, tools, finish != "length", llama=_is_llama_prompt(prompt))
    if tools is not None:
        _remember(prompt, raw, text, tool_calls)
    if tool_calls:
        finish = "tool_calls"
    pf = res.get("prefill_ms", 0.0)
    _m_end(len(prompt), res.get("tokens", 0), pf, res.get("decode_ms", 0.0), finish, res)
    _log("complete finish=%s tokens=%d prefill_ms=%.1f decode_ms=%.1f tool_calls=%d"
        % (finish, res.get("tokens", 0), pf, res.get("decode_ms", 0.0), len(tool_calls)))
    return {"text": text, "reasoning": reasoning, "finish": finish, "tool_calls": tool_calls,
            "usage": _usage(res.get("tokens", 0), pf, res.get("decode_ms", 0.0))}


async def _stream(prompt, mt, temp, stops, extra, tools=None):
    cid = "chatcmpl-" + uuid.uuid4().hex[:16]
    _log("stream prompt_chars=%d tools=%d max_tokens=%d temp=%.3f" % (len(prompt), len(tools or []), mt, temp))
    await _alock.acquire()
    it = None
    finished = False
    cancelled = False
    try:
        await run_in_threadpool(_start)
        it = _ask_stream(prompt, mt, temp, extra)
        _m_begin(len(prompt))
        yield _chunk(cid, [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])
        st = _Stop(stops)
        final = None
        n = 0
        raw = ""
        thinking = prompt.endswith("<think>")
        llama = _is_llama_prompt(prompt)
        sent = {"reasoning_content": 0, "content": 0}

        def deltas(last=False):
            r, c = _split(raw, thinking, tools, last, llama=llama)
            out = []
            for key, val in (("reasoning_content", r), ("content", c)):
                if len(val) > sent[key]:
                    out.append(_chunk(cid, [{"index": 0, "delta": {key: val[sent[key]:]}, "finish_reason": None}]))
                    sent[key] = len(val)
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
            raw += st.feed(obj.get("delta", ""))
            _m_tok()
            for ch in deltas():
                yield ch
            if st.hit:
                break
        raw += st.flush()
        for ch in deltas(True):
            yield ch
        f = final or {}
        fin = "stop" if st.hit else _finish(f.get("finish_reason"))
        reasoning, text, tool_calls = _result(raw, thinking, tools, fin != "length", llama=llama)
        _m_end(len(prompt), f.get("tokens", n), f.get("prefill_ms", 0.0), f.get("decode_ms", 0.0), fin, f)
        _remember(prompt, raw, text, tool_calls)
        # testo trattenuto per un marker che poi non era una chiamata valida: non perderlo
        shown = _split(raw, thinking, tools, True, llama=llama)[1]
        if not tool_calls and len(text) > len(shown):
            yield _chunk(cid, [{"index": 0, "delta": {"content": text[len(shown):]}, "finish_reason": None}])
        if tool_calls:
            fin = "tool_calls"
            yield _chunk(cid, [{"index": 0, "delta": {"tool_calls": [
                dict(tc, index=i) for i, tc in enumerate(tool_calls)]}, "finish_reason": None}])
        yield _chunk(cid, [{"index": 0, "delta": {}, "finish_reason": fin}])
        yield _chunk(cid, [], usage=_usage(f.get("tokens", n), f.get("prefill_ms", 0.0), f.get("decode_ms", 0.0)))
        yield "data: [DONE]\n\n"
    except Exception as e:
        yield _sse({"id": cid, "object": "chat.completion.chunk", "model": _MODEL_ID,
                    "choices": [], "finish_reason": "error",
                    "error": {"message": str(e), "type": "server_error"}})
        yield "data: [DONE]\n\n"
    finally:
        _m_clear()
        if it is not None and not finished:
            # Il client si e' disconnesso (pulsante Stop, tab chiusa): invia il cancel al daemon
            # e in thread fa il drain fino a {"done":true} per liberare il lock.
            cancelled = _cancel()
            threading.Thread(target=_drain, args=(it, asyncio.get_running_loop()), daemon=True).start()
        else:
            _alock.release()


from urllib.parse import urlparse
from fastapi import FastAPI, Request, Response, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

app = FastAPI()
# CORS: answers the browser's OPTIONS preflight (it was returning 405).
app.add_middleware(CORSMiddleware, allow_origins=_CORS, allow_methods=["*"],
                   allow_headers=["*"], expose_headers=["*"])
_STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
_ORIGINS = {o.strip() for o in os.environ.get("Q4_ORIGINS", "").split(",") if o.strip()}


def _origin_ok(headers):
    # Un sito qualsiasi aperto nel browser non deve poter leggere log, chat o lanciare tool: /api e /ws accettano solo la
    # stessa origine (o Q4_ORIGINS). Le richieste senza Origin (curl, app native) passano.
    o = headers.get("origin")
    if not o:
        return True
    n = urlparse(o).netloc
    return n == headers.get("host", "") or n in _ORIGINS or o in _ORIGINS


def _guard(request: Request):
    if not _origin_ok(request.headers):
        raise HTTPException(403, "origine non consentita (vedi Q4_ORIGINS)")


G = [Depends(_guard)]


def _page(name):
    # Le pagine HTML non vanno mai prese dalla cache del browser: una scheda con una versione
    # vecchia continuerebbe a fare polling su /api/stats invece di usare il WebSocket.
    return FileResponse(os.path.join(_STATIC, name), media_type="text/html",
                        headers={"Cache-Control": "no-store"})


@app.get("/", response_class=HTMLResponse)
def index():
    return _page("index.html")


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/static/{name:path}")
def static(name: str):
    path = os.path.join(_STATIC, name)
    if not os.path.isfile(path):
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(path)


# ---------------------------------------------------------------------------
# STATISTICHE HARDWARE: GPU (NVML), banda PCIe, CPU e RAM (psutil)
#   -> GET /api/stats (JSON) e GET /dashboard (static/dashboard.html)
#   pip install nvidia-ml-py psutil   (entrambi opzionali: senza, i campi mancanti sono null)
# ---------------------------------------------------------------------------
try:
    import pynvml as _nv
    _nv.nvmlInit()
except Exception:
    _nv = None
try:
    import psutil as _ps
    _ps.cpu_percent(None)                 # il primo giro azzera il contatore
    _ps.cpu_percent(None, percpu=True)
except Exception:
    _ps = None
_PCIE_LANE_GBS = {1: 0.25, 2: 0.5, 3: 0.985, 4: 1.969, 5: 3.938, 6: 7.563}   # GB/s per corsia e per direzione


def _q(fn, *a):
    try:
        return fn(*a)
    except Exception:
        return None


# Energia: un thread campiona la potenza ogni secondo anche a pagine chiuse e salva i totali nel database, cosi' i
# contatori sopravvivono ai riavvii. La CPU si legge da RAPL (Linux, spesso solo da root); senza RAPL conta solo la GPU.
_RAPL = _store.Rapl()
_EN = {"wh": {}, "cpu_wh": 0.0, "cpu_w": None, "since": time.time()}
_saved_en = _store.kv_get("energy")
if isinstance(_saved_en, dict):
    _EN["wh"] = {int(k): float(v) for k, v in (_saved_en.get("wh") or {}).items()}
    _EN["cpu_wh"] = float(_saved_en.get("cpu_wh") or 0.0)
    _EN["since"] = float(_saved_en.get("since") or _EN["since"])


def _energy_save():
    try:
        _store.kv_set("energy", {"wh": {str(k): v for k, v in _EN["wh"].items()}, "cpu_wh": _EN["cpu_wh"], "since": _EN["since"]})
    except Exception:
        pass


def _energy_loop():
    last_t, last_p, saved_t = None, {}, time.monotonic()
    while True:
        try:
            now = time.monotonic()
            cur = {}
            if _nv is not None:
                for i in range(_q(_nv.nvmlDeviceGetCount) or 0):
                    pw = _q(_nv.nvmlDeviceGetPowerUsage, _nv.nvmlDeviceGetHandleByIndex(i))   # mW
                    if pw is not None:
                        cur[i] = pw / 1000.0
            j = _RAPL.joules()
            if last_t is not None:
                dt = now - last_t
                for i, p in cur.items():
                    _EN["wh"][i] = _EN["wh"].get(i, 0.0) + (p + last_p.get(i, p)) / 2.0 * dt / 3600.0
                if j is not None and dt > 0:
                    _EN["cpu_wh"] += j / 3600.0
                    _EN["cpu_w"] = j / dt
            last_t, last_p = now, cur
            if now - saved_t > 30:
                saved_t = now
                _energy_save()
        except Exception:
            pass
        time.sleep(1.0)


threading.Thread(target=_energy_loop, daemon=True, name="q4-energy").start()
atexit.register(_energy_save)


def _gpu_stats():
    if _nv is None:
        return []
    out = []
    for i in range(_q(_nv.nvmlDeviceGetCount) or 0):
        h = _nv.nvmlDeviceGetHandleByIndex(i)
        name = _q(_nv.nvmlDeviceGetName, h)
        u, m = _q(_nv.nvmlDeviceGetUtilizationRates, h), _q(_nv.nvmlDeviceGetMemoryInfo, h)
        gen, wid = _q(_nv.nvmlDeviceGetCurrPcieLinkGeneration, h), _q(_nv.nvmlDeviceGetCurrPcieLinkWidth, h)
        gmax, wmax = _q(_nv.nvmlDeviceGetMaxPcieLinkGeneration, h), _q(_nv.nvmlDeviceGetMaxPcieLinkWidth, h)
        rx = _q(_nv.nvmlDeviceGetPcieThroughput, h, _nv.NVML_PCIE_UTIL_RX_BYTES)   # KB/s, host -> GPU
        tx = _q(_nv.nvmlDeviceGetPcieThroughput, h, _nv.NVML_PCIE_UTIL_TX_BYTES)   # KB/s, GPU -> host
        pw, pl = _q(_nv.nvmlDeviceGetPowerUsage, h), _q(_nv.nvmlDeviceGetEnforcedPowerLimit, h)   # mW
        out.append({
            "index": i,
            "name": name.decode() if isinstance(name, bytes) else name,
            "util": u.gpu if u else None, "mem_util": u.memory if u else None,
            "vram_used": m.used if m else None, "vram_total": m.total if m else None,
            "temp": _q(_nv.nvmlDeviceGetTemperature, h, _nv.NVML_TEMPERATURE_GPU),
            "fan": _q(_nv.nvmlDeviceGetFanSpeed, h),
            "power_w": pw / 1000 if pw is not None else None,
            "power_limit_w": pl / 1000 if pl is not None else None,
            "clock_sm": _q(_nv.nvmlDeviceGetClockInfo, h, _nv.NVML_CLOCK_SM),
            "energy_wh": _EN["wh"].get(i),
            "pcie": {"gen": gen, "width": wid, "gen_max": gmax, "width_max": wmax,
                     "rx_gbs": rx / 1e6 if rx is not None else None,
                     "tx_gbs": tx / 1e6 if tx is not None else None,
                     "max_gbs": round(_PCIE_LANE_GBS.get(gen, 0) * wid, 2) if gen and wid else None},
        })
    return out


def _cpu_stats():
    if _ps is None:
        return {}
    temp = None
    try:   # sensors_temperatures esiste solo su Linux/FreeBSD
        sensors = _ps.sensors_temperatures() if hasattr(_ps, "sensors_temperatures") else {}
        for k in ("coretemp", "k10temp", "zenpower", "cpu_thermal", "acpitz"):
            if sensors.get(k):
                temp = max(s.current for s in sensors[k])
                break
    except Exception:
        pass
    vm, fq = _ps.virtual_memory(), _q(_ps.cpu_freq)
    rss = None
    if _proc is not None and _proc.poll() is None:
        rss = _q(lambda: _ps.Process(_proc.pid).memory_info().rss)
    return {"util": _ps.cpu_percent(None), "cores": _ps.cpu_percent(None, percpu=True),
            "temp": temp, "freq": round(fq.current) if fq else None,
            "ram_used": vm.used, "ram_total": vm.total, "engine_rss": rss}


# ---- Metriche di generazione: token/s e prefill (alimentano /api/stats -> "gen") ----
from collections import deque
_MET = {"live": None, "reqs": deque(maxlen=120), "prev": (0, 0),
        "tot": {"requests": 0, "tokens": 0, "decode_ms": 0.0, "prefill_ms": 0.0,
                "in": 0, "cin": 0, "cout": 0, "inexact": 0}}
_MLOCK = threading.Lock()
_EST_CHARS_PER_TOK = 3.8   # il daemon non comunica i token del prompt: li stimiamo dai caratteri


def _m_begin(chars):
    with _MLOCK:
        _MET["live"] = {"t0": time.time(), "chars": chars, "tokens": 0, "ts": deque(maxlen=32)}


def _m_tok():
    now = time.time()
    with _MLOCK:
        if _MET["live"]:
            _MET["live"]["tokens"] += 1
            _MET["live"]["ts"].append(now)


def _m_clear():
    with _MLOCK:
        _MET["live"] = None


def _m_end(chars, tokens, prefill_ms, decode_ms, finish, f=None):
    f = f or {}
    pt = f.get("prompt_tokens") or f.get("prefill_tokens") or f.get("n_prompt")   # se un domani il daemon li invia
    exact = bool(pt)
    pt = pt or max(1, round(chars / _EST_CHARS_PER_TOK))
    # Cache: "cached_tokens" = prefisso riusato dal daemon. Si divide in cache input (token del prompt
    # precedente) e cache output (risposta del modello gia' in cache). Senza il dato (motore vecchio) vale 0.
    ct = f.get("cached_tokens")
    cache_known = ct is not None
    ct = max(0, min(int(ct or 0), pt))
    with _MLOCK:
        prev_p, prev_g = _MET["prev"]
        cout = max(0, min(ct - prev_p, prev_g))
        cin, fresh = ct - cout, pt - ct
        _MET["prev"] = (pt, tokens)
        _MET["reqs"].append({"in": fresh, "cin": cin, "out": tokens, "cout": cout,
            "tokens": tokens, "prefill_ms": prefill_ms, "decode_ms": decode_ms,
            "tps": tokens / (decode_ms / 1000) if decode_ms > 0 and tokens else None,
            "prompt_chars": chars, "prompt_tokens": pt, "prompt_exact": exact,
            "pf_tps": pt / (prefill_ms / 1000) if prefill_ms > 0 else None, "finish": finish,
            "ctx": pt + tokens, "ek": f.get("experts_k"), "el": f.get("layers"), "en": f.get("experts_total"),
            "eu": f.get("experts_uniq"), "et": f.get("experts_tokens")})
        t = _MET["tot"]
        t["requests"] += 1
        t["tokens"] += tokens
        t["decode_ms"] += decode_ms
        t["prefill_ms"] += prefill_ms
        t["in"] += fresh
        t["cin"] += cin
        t["cout"] += cout
        if not (exact and cache_known):
            t["inexact"] += 1
        _MET["live"] = None
    try:
        _store.add_request({"chat_id": _CHAT_CTX.get(), "tokens": tokens, "prefill_ms": prefill_ms, "decode_ms": decode_ms,
                            "prompt_chars": chars, "prompt_tokens": pt, "exact": exact and cache_known,
                            "in": fresh, "cin": cin, "cout": cout, "finish": finish})
    except Exception as e:
        _log("db: request not saved: %s" % e)


def _met_load():
    # al riavvio riprende i totali e le ultime richieste dal database
    try:
        rows, tot = _store.recent_requests(120), _store.request_totals()
    except Exception as e:
        _log("db: cannot load requests: %s" % e)
        return
    with _MLOCK:
        for r in rows:
            _MET["reqs"].append({
                "tokens": r["tokens"], "prefill_ms": r["prefill_ms"], "decode_ms": r["decode_ms"],
                "tps": r["tokens"] / (r["decode_ms"] / 1000) if r["decode_ms"] > 0 and r["tokens"] else None,
                "prompt_chars": r["prompt_chars"], "prompt_tokens": r["prompt_tokens"], "prompt_exact": bool(r["exact"]),
                "pf_tps": r["prompt_tokens"] / (r["prefill_ms"] / 1000) if r["prefill_ms"] > 0 else None,
                "finish": r["finish"], "in": r["fresh"], "cin": r["cin"], "out": r["tokens"], "cout": r["cout"]})
        if rows:
            _MET["prev"] = (rows[-1]["prompt_tokens"], rows[-1]["tokens"])
        t = _MET["tot"]
        t.update(requests=tot["requests"], tokens=tot["tokens"], decode_ms=tot["decode_ms"], prefill_ms=tot["prefill_ms"],
                 **{"in": tot["fresh"], "cin": tot["cin"], "cout": tot["cout"], "inexact": tot["inexact"]})


def _met_snapshot():
    now = time.time()
    with _MLOCK:
        L, R, T = _MET["live"], list(_MET["reqs"]), dict(_MET["tot"])
        live = None
        if L:
            ts = list(L["ts"])
            rate = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0] else None
            if ts and now - ts[-1] > 2:
                rate = 0.0   # nessun token da piu' di 2 s
            live = {"phase": "decode" if ts else "prefill", "tokens": L["tokens"], "elapsed": now - L["t0"], "tps": rate}
    rates = [r["tps"] for r in R if r["tps"]]
    pf = [r["prefill_ms"] for r in R]
    last = R[-1] if R else {}
    busy = T["prefill_ms"] + T["decode_ms"]
    return {
        "live": live,
        "total": {"requests": T["requests"], "tokens": T["tokens"]},
        "tps": {"last": last.get("tps"), "best": max(rates) if rates else None, "worst": min(rates) if rates else None,
                "avg": T["tokens"] / (T["decode_ms"] / 1000) if T["decode_ms"] > 0 else None},
        "prefill": {"last": last.get("prefill_ms"), "avg": sum(pf) / len(pf) if pf else None,
                    "min": min(pf) if pf else None, "max": max(pf) if pf else None,
                    "share": T["prefill_ms"] / busy if busy > 0 else None,
                    "prompt_tokens": last.get("prompt_tokens"), "exact": last.get("prompt_exact", False),
                    "tps": last.get("pf_tps"), "chars": last.get("prompt_chars")},
        "tokens": {"in": T["in"], "out": T["tokens"], "cin": T["cin"], "cout": T["cout"],
                   "exact": T["requests"] > 0 and T["inexact"] == 0},
        "cost_hist": [[r["in"], r["cin"], r["out"], r["cout"]] for r in R],
        "recent": [{"tps": r["tps"], "prefill_ms": r["prefill_ms"], "tokens": r["tokens"],
                    "ctx": r.get("ctx"), "pt": r.get("prompt_tokens")} for r in R[-30:]],
        "ctx": {"total": _CTX, "used": last.get("ctx"), "prompt": last.get("prompt_tokens"), "out": last.get("tokens"),
                "exact": last.get("prompt_exact", False)},
        "experts": next(({"k": r["ek"], "layers": r.get("el"), "total": r.get("en"), "uniq": r.get("eu"), "tokens": r.get("et")}
                         for r in reversed(R) if r.get("ek") or r.get("el")), None),
    }


_SNAP = {"t": 0.0, "v": None}
_SNAPLOCK = threading.Lock()


def _snapshot():
    # Una sola lettura NVML/psutil al secondo, condivisa da tutti i client (cpu_percent misura
    # l'intervallo dall'ultima chiamata: piu' client in parallelo lo falserebbero).
    with _SNAPLOCK:
        now = time.time()
        if _SNAP["v"] is None or now - _SNAP["t"] > 0.8:
            _SNAP["v"] = {"t": now, "since": _EN["since"],
                          "rapl": ({"power_w": _EN["cpu_w"], "energy_wh": _EN["cpu_wh"]} if _RAPL.available else None),
                          "nvml": _nv is not None, "psutil": _ps is not None,
                          "gpus": _gpu_stats(), "cpu": _cpu_stats(), "gen": _met_snapshot()}
            _SNAP["t"] = now
        return _SNAP["v"]


_met_load()


@app.get("/api/stats", dependencies=G)
async def api_stats():
    # Resta disponibile come ripiego se il WebSocket non si apre.
    snap = await run_in_threadpool(_snapshot)
    return JSONResponse(snap, headers={"Cache-Control": "no-store"})


from fastapi import WebSocket, WebSocketDisconnect


async def _idle(ws, secs):
    # Aspetta secs secondi restando in ascolto: alza WebSocketDisconnect se il client chiude.
    try:
        await asyncio.wait_for(ws.receive_text(), secs)
    except asyncio.TimeoutError:
        pass


@app.websocket("/ws/stats")
async def ws_stats(ws: WebSocket):
    if not _origin_ok(ws.headers):
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        while True:
            snap = await run_in_threadpool(_snapshot)
            await ws.send_text(json.dumps(snap))
            await _idle(ws, 1.0)
    except (WebSocketDisconnect, RuntimeError):
        pass
    except Exception as e:
        _log("ws/stats closed: %s" % e)


@app.websocket("/ws/logs")
async def ws_logs(ws: WebSocket):
    if not _origin_ok(ws.headers):
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        after = int(ws.query_params.get("after", "0"))
    except ValueError:
        after = 0
    try:
        await ws.send_json({"t": "hello", "file": _LOG})
        if after > _LOGSEQ:          # il server e' ripartito: la numerazione non coincide piu'
            await ws.send_json({"t": "reset"})
            after = 0
        while True:
            if _LOGSEQ > after:
                with _LOGLOCK:
                    new = [(n, l) for n, l in _LOGBUF if n > after]
                for i in range(0, len(new), 500):
                    ch = new[i:i + 500]
                    await ws.send_json({"t": "lines", "seq": ch[-1][0], "lines": [l for _, l in ch]})
                if new:
                    after = new[-1][0]
            await _idle(ws, 0.25)
    except (WebSocketDisconnect, RuntimeError):
        pass
    except Exception as e:
        _log("ws/logs closed: %s" % e)


@app.get("/logs", response_class=HTMLResponse)
def logs_page(request: Request):
    # nell'iframe (?embed=1) la pagina da sola, altrimenti l'app con la scheda gia' aperta: /logs funziona anche aprendolo direttamente
    return _page("logs.html" if "embed" in request.query_params else "index.html")


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard(request: Request):
    # nell'iframe (?embed=1) la pagina da sola, altrimenti l'app con la scheda gia' aperta: /dashboard funziona anche aprendolo direttamente
    return _page("dashboard.html" if "embed" in request.query_params else "index.html")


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


@app.post("/v1/cancel")
async def cancel():
    # Endpoint esplicito di stop: invia {"cancel":true} al daemon (q4_serve lo riconosce dal
    # reader thread di stdin). Utile per zoocode/client che vogliono fermare la generazione
    # senza disconnettere la richiesta HTTP in streaming.
    ok = await run_in_threadpool(_cancel)
    return {"ok": ok, "cancelled": ok}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    _log("POST /v1/chat/completions")
    body = await request.json()
    mt, temp, stops, extra, tools = _opts(body)
    # tools go through _chat_to_prompt: the block is byte-stable -> the daemon keeps it in
    # the KV cache and only prefills the new tail, not the whole growing context.
    kw = body.get("chat_template_kwargs") or {}
    effort = body.get("reasoning_effort") or kw.get("reasoning_effort") or "high"
    if kw.get("enable_thinking") is False or effort in ("off", "none"):
        effort = "off"
    elif effort not in ("low", "high", "xhigh"):
        effort = "high"
    prompt = _chat_to_prompt(body.get("messages", []), tools, effort)
    if body.get("stream"):
        return StreamingResponse(_stream(prompt, mt, temp, stops, extra, tools),
                                 media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    r = await _complete(prompt, mt, temp, stops, extra, tools)
    if r["finish"] == "error":   # es. prompt piu' lungo di Q4_CTX: errore HTTP, non una finta risposta
        return JSONResponse({"error": {"message": r["text"], "type": "server_error"}}, status_code=500)
    msg = {"role": "assistant", "content": r["text"]}
    if r.get("reasoning"):
        msg["reasoning_content"] = r["reasoning"]
    if r.get("tool_calls"):
        msg["tool_calls"] = r["tool_calls"]
    return {"id": "chatcmpl-" + uuid.uuid4().hex[:16], "object": "chat.completion",
            "created": int(time.time()), "model": _MODEL_ID,
            "choices": [{"index": 0, "finish_reason": r["finish"], "message": msg}],
            "usage": r["usage"]}

# ===========================================================================
# CRONOLOGIA (SQLite), GENERAZIONE IN BACKGROUND, FILE E MCP
#   Una risposta e' un "run" che vive sul server: non dipende dalla pagina. Il browser si collega a /ws/runs/<id> e puo'
#   scollegarsi (ricarica, cambio dispositivo) e riagganciarsi ripartendo da qualunque evento.
# ===========================================================================
import functools
from starlette.responses import FileResponse as _FR

_MCPM = _mcp.Manager(os.environ.get("Q4_MCP_CONFIG", os.path.join(_store.DATA, "mcp.json")), _store)
atexit.register(_MCPM.close_all)
_MAX_ROUNDS = int(os.environ.get("Q4_MAX_TOOL_ROUNDS", "8"))
_APPROVAL_S = float(os.environ.get("Q4_APPROVAL_TIMEOUT", "600"))
_MAX_UP = int(float(os.environ.get("Q4_MAX_UPLOAD_MB", "256")) * 1048576)
_VISION_URL = os.environ.get("Q4_VISION_URL", "").rstrip("/")
_VISION_MODEL = os.environ.get("Q4_VISION_MODEL", "")
_VISION_KEY = os.environ.get("Q4_VISION_KEY", "")
_THINK_RE = re.compile(r"<think>[\s\S]*?(</think>|$)")
_EFFORTS = ("off", "low", "high", "xhigh")


class _Run:
    def __init__(self, chat_id, base):
        self.id = uuid.uuid4().hex[:12]
        self.chat_id = chat_id
        self.base = base            # ultimo id di messaggio gia' nel database quando il run parte
        self.events = []
        self.status = "running"
        self.cancelled = False
        self.approvals = {}
        self.t_end = None
        self.task = None

    def emit(self, **ev):
        ev["ts"] = round(time.time(), 3)            # il browser ricava da qui i token al secondo, anche dopo un ricollegamento
        self.events.append(ev)


_RUNS = {}
_ACTIVE = {}                        # chat_id -> run id


def _prune_runs():
    now = time.time()
    for rid, r in list(_RUNS.items()):
        if r.t_end and now - r.t_end > 600:
            _RUNS.pop(rid, None)


# ---------------------------------------------------------------- allegati -> testo per il modello
def _caption(row):
    if row.get("caption"):
        return row["caption"]
    if not _VISION_URL:
        return None
    try:
        with open(_store.file_path(row["id"]), "rb") as fh:
            b64 = base64.b64encode(fh.read()).decode()
        body = {"model": _VISION_MODEL or "default", "max_tokens": 400, "temperature": 0,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "Descrivi questa immagine in modo dettagliato e fedele, in italiano. Trascrivi ogni testo visibile."},
                    {"type": "image_url", "image_url": {"url": "data:%s;base64,%s" % (row["mime"], b64)}}]}]}
        h = {"Content-Type": "application/json"}
        if _VISION_KEY:
            h["Authorization"] = "Bearer " + _VISION_KEY
        req = urllib.request.Request(_VISION_URL + "/chat/completions", data=json.dumps(body).encode(), headers=h, method="POST")
        with urllib.request.urlopen(req, timeout=180) as r:
            txt = (json.loads(r.read())["choices"][0]["message"]["content"] or "").strip()
        _store.set_caption(row["id"], txt)
        return txt
    except Exception as e:
        return "(descrizione non riuscita: %s)" % e


def _attach_text(files):
    out = []
    for f in files or []:
        row = _store.get_file(f.get("id", ""))
        if not row:
            continue
        name, kind = row["name"], row["kind"]
        if kind == "text":
            try:
                with open(_store.file_path(row["id"]), "r", encoding="utf-8", errors="replace") as fh:
                    txt = fh.read(60001)
            except OSError:
                continue
            cut = len(txt) > 60000
            out.append("[File «%s»]\n%s%s" % (name, txt[:60000], "\n[... troncato]" if cut else ""))
        elif kind == "image":
            cap = _caption(row)
            out.append("[Immagine «%s»: %s]" % (name, cap) if cap else
                       "[Immagine «%s» allegata, ma questo modello non può vedere le immagini]" % name)
        elif kind == "video":
            frames = _store.frames_of(row["id"])
            caps = [_caption(fr) for fr in frames] if _VISION_URL else []
            if caps:
                out.append("[Video «%s», %d fotogrammi in ordine: %s]" % (
                    name, len(caps), " ".join("%d) %s" % (i + 1, c) for i, c in enumerate(caps))))
            else:
                out.append("[Video «%s» allegato, ma questo modello non può vedere i video]" % name)
    return "\n\n".join(out)


def _data_url(row):
    # immagine -> data URL per i modelli esterni che la vedono; troppo grande = esclusa
    path = _store.file_path(row["id"])
    if os.path.getsize(path) > 15 * 1048576:
        return None
    with open(path, "rb") as fh:
        return "data:%s;base64,%s" % (row["mime"], base64.b64encode(fh.read()).decode())


def _native_parts(files):
    # Per un modello esterno con visione: testo dei file + immagini vere (i video come fotogrammi in ordine).
    notes, imgs = [], []
    for f in files or []:
        row = _store.get_file(f.get("id", ""))
        if not row:
            continue
        if row["kind"] == "text":
            t = _attach_text([f])
            if t:
                notes.append(t)
        elif row["kind"] == "image":
            u = _data_url(row)
            if u:
                imgs.append(u)
                notes.append("[Immagine «%s» allegata]" % row["name"])
            else:
                notes.append("[Immagine «%s» troppo grande (oltre 15 MB), non inviata]" % row["name"])
        elif row["kind"] == "video":
            us = [u for u in (_data_url(fr) for fr in _store.frames_of(row["id"])) if u]
            if us:
                imgs += us
                notes.append("[Video «%s»: seguono %d fotogrammi in ordine temporale]" % (row["name"], len(us)))
            else:
                notes.append("[Video «%s» allegato, ma non è stato possibile estrarne i fotogrammi]" % row["name"])
    return "\n\n".join(notes), imgs


def _db_to_oai(chat_id, system, native=False):
    # Messaggi del database -> formato OpenAI per _chat_to_prompt. Il testo grezzo salvato ("_raw") riproduce byte per
    # byte quanto generato, cosi' il daemon riusa la cache anche dopo un riavvio del server.
    msgs = [{"role": "system", "content": system}] if system else []
    for m in _store.messages(chat_id):
        if m["role"] == "user":
            if native and m["files"]:
                note, imgs = _native_parts(m["files"])
                txt = (m["content"] + "\n\n" + note).strip() if note else m["content"]
                if imgs:
                    msgs.append({"role": "user", "content": [{"type": "text", "text": txt or " "}] +
                                 [{"type": "image_url", "image_url": {"url": u}} for u in imgs]})
                else:
                    msgs.append({"role": "user", "content": txt})
                continue
            note = _attach_text(m["files"])
            msgs.append({"role": "user", "content": (m["content"] + "\n\n" + note).strip() if note else m["content"]})
        elif m["role"] == "assistant":
            o = {"role": "assistant", "content": _THINK_RE.sub("", m["content"]).strip(), "_raw": m["raw"]}
            if m["tool_calls"]:
                o["tool_calls"] = m["tool_calls"]
            msgs.append(o)
        elif m["role"] == "tool":
            msgs.append({"role": "tool", "content": m["content"], "tool_call_id": m.get("tool_call_id") or ""})
    return msgs


# ---------------------------------------------------------------- generazione
async def _remote_stream(msgs, up, mt, temp, stops, extra, tools, eff):
    # Modello esterno compatibile OpenAI: stessi chunk SSE del motore locale, cosi' _gen_round non cambia.
    body = {"model": up.get("model") or "default", "messages": msgs, "stream": True, "temperature": temp,
            "stream_options": {"include_usage": True}}
    if mt and mt < _CTX:
        body["max_tokens"] = mt
    if stops:
        body["stop"] = stops
    if tools:
        body["tools"] = tools
    if eff in ("low", "high", "xhigh"):
        body["reasoning_effort"] = "high" if eff == "xhigh" else eff
    for k in ("top_p", "frequency_penalty", "presence_penalty", "seed"):
        if extra.get(k) is not None:
            body[k] = extra[k]
    h = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if up.get("key"):
        h["Authorization"] = "Bearer " + up["key"]
    url = up["url"].rstrip("/")
    url = url if url.endswith("/chat/completions") else url + "/chat/completions"
    resp = None
    try:
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=h, method="POST")
        try:
            resp = await run_in_threadpool(urllib.request.urlopen, req, None, 600)
        except urllib.error.HTTPError as e:
            if e.code in (400, 404, 422) and "stream_options" in body:
                # alcuni server non conoscono stream_options: riprovo senza
                del body["stream_options"]
                req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=h, method="POST")
                try:
                    resp = await run_in_threadpool(urllib.request.urlopen, req, None, 600)
                except urllib.error.HTTPError as e2:
                    raise RuntimeError("Modello esterno (%s): HTTP %d %s" % (url, e2.code, e2.read(400).decode("utf-8", "replace")))
            else:
                raise RuntimeError("Modello esterno (%s): HTTP %d %s" % (url, e.code, e.read(400).decode("utf-8", "replace")))
        if resp.headers.get_content_type() != "text/event-stream":
            # il server non fa streaming: risposta unica
            j = json.loads(await run_in_threadpool(resp.read))
            ch = (j.get("choices") or [{}])[0]
            ms = ch.get("message") or {}
            r = ms.get("reasoning_content") or ms.get("reasoning")
            if r:
                yield _sse({"choices": [{"index": 0, "delta": {"reasoning_content": r}}]})
            if ms.get("content"):
                yield _sse({"choices": [{"index": 0, "delta": {"content": ms["content"]}}]})
            tcs = [dict(t, id=t.get("id") or "call_" + uuid.uuid4().hex[:8]) for t in ms.get("tool_calls") or []]
            if tcs:
                yield _sse({"choices": [{"index": 0, "delta": {"tool_calls": tcs}}]})
            yield _sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if tcs else "stop"}]})
            u = j.get("usage") or {}
            yield _sse({"choices": [], "usage": {"completion_tokens": u.get("completion_tokens", 0), "prefill_ms": 0, "decode_ms": 0}})
            return
        calls = {}
        usage = None
        fin = None
        it = iter(resp)
        while True:
            ln = await run_in_threadpool(next, it, None)
            if ln is None:
                break
            ln = ln.decode("utf-8", "replace").strip()
            if not ln.startswith("data:"):
                continue
            d = ln[5:].strip()
            if d == "[DONE]":
                break
            try:
                j = json.loads(d)
            except ValueError:
                continue
            if j.get("error"):
                raise RuntimeError("Modello esterno: %s" % (j["error"].get("message") if isinstance(j["error"], dict) else j["error"]))
            if j.get("usage"):
                usage = j["usage"]
            for ch in j.get("choices") or []:
                dl = ch.get("delta") or {}
                r = dl.get("reasoning_content") or dl.get("reasoning")
                if r:
                    yield _sse({"choices": [{"index": 0, "delta": {"reasoning_content": r}}]})
                if dl.get("content"):
                    yield _sse({"choices": [{"index": 0, "delta": {"content": dl["content"]}}]})
                for f in dl.get("tool_calls") or []:
                    c = calls.setdefault(f.get("index", 0), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    if f.get("id"):
                        c["id"] = f["id"]
                    fn = f.get("function") or {}
                    c["function"]["name"] += fn.get("name") or ""
                    c["function"]["arguments"] += fn.get("arguments") or ""
                if ch.get("finish_reason"):
                    fin = ch["finish_reason"]
        if calls:
            tc = [dict(c, id=c["id"] or "call_" + uuid.uuid4().hex[:8]) for _, c in sorted(calls.items())]
            yield _sse({"choices": [{"index": 0, "delta": {"tool_calls": tc}}]})
            fin = "tool_calls"
        yield _sse({"choices": [{"index": 0, "delta": {}, "finish_reason": fin or "stop"}]})
        u = usage or {}
        yield _sse({"choices": [], "usage": {"completion_tokens": u.get("completion_tokens", 0), "prefill_ms": 0, "decode_ms": 0}})
    except Exception as e:
        yield _sse({"error": {"message": str(e)}})
    finally:
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass


async def _gen_round(run, agen):
    acc = {"r": "", "c": "", "calls": [], "usage": None, "finish": None, "err": None}
    # Upstream raw in formato Llama (to=self/commentary/tool/user): si bufferizza finche' non si capisce
    # il formato, poi si emettono solo i segmenti completati (ragionamento e testo visibile).
    llama_mode, llama_buf, llama_sent = None, "", {"r": 0, "c": 0}

    def llama_emit(final=False):
        r, c = _split_llama(llama_buf, final, None)
        if len(r) > llama_sent["r"]:
            run.emit(t="d", k="r", s=r[llama_sent["r"]:])
            llama_sent["r"] = len(r)
        if len(c) > llama_sent["c"]:
            run.emit(t="d", k="c", s=c[llama_sent["c"]:])
            llama_sent["c"] = len(c)

    try:
        async for chunk in agen:
            if run.cancelled:
                break
            for line in chunk.split("\n"):
                if not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if not d or d == "[DONE]":
                    continue
                try:
                    j = json.loads(d)
                except ValueError:
                    continue
                if j.get("error"):
                    acc["err"] = (j["error"] or {}).get("message", "errore del motore")
                    continue
                if j.get("usage") and not j.get("choices"):
                    acc["usage"] = j["usage"]
                    continue
                ch = (j.get("choices") or [{}])[0]
                dl = ch.get("delta") or {}
                if dl.get("reasoning_content"):
                    acc["r"] += dl["reasoning_content"]
                    run.emit(t="d", k="r", s=dl["reasoning_content"])
                if dl.get("content"):
                    if llama_mode is None:
                        llama_buf += dl["content"]
                        if _is_llama_raw(llama_buf):
                            llama_mode = True
                            llama_emit()
                        elif len(llama_buf) > 64:
                            llama_mode = False
                            acc["c"] += llama_buf
                            run.emit(t="d", k="c", s=llama_buf)
                            llama_buf = ""
                    elif llama_mode:
                        llama_buf += dl["content"]
                        llama_emit()
                    else:
                        acc["c"] += dl["content"]
                        run.emit(t="d", k="c", s=dl["content"])
                if dl.get("tool_calls"):
                    acc["calls"] = [{k: v for k, v in tc.items() if k != "index"} for tc in dl["tool_calls"]]
                if ch.get("finish_reason"):
                    acc["finish"] = ch["finish_reason"]
    finally:
        await agen.aclose()
    if llama_mode:
        llama_emit(True)
        r, c = _split_llama(llama_buf, True, None)
        acc["c"] = c
        if r:
            acc["r"] = (acc["r"] + "\n\n" + r).strip() if acc["r"] else r
        if not acc["calls"]:
            acc["calls"] = _parse_llama(llama_buf, None)[2]
    elif llama_mode is None and llama_buf:
        # Formato mai rilevato (risposta corta): il buffer e' testo normale, non va perso.
        acc["c"] += llama_buf
        run.emit(t="d", k="c", s=llama_buf)
    return acc


async def _exec_tool(run, chat_id, tc, mcp_map):
    f = tc.get("function") or {}
    name, cid = f.get("name", ""), tc.get("id") or "call_" + uuid.uuid4().hex[:8]
    args = _json_args(f.get("arguments", "{}"))
    ok, text, denied = False, "", False
    if name in mcp_map:
        server, tool = mcp_map[name]
        allow = server in _MCPM.auto()
        if not allow:
            fut = asyncio.get_running_loop().create_future()
            run.approvals[cid] = fut
            run.emit(t="approve", id=cid, name=name, server=server, tool=tool, args=args)
            try:
                allow = await asyncio.wait_for(fut, _APPROVAL_S)
            except asyncio.TimeoutError:
                allow, denied, text = False, True, "Nessuna risposta entro il tempo massimo: esecuzione negata."
            finally:
                run.approvals.pop(cid, None)
        if allow:
            run.emit(t="running", id=cid, name=name)
            ok, text = await run_in_threadpool(_MCPM.call, server, tool, args)
        else:
            denied = True
            if not text:
                text = "Esecuzione negata dall'utente."
    else:
        text = "La funzione «%s» non può essere eseguita da questo server." % name
    _store.add_message(chat_id, "tool", text, tool_call_id=cid, name=name, stats={"ok": ok, "denied": denied})
    run.emit(t="tool", id=cid, name=name, ok=ok, denied=denied, s=text)


async def _run_job(run, chat_id, opts, effort, mcp_names, system, upstream=None, mcp_off=None):
    _CHAT_CTX.set(chat_id)
    finish = "stop"
    try:
        user_tools = opts.get("tools") if isinstance(opts.get("tools"), list) else []
        mcp_tools, mcp_map = ([], {})
        if mcp_names:
            mcp_tools, mcp_map = await run_in_threadpool(_MCPM.tools, mcp_names)
            if mcp_off:                    # strumenti che l'utente ha escluso dall'elenco del server
                mcp_map = {k: v for k, v in mcp_map.items() if v[1] not in (mcp_off.get(v[0]) or [])}
                mcp_tools = [t for t in mcp_tools if t["function"]["name"] in mcp_map]
            missing = [n for n in mcp_names if n not in {v[0] for v in mcp_map.values()}]
            if missing:
                run.emit(t="note", s="Server MCP non raggiungibili: " + ", ".join(missing))
        tools = [t for t in user_tools if isinstance(t, dict)] + mcp_tools
        mt, temp, stops, extra, _t = _opts(opts)
        eff = effort if effort in _EFFORTS else "high"
        rounds = 0
        while True:
            has_files = any(m["files"] for m in _store.messages(chat_id) if m["role"] == "user")
            if has_files and _VISION_URL and not upstream:
                run.emit(t="status", s="Descrivo gli allegati…")
            msgs = await run_in_threadpool(_db_to_oai, chat_id, system, bool(upstream))
            run.emit(t="start")
            t0 = time.time()
            if upstream:
                oai = [{k: v for k, v in m.items() if k != "_raw"} for m in msgs]
                acc = await _gen_round(run, _remote_stream(oai, upstream, mt, temp, stops, extra, tools, eff))
            else:
                prompt = _chat_to_prompt(msgs, tools, eff)
                acc = await _gen_round(run, _stream(prompt, mt, temp, stops, extra, tools))
            if acc["err"]:
                run.emit(t="error", s=acc["err"])
                run.status = "error"
                return
            content = ("<think>%s</think>" % acc["r"] if acc["r"] else "") + acc["c"]
            u = acc["usage"] or {}
            stats = {"tok": u.get("completion_tokens", 0), "prefill_ms": u.get("prefill_ms", 0), "decode_ms": u.get("decode_ms", 0),
                     "s": round(time.time() - t0, 1), "effort": eff, "cancelled": run.cancelled}
            if not content.strip() and not acc["calls"]:
                finish = "cancelled" if run.cancelled else "empty"
                break
            raw = None if upstream else _RAW.get((acc["c"].strip(), _render_calls(acc["calls"])))
            mid = _store.add_message(chat_id, "assistant", content, raw=raw, tool_calls=acc["calls"] or None, stats=stats)
            run.emit(t="msg", id=mid, stats=stats, calls=acc["calls"])
            if run.cancelled:
                finish = "cancelled"
                break
            if not acc["calls"]:
                break
            if rounds >= _MAX_ROUNDS:
                finish = "tool_limit"
                run.emit(t="note", s="Raggiunto il limite di %d giri di strumenti." % _MAX_ROUNDS)
                break
            for tc in acc["calls"]:
                await _exec_tool(run, chat_id, tc, mcp_map)
                if run.cancelled:
                    break
            rounds += 1
        run.emit(t="done", finish=finish)
    except asyncio.CancelledError:
        run.emit(t="error", s="Interrotto")
        run.status = "error"
        raise
    except Exception as e:
        _log("run %s failed: %s" % (run.id, e))
        run.emit(t="error", s=str(e))
        run.status = "error"
    finally:
        if run.status == "running":
            run.status = "done"
        run.t_end = time.time()
        if _ACTIVE.get(chat_id) == run.id:
            _ACTIVE.pop(chat_id, None)
        for fut in list(run.approvals.values()):
            if not fut.done():
                fut.set_result(False)


# ---------------------------------------------------------------- API: chat
@app.get("/api/capabilities", dependencies=G)
def api_caps():
    return {"vision": bool(_VISION_URL), "max_upload_mb": _MAX_UP // 1048576, "efforts": list(_EFFORTS)}


@app.get("/api/chats", dependencies=G)
async def api_chats(q: str = ""):
    return {"chats": await run_in_threadpool(_store.search_chats, q) if q.strip() else await run_in_threadpool(_store.list_chats),
            "active": list(_ACTIVE)}


@app.post("/api/chats", dependencies=G)
async def api_chat_new(request: Request):
    try:
        body = await request.json()
    except ValueError:
        body = {}
    c = _store.create_chat(str(body.get("title") or "")[:120], body.get("effort") or "", body.get("mcp") or [])
    for m in body.get("messages") or []:               # importazione della vecchia cronologia del browser
        if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
            _store.add_message(c["id"], m["role"], m["content"])
    return _store.get_chat(c["id"])


@app.get("/api/chats/{cid}", dependencies=G)
def api_chat(cid: str):
    c = _store.get_chat(cid)
    if not c:
        raise HTTPException(404, "chat non trovata")
    rid = _ACTIVE.get(cid)
    run = _RUNS.get(rid) if rid else None
    return {"chat": c, "messages": _store.messages(cid), "run": {"id": run.id, "base": run.base} if run else None}


@app.patch("/api/chats/{cid}", dependencies=G)
async def api_chat_patch(cid: str, request: Request):
    if not _store.get_chat(cid):
        raise HTTPException(404, "chat non trovata")
    b = await request.json()
    title = b.get("title")
    eff = b.get("effort")
    return _store.update_chat(cid, title=str(title)[:120] if isinstance(title, str) else None, pinned=b.get("pinned"),
                              effort=eff if eff in _EFFORTS + ("",) else None,
                              mcp=[str(x) for x in b["mcp"]] if isinstance(b.get("mcp"), list) else None)


@app.delete("/api/chats/{cid}", dependencies=G)
def api_chat_del(cid: str):
    if cid in _ACTIVE:
        raise HTTPException(409, "risposta in corso")
    for fid in _store.delete_chat(cid):
        try:
            os.remove(_store.file_path(fid))
        except OSError:
            pass
    return {"ok": True}


@app.post("/api/chats/{cid}/send", dependencies=G)
async def api_send(cid: str, request: Request):
    chat = _store.get_chat(cid)
    if not chat:
        raise HTTPException(404, "chat non trovata")
    if cid in _ACTIVE:
        raise HTTPException(409, "c'è già una risposta in corso")
    b = await request.json()
    text = str(b.get("text") or "").strip()
    if b.get("regenerate"):
        _store.delete_messages_after_last_user(cid)
    elif text or b.get("files"):
        fl = []
        for fid in b.get("files") or []:
            r = _store.get_file(str(fid))
            if r and r["chat_id"] == cid and r["kind"] in ("image", "video", "text"):
                fl.append({"id": r["id"], "name": r["name"], "mime": r["mime"], "kind": r["kind"], "size": r["size"]})
        _store.add_message(cid, "user", text, files=fl)
        if not chat["title"]:
            t = (text or (fl[0]["name"] if fl else "")).splitlines()[0][:48] if (text or fl) else ""
            _store.update_chat(cid, title=t or "Nuova chat")
    else:
        raise HTTPException(400, "messaggio vuoto")
    eff = b.get("effort") if b.get("effort") in _EFFORTS else ""
    mcp_names = [str(x) for x in (b.get("mcp") or [])]
    _store.update_chat(cid, effort=eff, mcp=mcp_names)
    msgs = _store.messages(cid)
    _prune_runs()
    run = _Run(cid, msgs[-1]["id"] if msgs else 0)
    _RUNS[run.id] = run
    _ACTIVE[cid] = run.id
    opts = b.get("opts") if isinstance(b.get("opts"), dict) else {}
    off = {str(k): [str(x) for x in v] for k, v in (b.get("mcp_off") or {}).items() if isinstance(v, list)} \
        if isinstance(b.get("mcp_off"), dict) else {}
    u = b.get("upstream") if isinstance(b.get("upstream"), dict) else {}
    up = {"url": str(u.get("url") or "").strip(), "key": str(u.get("key") or "").strip(), "model": str(u.get("model") or "").strip()} \
        if str(u.get("url") or "").strip().lower().startswith(("http://", "https://")) else None
    run.task = asyncio.create_task(_run_job(run, cid, opts, eff, mcp_names, str(b.get("system") or "").strip(), up, off))
    return {"run": run.id, "base": run.base, "chat": _store.get_chat(cid)}


@app.post("/api/runs/{rid}/cancel", dependencies=G)
async def api_run_cancel(rid: str):
    run = _RUNS.get(rid)
    if not run:
        raise HTTPException(404, "run non trovato")
    run.cancelled = True
    for fut in list(run.approvals.values()):
        if not fut.done():
            fut.set_result(False)
    await run_in_threadpool(_cancel)
    return {"ok": True}


@app.post("/api/runs/{rid}/approve", dependencies=G)
async def api_run_approve(rid: str, request: Request):
    run = _RUNS.get(rid)
    b = await request.json()
    fut = run.approvals.get(str(b.get("id"))) if run else None
    if not fut or fut.done():
        raise HTTPException(404, "nessuna richiesta di consenso in attesa")
    if b.get("always") and b.get("allow") and b.get("server"):
        _MCPM.set_auto(str(b["server"]), True)
    fut.set_result(bool(b.get("allow")))
    return {"ok": True}


@app.websocket("/ws/runs/{rid}")
async def ws_run(ws: WebSocket, rid: str):
    if not _origin_ok(ws.headers):
        await ws.close(code=1008)
        return
    await ws.accept()
    run = _RUNS.get(rid)
    if not run:
        await ws.send_json({"t": "gone"})
        await ws.close()
        return
    try:
        i = int(ws.query_params.get("after", "0"))
    except ValueError:
        i = 0
    try:
        while True:
            if i < len(run.events):
                ch = run.events[i:i + 400]
                await ws.send_json({"t": "events", "from": i, "events": ch})
                i += len(ch)
                continue
            if run.status != "running":
                await ws.send_json({"t": "end", "status": run.status})
                break
            await _idle(ws, 0.05)
    except (WebSocketDisconnect, RuntimeError):
        pass


# ---------------------------------------------------------------- API: file
_IMG = {"image/png", "image/jpeg", "image/gif", "image/webp", "image/bmp", "image/avif"}
_VID = {"video/mp4", "video/webm", "video/ogg", "video/quicktime", "video/x-matroska"}
_TXT_EXT = {".txt", ".md", ".csv", ".json", ".log", ".py", ".js", ".ts", ".html", ".css", ".c", ".cpp", ".h", ".java", ".go",
            ".rs", ".sh", ".yaml", ".yml", ".toml", ".xml", ".sql", ".ini", ".tsv"}


def _kind(mime, name):
    m = (mime or "").lower().split(";")[0].strip()
    if m in _IMG:
        return "image"
    if m in _VID:
        return "video"
    if m.startswith("text/") or m in ("application/json", "application/xml") or os.path.splitext(name.lower())[1] in _TXT_EXT:
        return "text"
    return None


@app.post("/api/files", dependencies=G)
async def api_upload(request: Request, chat: str, name: str = "file", type: str = "", parent: str = ""):
    if not _store.get_chat(chat):
        raise HTTPException(404, "chat non trovata")
    name = os.path.basename(name.replace("\\", "/"))[:120] or "file"
    kind = _kind(type, name)
    if kind is None:
        raise HTTPException(415, "tipo di file non supportato (immagini, video e file di testo)")
    if parent:                       # fotogramma estratto da un video
        p = _store.get_file(parent)
        if not p or p["kind"] != "video" or p["chat_id"] != chat or kind != "image":
            raise HTTPException(400, "fotogramma non valido")
        kind = "frame"
    try:
        if int(request.headers.get("content-length") or 0) > _MAX_UP:
            raise HTTPException(413, "file troppo grande (limite %d MB)" % (_MAX_UP // 1048576))
    except ValueError:
        pass
    fid = _store.new_id()
    path, size = _store.file_path(fid), 0
    try:
        with open(path, "wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > _MAX_UP:
                    raise HTTPException(413, "file troppo grande (limite %d MB)" % (_MAX_UP // 1048576))
                f.write(chunk)
    except BaseException:
        try:
            os.remove(path)
        except OSError:
            pass
        raise
    _store.add_file(fid, chat, name, (type or "").split(";")[0].strip().lower() or "application/octet-stream", size, kind, parent or None)
    return {"id": fid, "name": name, "mime": type, "kind": kind, "size": size}


@app.get("/api/files/{fid}", dependencies=G)
def api_file(fid: str):
    r = _store.get_file(fid)
    if not r or not os.path.isfile(_store.file_path(fid)):
        raise HTTPException(404, "file non trovato")
    media = r["mime"] if r["kind"] in ("image", "video", "frame") else "text/plain; charset=utf-8"
    return _FR(_store.file_path(fid), media_type=media,
               headers={"X-Content-Type-Options": "nosniff", "Content-Security-Policy": "sandbox"})


# ---------------------------------------------------------------- API: MCP
@app.get("/api/mcp", dependencies=G)
async def api_mcp():
    return {"servers": await run_in_threadpool(_MCPM.status)}


@app.post("/api/mcp/http", dependencies=G)
async def api_mcp_add(request: Request):
    b = await request.json()
    tok = str(b.get("token") or "").strip()
    try:
        n = _MCPM.add_http(str(b.get("name") or ""), str(b.get("url") or ""), {"Authorization": "Bearer " + tok} if tok else {})
    except _mcp.McpError as e:
        raise HTTPException(400, str(e))
    return {"name": n}


@app.delete("/api/mcp/http/{name}", dependencies=G)
async def api_mcp_del(name: str):
    _MCPM.remove_http(name)
    return {"ok": True}


@app.post("/api/mcp/{name}/connect", dependencies=G)
async def api_mcp_connect(name: str):
    try:
        await run_in_threadpool(_MCPM.client, name)
    except _mcp.McpError as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True}


@app.post("/api/mcp/{name}/auto", dependencies=G)
async def api_mcp_auto(name: str, request: Request):
    _MCPM.set_auto(name, bool((await request.json()).get("auto")))
    return {"ok": True}


# ---------------------------------------------------------------- API: storico e contatori
@app.get("/api/history", dependencies=G)
async def api_history(seconds: float = 90, points: int = 90):
    return await run_in_threadpool(_store.history, seconds, points)


@app.post("/api/counters/reset", dependencies=G)
async def api_counters_reset(request: Request):
    b = await request.json()
    if b.get("energy"):
        _EN["wh"].clear()
        _EN["cpu_wh"] = 0.0
        _EN["since"] = time.time()
        _energy_save()
    if b.get("tokens"):
        _store.reset_requests()
        with _MLOCK:
            _MET["reqs"].clear()
            _MET["prev"] = (0, 0)
            _MET["tot"].update(requests=0, tokens=0, decode_ms=0.0, prefill_ms=0.0, **{"in": 0, "cin": 0, "cout": 0, "inexact": 0})
    return {"ok": True}


# ---------------------------------------------------------------- campionatore dello storico hardware
def _sampler():
    while True:
        try:
            s = _snapshot()
            g = (s["gpus"] or [{}])[0]
            c = s["cpu"] or {}
            p = g.get("pcie") or {}
            lv = (s["gen"] or {}).get("live")
            tps = lv["tps"] if lv and lv.get("phase") == "decode" and lv.get("tps") else None
            _store.add_sample(time.time(), (g.get("util"), g.get("temp"), g.get("power_w"), c.get("util"),
                                            p.get("rx_gbs"), p.get("tx_gbs"), tps))
        except Exception as e:
            _log("sampler: %s" % e)
        time.sleep(1.0 - (time.time() % 1.0))


threading.Thread(target=_sampler, daemon=True, name="q4-sampler").start()
