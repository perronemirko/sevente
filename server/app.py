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
import os
import re
import sys
import json
import time
import uuid
import asyncio
import threading
import subprocess
from collections import OrderedDict, deque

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
    return "<think>" if prompt.endswith("<think>") else "<think></think>" if prompt.endswith("<think></think>") else ""


def _remember(prompt, raw, content, calls):
    # Salva il turno assistant IDENTICO a quello generato (spazi inclusi): al turno dopo il prompt lo riproduce
    # byte per byte, cosi' il daemon riusa il prefisso (stato + KV) invece di rifare il prefill di ragionamento e risposta.
    if not _KEEP_THINK:
        return
    k = (content.strip(), _render_calls(calls))
    _RAW.pop(k, None)
    _RAW[k] = _head(prompt) + raw
    while len(_RAW) > 256:
        _RAW.popitem(last=False)


def _chat_to_prompt(messages, tools=None, effort="high"):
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
            saved = _RAW.get((c, calls)) if _KEEP_THINK else None
            if saved is not None:   # esattamente quello che il modello aveva generato
                parts.append("<|im_start|>assistant\n%s<|im_end|>\n" % saved)
            else:
                parts.append("<|im_start|>assistant\n<think>%s</think>%s%s<|im_end|>\n" % (r.strip(), c, calls))
        else:
            parts.append("<|im_start|>%s\n%s<|im_end|>\n" % (role, c))
    parts.append("<|im_start|>assistant\n<think>" + ("</think>" if effort == "off" else ""))
    return "".join(parts)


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


def _split(raw, thinking, tools, final):
    # (ragionamento, contenuto) mostrabili finora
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


def _result(raw, thinking, tools, finished=True):
    if tools is None:                  # /v1/completions: testo grezzo, intatto
        return "", raw, []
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
    reasoning, text, tool_calls = _result(raw, thinking, tools, finish != "length")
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
        sent = {"reasoning_content": 0, "content": 0}

        def deltas(last=False):
            r, c = _split(raw, thinking, tools, last)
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
        reasoning, text, tool_calls = _result(raw, thinking, tools, fin != "length")
        _m_end(len(prompt), f.get("tokens", n), f.get("prefill_ms", 0.0), f.get("decode_ms", 0.0), fin, f)
        _remember(prompt, raw, text, tool_calls)
        # testo trattenuto per un marker che poi non era una chiamata valida: non perderlo
        shown = _split(raw, thinking, tools, True)[1]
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


from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

app = FastAPI()
# CORS: answers the browser's OPTIONS preflight (it was returning 405).
app.add_middleware(CORSMiddleware, allow_origins=_CORS, allow_methods=["*"],
                   allow_headers=["*"], expose_headers=["*"])
_STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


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


# Energia assorbita dalle GPU dall'avvio del server: un thread campiona la potenza ogni secondo anche
# quando nessuna pagina e' aperta, cosi' il costo in euro della dashboard non perde i consumi a pagina chiusa.
_EN = {"wh": {}, "since": time.time()}


def _energy_loop():
    last_t, last_p = None, {}
    while True:
        try:
            now = time.monotonic()
            cur = {}
            for i in range(_q(_nv.nvmlDeviceGetCount) or 0):
                pw = _q(_nv.nvmlDeviceGetPowerUsage, _nv.nvmlDeviceGetHandleByIndex(i))   # mW
                if pw is not None:
                    cur[i] = pw / 1000.0
            if last_t is not None:
                dt = now - last_t
                for i, p in cur.items():
                    _EN["wh"][i] = _EN["wh"].get(i, 0.0) + (p + last_p.get(i, p)) / 2.0 * dt / 3600.0
            last_t, last_p = now, cur
        except Exception:
            pass
        time.sleep(1.0)


if _nv is not None:
    threading.Thread(target=_energy_loop, daemon=True, name="q4-energy").start()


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
            "pf_tps": pt / (prefill_ms / 1000) if prefill_ms > 0 else None, "finish": finish})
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
        "recent": [{"tps": r["tps"], "prefill_ms": r["prefill_ms"], "tokens": r["tokens"]} for r in R[-30:]],
    }


_SNAP = {"t": 0.0, "v": None}
_SNAPLOCK = threading.Lock()


def _snapshot():
    # Una sola lettura NVML/psutil al secondo, condivisa da tutti i client (cpu_percent misura
    # l'intervallo dall'ultima chiamata: piu' client in parallelo lo falserebbero).
    with _SNAPLOCK:
        now = time.time()
        if _SNAP["v"] is None or now - _SNAP["t"] > 0.8:
            _SNAP["v"] = {"t": now, "since": _EN["since"], "nvml": _nv is not None, "psutil": _ps is not None,
                          "gpus": _gpu_stats(), "cpu": _cpu_stats(), "gen": _met_snapshot()}
            _SNAP["t"] = now
        return _SNAP["v"]


@app.get("/api/stats")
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
def logs_page():
    return _page("logs.html")


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    return _page("dashboard.html")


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