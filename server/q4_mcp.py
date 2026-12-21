# q4_mcp.py: client MCP minimale (Model Context Protocol), solo stdlib.
#   Trasporti: stdio (processo figlio) e "Streamable HTTP" (POST JSON-RPC, risposta JSON o SSE).
#   Non supporta il vecchio trasporto HTTP+SSE (endpoint /sse) ne' le richieste dal server verso il client.
#
#   Configurazione: file JSON nel formato di Claude Desktop (Q4_MCP_CONFIG, default <Q4_DATA>/mcp.json):
#       {"mcpServers": {
#          "files":  {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/dati"]},
#          "meteo":  {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ..."}}}}
#   I server con "command" (che avviano processi) si definiscono SOLO dal file, mai dall'interfaccia web.
#   Dall'interfaccia si possono aggiungere solo server HTTP.
import os
import re
import json
import threading
import subprocess
import urllib.request
import urllib.error

PROTO = "2025-03-26"
TIMEOUT = float(os.environ.get("Q4_MCP_TIMEOUT", "60"))
MAX_RESULT = 20000          # caratteri del risultato di un tool che finiscono nel prompt


class McpError(Exception):
    def __init__(self, msg="", code=None):
        super().__init__(msg)
        self.code = code


class _Client:
    def __init__(self, name, cfg):
        self.name, self.cfg = name, cfg
        self.tools = []
        self.info = {}
        self._id = 0
        self._idl = threading.Lock()

    def _next(self):
        with self._idl:
            self._id += 1
            return self._id

    def start(self):
        res = self.request("initialize", {"protocolVersion": PROTO, "capabilities": {},
                                          "clientInfo": {"name": "sevente", "version": "1.0"}}, 30)
        self.info = res.get("serverInfo") or {}
        self.notify("notifications/initialized")
        self.tools, cur = [], None
        for _ in range(20):                       # paginazione
            r = self.request("tools/list", {"cursor": cur} if cur else {}, 30)
            self.tools += r.get("tools") or []
            cur = r.get("nextCursor")
            if not cur:
                break

    def call(self, tool, args):
        return self.request("tools/call", {"name": tool, "arguments": args or {}}, TIMEOUT)


class StdioClient(_Client):
    def start(self):
        env = os.environ.copy()
        env.update({k: str(v) for k, v in (self.cfg.get("env") or {}).items()})
        cmd = [self.cfg["command"]] + [str(a) for a in self.cfg.get("args") or []]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  env=env, cwd=self.cfg.get("cwd") or None, text=True, encoding="utf-8",
                                  errors="replace", bufsize=1)
        self.pending = {}
        self.wl = threading.Lock()
        threading.Thread(target=self._reader, daemon=True, name="mcp-" + self.name).start()
        super().start()

    def _reader(self):
        try:
            for line in self.p.stdout:
                try:
                    m = json.loads(line)
                except ValueError:
                    continue
                if isinstance(m, dict) and "id" in m and ("result" in m or "error" in m):
                    slot = self.pending.pop(m["id"], None)
                    if slot:
                        slot[1] = m
                        slot[0].set()
                elif isinstance(m, dict) and "id" in m and "method" in m:
                    # richiesta dal server (ping, roots...): rispondiamo "non supportato", tranne ping
                    r = {"jsonrpc": "2.0", "id": m["id"]}
                    if m["method"] == "ping":
                        r["result"] = {}
                    else:
                        r["error"] = {"code": -32601, "message": "not supported"}
                    self._send(r)
        except Exception:
            pass
        for slot in list(self.pending.values()):      # processo terminato: sblocca chi aspetta
            slot[0].set()

    def _send(self, obj):
        try:
            with self.wl:
                self.p.stdin.write(json.dumps(obj) + "\n")
                self.p.stdin.flush()
        except (OSError, ValueError):
            raise McpError("server MCP non raggiungibile (processo chiuso)")

    def request(self, method, params, timeout):
        rid = self._next()
        slot = [threading.Event(), None]
        self.pending[rid] = slot
        self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        if not slot[0].wait(timeout):
            self.pending.pop(rid, None)
            raise McpError("timeout dopo %d s (%s)" % (timeout, method))
        m = slot[1]
        if m is None:
            raise McpError("il processo del server MCP si e' chiuso")
        if "error" in m:
            raise McpError(str((m["error"] or {}).get("message", m["error"])))
        return m.get("result") or {}

    def notify(self, method, params=None):
        self._send({"jsonrpc": "2.0", "method": method, "params": params or {}})

    def alive(self):
        return self.p.poll() is None

    def close(self):
        try:
            self.p.terminate()
            self.p.wait(3)
        except Exception:
            try:
                self.p.kill()
            except Exception:
                pass


class HttpClient(_Client):
    def __init__(self, name, cfg):
        super().__init__(name, cfg)
        self.sid = None
        self.ver = None

    def _post(self, payload, timeout):
        h = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        h.update({str(k): str(v) for k, v in (self.cfg.get("headers") or {}).items()})
        if self.sid:
            h["Mcp-Session-Id"] = self.sid
        if self.ver:
            h["MCP-Protocol-Version"] = self.ver
        req = urllib.request.Request(self.cfg["url"], data=json.dumps(payload).encode(), headers=h, method="POST")
        try:
            r = urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            raise McpError("HTTP %d da %s" % (e.code, self.cfg["url"]), e.code)
        except (urllib.error.URLError, OSError) as e:
            raise McpError("connessione non riuscita: %s" % getattr(e, "reason", e))
        with r:
            self.sid = r.headers.get("Mcp-Session-Id") or self.sid
            if r.status == 202:
                return None
            want = payload.get("id")
            if "text/event-stream" in (r.headers.get("Content-Type") or ""):
                data = []
                for raw in r:
                    line = raw.decode("utf-8", "replace").rstrip("\r\n")
                    if line.startswith("data:"):
                        data.append(line[5:].lstrip())
                    elif not line and data:
                        try:
                            m = json.loads("\n".join(data))
                        except ValueError:
                            m = None
                        data = []
                        if isinstance(m, dict) and m.get("id") == want and ("result" in m or "error" in m):
                            return m
                return None
            try:
                return json.loads(r.read().decode("utf-8", "replace"))
            except ValueError:
                raise McpError("risposta non valida dal server MCP")

    def _reinit(self):
        # Sessione scaduta sul server (timeout di inattivita'): se ne apre una nuova, come prevede il protocollo MCP.
        self.sid = None
        self.ver = None
        res = self._rpc("initialize", {"protocolVersion": PROTO, "capabilities": {},
                                       "clientInfo": {"name": "sevente", "version": "1.0"}}, 30)
        self.ver = res.get("protocolVersion") or PROTO
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}, 15)

    def _rpc(self, method, params, timeout):
        m = self._post({"jsonrpc": "2.0", "id": self._next(), "method": method, "params": params}, timeout)
        if m is None:
            raise McpError("nessuna risposta per " + method)
        if "error" in m:
            raise McpError(str((m["error"] or {}).get("message", m["error"])))
        return m.get("result") or {}

    def request(self, method, params, timeout):
        try:
            return self._request(method, params, timeout)
        except McpError as e:
            if e.code == 404 and self.sid and method != "initialize":
                self._reinit()
                return self._request(method, params, timeout)
            raise

    def _request(self, method, params, timeout):
        m = self._post({"jsonrpc": "2.0", "id": self._next(), "method": method, "params": params}, timeout)
        if m is None:
            raise McpError("nessuna risposta per " + method)
        if "error" in m:
            raise McpError(str((m["error"] or {}).get("message", m["error"])))
        res = m.get("result") or {}
        if method == "initialize":
            self.ver = res.get("protocolVersion") or PROTO
        return res

    def notify(self, method, params=None):
        self._post({"jsonrpc": "2.0", "method": method, "params": params or {}}, 15)

    def alive(self):
        return True

    def close(self):
        if self.sid:
            try:
                req = urllib.request.Request(self.cfg["url"], method="DELETE", headers={"Mcp-Session-Id": self.sid})
                urllib.request.urlopen(req, timeout=3).close()
            except Exception:
                pass


def format_result(res):
    # risultato di tools/call -> (ok, testo per il modello)
    parts = []
    for c in (res.get("content") or []):
        t = c.get("type")
        if t == "text":
            parts.append(c.get("text", ""))
        elif t == "image":
            parts.append("[immagine %s non mostrabile al modello]" % c.get("mimeType", ""))
        elif t == "resource":
            r = c.get("resource") or {}
            parts.append(r.get("text") or "[risorsa %s]" % r.get("uri", ""))
        else:
            parts.append(json.dumps(c, ensure_ascii=False))
    if not parts and res.get("structuredContent") is not None:
        parts.append(json.dumps(res["structuredContent"], ensure_ascii=False))
    text = "\n".join(parts).strip() or "(nessun contenuto)"
    if len(text) > MAX_RESULT:
        text = text[:MAX_RESULT] + "\n[... troncato: %d caratteri in piu']" % (len(text) - MAX_RESULT)
    return (not res.get("isError")), text


def _safe(s):
    return re.sub(r"[^A-Za-z0-9_-]", "_", s)


class Manager:
    # file_cfg: percorso di mcp.json. store: oggetto con kv_get/kv_set (server HTTP aggiunti dall'interfaccia).
    def __init__(self, file_cfg, store):
        self.path, self.store = file_cfg, store
        self.clients, self.errors = {}, {}
        self.lock = threading.Lock()
        self.locks = {}

    # --- configurazione
    def _file(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                return (json.load(f).get("mcpServers") or {})
        except (OSError, ValueError, AttributeError):
            return {}

    def configs(self):
        out = {}
        for n, c in self._file().items():
            if isinstance(c, dict) and not c.get("disabled") and (c.get("command") or c.get("url")):
                out[_safe(n)] = dict(c, _src="file")
        for n, c in (self.store.kv_get("mcp_http", {}) or {}).items():
            out.setdefault(_safe(n), dict(c, _src="ui"))
        return out

    def add_http(self, name, url, headers=None):
        name = _safe(name.strip())[:32]
        if not name or not re.match(r"^https?://", url or ""):
            raise McpError("nome o URL non validi (serve un indirizzo http o https)")
        cur = self.store.kv_get("mcp_http", {}) or {}
        cur[name] = {"url": url, "headers": headers or {}}
        self.store.kv_set("mcp_http", cur)
        self.drop(name)
        return name

    def remove_http(self, name):
        cur = self.store.kv_get("mcp_http", {}) or {}
        if name in cur:
            del cur[name]
            self.store.kv_set("mcp_http", cur)
        self.drop(name)

    def auto(self):
        return set(self.store.kv_get("mcp_auto", []) or [])

    def set_auto(self, name, on):
        a = self.auto()
        (a.add if on else a.discard)(name)
        self.store.kv_set("mcp_auto", sorted(a))

    # --- connessioni
    def drop(self, name):
        c = self.clients.pop(name, None)
        self.errors.pop(name, None)
        if c:
            c.close()

    def client(self, name):
        cfgs = self.configs()
        if name not in cfgs:
            raise McpError("server MCP sconosciuto: " + name)
        with self.lock:
            lk = self.locks.setdefault(name, threading.Lock())
        with lk:
            c = self.clients.get(name)
            if c is not None and c.alive():
                return c
            cfg = cfgs[name]
            c = StdioClient(name, cfg) if cfg.get("command") else HttpClient(name, cfg)
            try:
                c.start()
            except McpError as e:
                self.errors[name] = str(e)
                c.close()
                raise
            except Exception as e:
                self.errors[name] = "%s: %s" % (type(e).__name__, e)
                c.close()
                raise McpError(self.errors[name])
            self.errors.pop(name, None)
            self.clients[name] = c
            return c

    def status(self):
        auto, out = self.auto(), []
        for n, cfg in self.configs().items():
            c = self.clients.get(n)
            out.append({"name": n, "kind": "stdio" if cfg.get("command") else "http", "src": cfg["_src"],
                        "connected": bool(c and c.alive()), "error": self.errors.get(n),
                        "tools": [{"name": t.get("name"), "description": (t.get("description") or "")[:300]}
                                  for t in (c.tools if c else [])],
                        "auto": n in auto, "server": (c.info if c else {})})
        return out

    def tools(self, names):
        # strumenti dei server richiesti, nel formato OpenAI. Ritorna (lista, mappa nome -> (server, tool)).
        tl, mp = [], {}
        for n in names:
            try:
                c = self.client(n)
            except McpError:
                continue
            for t in c.tools:
                full = (_safe(n) + "__" + _safe(t.get("name", "")))[:64]
                if full in mp:
                    continue
                mp[full] = (n, t["name"])
                tl.append({"type": "function", "function": {
                    "name": full, "description": t.get("description") or "",
                    "parameters": t.get("inputSchema") or {"type": "object", "properties": {}}}})
        return tl, mp

    def call(self, server, tool, args):
        try:
            return format_result(self.client(server).call(tool, args))
        except McpError as e:
            return False, "Errore MCP: %s" % e

    def close_all(self):
        for c in list(self.clients.values()):
            c.close()
        self.clients.clear()

