# q4_store.py: persistenza SQLite per il server Sevente (stdlib, nessuna dipendenza).
#   Env: Q4_DATA=q4_data        cartella dei dati (database, upload, mcp.json)
#        Q4_DB=q4_data/q4.db    percorso del database
#        Q4_HISTORY_DAYS=14     per quanti giorni tenere lo storico dei campioni
#   Tabelle: kv (contatori), samples (storico hardware, 1 riga al secondo), requests (una riga per
#   generazione), chats + messages (con ricerca full-text FTS5), files (upload).
import os
import re
import json
import math
import glob
import time
import uuid
import sqlite3
import threading

DATA = os.environ.get("Q4_DATA", "q4_data")
DB = os.environ.get("Q4_DB", os.path.join(DATA, "q4.db"))
FILES = os.path.join(DATA, "uploads")
KEEP_DAYS = float(os.environ.get("Q4_HISTORY_DAYS", "14"))
_tl = threading.local()
_wl = threading.Lock()          # le scritture passano una alla volta
_THINK = re.compile(r"<think>[\s\S]*?(</think>|$)")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS samples(ts INTEGER PRIMARY KEY, gu REAL, gt REAL, pw REAL, cu REAL, rx REAL, tx REAL, tps REAL);
CREATE TABLE IF NOT EXISTS requests(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, chat_id TEXT, tokens INTEGER, prefill_ms REAL, decode_ms REAL,
  prompt_chars INTEGER, prompt_tokens INTEGER, exact INTEGER, fresh INTEGER, cin INTEGER, cout INTEGER, finish TEXT);
CREATE TABLE IF NOT EXISTS chats(
  id TEXT PRIMARY KEY, title TEXT NOT NULL DEFAULT '', created REAL, updated REAL, pinned INTEGER NOT NULL DEFAULT 0,
  effort TEXT NOT NULL DEFAULT '', mcp TEXT NOT NULL DEFAULT '[]');
CREATE TABLE IF NOT EXISTS messages(
  id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
  role TEXT NOT NULL, content TEXT NOT NULL DEFAULT '', ftext TEXT NOT NULL DEFAULT '', raw TEXT,
  tool_calls TEXT, tool_call_id TEXT, name TEXT, files TEXT, stats TEXT, ts REAL);
CREATE INDEX IF NOT EXISTS msg_chat ON messages(chat_id, id);
CREATE TABLE IF NOT EXISTS files(
  id TEXT PRIMARY KEY, chat_id TEXT, name TEXT, mime TEXT, size INTEGER, kind TEXT, parent TEXT, caption TEXT, ts REAL);
CREATE INDEX IF NOT EXISTS files_parent ON files(parent);
CREATE VIRTUAL TABLE IF NOT EXISTS msg_fts USING fts5(ftext, content='messages', content_rowid='id', tokenize='unicode61 remove_diacritics 2');
CREATE TRIGGER IF NOT EXISTS msg_ai AFTER INSERT ON messages BEGIN
  INSERT INTO msg_fts(rowid, ftext) VALUES (new.id, new.ftext); END;
CREATE TRIGGER IF NOT EXISTS msg_ad AFTER DELETE ON messages BEGIN
  INSERT INTO msg_fts(msg_fts, rowid, ftext) VALUES ('delete', old.id, old.ftext); END;
CREATE TRIGGER IF NOT EXISTS msg_au AFTER UPDATE OF ftext ON messages BEGIN
  INSERT INTO msg_fts(msg_fts, rowid, ftext) VALUES ('delete', old.id, old.ftext);
  INSERT INTO msg_fts(rowid, ftext) VALUES (new.id, new.ftext); END;
"""


def db():
    c = getattr(_tl, "c", None)
    if c is None:
        os.makedirs(os.path.dirname(os.path.abspath(DB)), exist_ok=True)
        c = sqlite3.connect(DB, timeout=15, isolation_level=None)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=NORMAL")
        c.execute("PRAGMA foreign_keys=ON")
        _tl.c = c
    return c


def init():
    os.makedirs(FILES, exist_ok=True)
    with _wl:
        db().executescript(_SCHEMA)


def _w(sql, args=()):
    with _wl:
        return db().execute(sql, args)


def _rows(sql, args=()):
    return [dict(r) for r in db().execute(sql, args).fetchall()]


def _row(sql, args=()):
    r = db().execute(sql, args).fetchone()
    return dict(r) if r else None


# ---------------------------------------------------------------- kv
def kv_get(k, default=None):
    r = _row("SELECT v FROM kv WHERE k=?", (k,))
    if not r:
        return default
    try:
        return json.loads(r["v"])
    except ValueError:
        return default


def kv_set(k, v):
    _w("INSERT INTO kv(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, json.dumps(v)))


# ---------------------------------------------------------------- storico hardware
_SCOLS = ("gu", "gt", "pw", "cu", "rx", "tx", "tps")
_last_prune = [0.0]


def add_sample(ts, vals):
    _w("INSERT OR REPLACE INTO samples(ts,gu,gt,pw,cu,rx,tx,tps) VALUES(?,?,?,?,?,?,?,?)",
       (int(ts),) + tuple(vals))
    if time.time() - _last_prune[0] > 600:
        _last_prune[0] = time.time()
        _w("DELETE FROM samples WHERE ts<?", (int(time.time() - KEEP_DAYS * 86400),))


def history(seconds, points=90):
    # Serie a passo fisso: `points` secchielli che finiscono adesso, con la media dei campioni di ciascuno.
    # I secchielli senza campioni (server spento) restano null.
    points = max(10, min(int(points), 600))
    seconds = max(10, min(float(seconds), KEEP_DAYS * 86400))
    step = max(1, math.ceil(seconds / points))
    now = int(time.time())
    start = now - step * points + 1
    out = {"start": start, "step": step, "points": points}
    for c in _SCOLS:
        out[c] = [None] * points
    q = ("SELECT (ts-?)/? AS b, AVG(gu) gu, AVG(gt) gt, AVG(pw) pw, AVG(cu) cu, AVG(rx) rx, AVG(tx) tx, AVG(tps) tps "
         "FROM samples WHERE ts>=? GROUP BY b")
    for r in db().execute(q, (start, step, start)).fetchall():
        b = r["b"]
        if 0 <= b < points:
            for c in _SCOLS:
                out[c][b] = r[c]
    return out


# ---------------------------------------------------------------- richieste (token)
def add_request(r):
    _w("INSERT INTO requests(ts,chat_id,tokens,prefill_ms,decode_ms,prompt_chars,prompt_tokens,exact,fresh,cin,cout,finish) "
       "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
       (time.time(), r.get("chat_id"), r["tokens"], r["prefill_ms"], r["decode_ms"], r["prompt_chars"],
        r["prompt_tokens"], 1 if r["exact"] else 0, r["in"], r["cin"], r["cout"], r.get("finish")))


def recent_requests(n=120):
    rows = _rows("SELECT * FROM requests ORDER BY id DESC LIMIT ?", (n,))
    rows.reverse()
    return rows


def request_totals():
    return _row("SELECT COUNT(*) requests, COALESCE(SUM(tokens),0) tokens, COALESCE(SUM(decode_ms),0) decode_ms, "
                "COALESCE(SUM(prefill_ms),0) prefill_ms, COALESCE(SUM(fresh),0) fresh, COALESCE(SUM(cin),0) cin, "
                "COALESCE(SUM(cout),0) cout, COALESCE(SUM(1-exact),0) inexact FROM requests")


def reset_requests():
    _w("DELETE FROM requests")


# ---------------------------------------------------------------- chat
def _ftext(role, content):
    return _THINK.sub("", content or "").strip()


def new_id():
    return uuid.uuid4().hex[:16]


def create_chat(title="", effort="", mcp=None):
    cid, now = new_id(), time.time()
    _w("INSERT INTO chats(id,title,created,updated,effort,mcp) VALUES(?,?,?,?,?,?)",
       (cid, title, now, now, effort or "", json.dumps(mcp or [])))
    return get_chat(cid)


def _chat(r):
    if r:
        try:
            r["mcp"] = json.loads(r.get("mcp") or "[]")
        except ValueError:
            r["mcp"] = []
        r["pinned"] = bool(r["pinned"])
    return r


def get_chat(cid):
    return _chat(_row("SELECT * FROM chats WHERE id=?", (cid,)))


def list_chats(limit=300):
    return [_chat(r) for r in _rows(
        "SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.chat_id=c.id) AS n FROM chats c "
        "ORDER BY c.pinned DESC, c.updated DESC LIMIT ?", (limit,))]


def search_chats(q, limit=100):
    toks = re.findall(r"\w+", q or "", re.U)
    if not toks:
        return list_chats(limit)
    match = " ".join('"%s"*' % t for t in toks)
    found = {}
    for r in db().execute(
            "SELECT c.id, snippet(msg_fts,0,'[[',']]','…',14) AS sn FROM msg_fts "
            "JOIN messages m ON m.id=msg_fts.rowid JOIN chats c ON c.id=m.chat_id "
            "WHERE msg_fts MATCH ? ORDER BY bm25(msg_fts) LIMIT 500", (match,)).fetchall():
        found.setdefault(r["id"], r["sn"])
    like = "%" + (q or "").strip().replace("%", "\\%").replace("_", "\\_") + "%"
    for r in db().execute("SELECT id FROM chats WHERE title LIKE ? ESCAPE '\\'", (like,)).fetchall():
        found.setdefault(r["id"], "")
    out = []
    for c in list_chats(1000):
        if c["id"] in found:
            c["snippet"] = found[c["id"]]
            out.append(c)
    return out[:limit]


def update_chat(cid, **kw):
    sets, args = [], []
    for k in ("title", "pinned", "effort", "mcp"):
        if k in kw and kw[k] is not None:
            v = kw[k]
            if k == "mcp":
                v = json.dumps(list(v))
            if k == "pinned":
                v = 1 if v else 0
            sets.append(k + "=?")
            args.append(v)
    if sets:
        _w("UPDATE chats SET " + ",".join(sets) + " WHERE id=?", args + [cid])
    return get_chat(cid)


def touch_chat(cid):
    _w("UPDATE chats SET updated=? WHERE id=?", (time.time(), cid))


def delete_chat(cid):
    # ritorna gli id dei file da cancellare dal disco
    ids = [r["id"] for r in _rows("SELECT id FROM files WHERE chat_id=?", (cid,))]
    _w("DELETE FROM files WHERE chat_id=?", (cid,))
    _w("DELETE FROM chats WHERE id=?", (cid,))
    return ids


def add_message(cid, role, content, raw=None, tool_calls=None, tool_call_id=None, name=None, files=None, stats=None):
    cur = _w("INSERT INTO messages(chat_id,role,content,ftext,raw,tool_calls,tool_call_id,name,files,stats,ts) "
             "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
             (cid, role, content, _ftext(role, content), raw,
              json.dumps(tool_calls) if tool_calls else None, tool_call_id, name,
              json.dumps(files) if files else None, json.dumps(stats) if stats else None, time.time()))
    touch_chat(cid)
    return cur.lastrowid


def _msg(r):
    for k in ("tool_calls", "files", "stats"):
        r[k] = json.loads(r[k]) if r.get(k) else None
    return r


def messages(cid):
    return [_msg(r) for r in _rows("SELECT * FROM messages WHERE chat_id=? ORDER BY id", (cid,))]


def delete_messages_after_last_user(cid):
    # per "Rigenera": toglie la risposta (e i passaggi con i tool) dopo l'ultimo messaggio dell'utente
    r = _row("SELECT MAX(id) AS i FROM messages WHERE chat_id=? AND role='user'", (cid,))
    if r and r["i"]:
        _w("DELETE FROM messages WHERE chat_id=? AND id>?", (cid, r["i"]))


# ---------------------------------------------------------------- file
def add_file(fid, cid, name, mime, size, kind, parent=None):
    _w("INSERT INTO files(id,chat_id,name,mime,size,kind,parent,ts) VALUES(?,?,?,?,?,?,?,?)",
       (fid, cid, name, mime, size, kind, parent, time.time()))


def get_file(fid):
    return _row("SELECT * FROM files WHERE id=?", (fid,))


def frames_of(fid):
    return _rows("SELECT * FROM files WHERE parent=? ORDER BY ts, id", (fid,))


def set_caption(fid, text):
    _w("UPDATE files SET caption=? WHERE id=?", (text, fid))


def file_path(fid):
    return os.path.join(FILES, re.sub(r"[^0-9a-f]", "", fid))


# ---------------------------------------------------------------- RAPL (potenza CPU, solo Linux)
class Rapl:
    # Legge i contatori di energia dei package in /sys/class/powercap. Su molte distribuzioni servono i permessi di
    # root; se non e' leggibile, available resta False e la dashboard non mostra la CPU.
    def __init__(self):
        self.doms = []
        for d in sorted(glob.glob("/sys/class/powercap/*rapl:[0-9]")):
            try:
                if not open(d + "/name").read().startswith("package"):
                    continue
                mx = int(open(d + "/max_energy_range_uj").read())
                int(open(d + "/energy_uj").read())
                self.doms.append((d + "/energy_uj", mx))
            except (OSError, ValueError):
                continue
        self.last = {}
        self.available = bool(self.doms)

    def joules(self):
        # energia consumata dall'ultima chiamata, in joule (None se non leggibile)
        if not self.doms:
            return None
        tot = 0.0
        try:
            for p, mx in self.doms:
                v = int(open(p).read())
                if p in self.last:
                    d = v - self.last[p]
                    tot += (d if d >= 0 else d + mx) / 1e6
                self.last[p] = v
        except (OSError, ValueError):
            return None
        return tot
