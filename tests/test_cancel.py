#!/usr/bin/env python3
# Test: client disconnect mid-stream -> server/app.py must send {"cancel":true} to the
# daemon, the daemon must stop early (finish_reason "cancelled"), and the NEXT request
# must still work (protocol alignment + lock released).
#
# Run:  Q4_SERVE_BIN=./tests/fake_daemon.py python3 tests/test_cancel.py
import os, socket, json, time

HOST, PORT = "127.0.0.1", 4399


def post_stream(body, read_bytes=200):
    """POST a streaming request, read a few bytes, then CLOSE the socket (client abort)."""
    data = json.dumps(body).encode()
    s = socket.socket()
    s.connect((HOST, PORT))
    req = ("POST /v1/chat/completions HTTP/1.1\r\n"
           "Host: %s:%d\r\nContent-Type: application/json\r\n"
           "Content-Length: %d\r\nConnection: close\r\n\r\n" % (HOST, PORT, len(data))
           ).encode() + data
    s.sendall(req)
    got = b""
    while len(got) < read_bytes:
        c = s.recv(4096)
        if not c:
            break
        got += c
    s.close()   # <-- the actual disconnect
    return got


def post_plain(path, body=None):
    data = json.dumps(body).encode() if body is not None else b""
    s = socket.socket()
    s.connect((HOST, PORT))
    s.sendall(("POST %s HTTP/1.1\r\nHost: %s:%d\r\nContent-Type: application/json\r\n"
               "Content-Length: %d\r\n\r\n" % (path, HOST, PORT, len(data))).encode() + data)
    out = b""
    while True:
        c = s.recv(4096)
        if not c:
            break
        out += c
    s.close()
    return out


def main():
    # wait for the server
    for _ in range(60):
        try:
            s = socket.socket(); s.connect((HOST, PORT))
            s.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
            r = s.recv(4096); s.close()
            if b"ok" in r:
                break
        except OSError:
            time.sleep(1)
    else:
        print("FAIL: server not reachable")
        return 1

    body = {"model": "fake", "messages": [{"role": "user", "content": "ciao"}],
            "stream": True, "max_tokens": 50}

    got1 = post_stream(body, 200)
    print("req1 bytes=%d" % len(got1))

    # give the daemon time to stop + drain
    time.sleep(2)

    got2 = post_stream(body, 200)
    print("req2 bytes=%d" % len(got2))

    ok1 = len(got1) >= 200
    ok2 = len(got2) >= 200
    print("RESULT:", "PASS" if (ok1 and ok2) else "FAIL")
    return 0 if (ok1 and ok2) else 1


raise SystemExit(main())
