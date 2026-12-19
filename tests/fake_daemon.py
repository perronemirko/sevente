#!/usr/bin/env python3
# Stub daemon: emula la protocol di q4_serve (READY + cancel=1, requests JSON-lines,
# stream deltas, final {"done":true}). Lets test the cancel path in server/app.py
# without loading the real model.
import sys, json

print("READY model=fake vocab=100 ctx=2048 cancel=1", flush=True)

cancel_upto = 0
n = 0
while True:
    line = sys.stdin.readline()
    if not line:
        break
    line = line.strip()
    if not line:
        continue
    if line.startswith('{"cancel":'):
        cancel_upto = n
        continue
    n += 1
    req_id = n
    req = json.loads(line)
    stream = req.get("stream")
    for i in range(50):
        if cancel_upto >= req_id:
            break
        if stream:
            print(json.dumps({"delta": "tok%d " % i, "tokens": 1}), flush=True)
    if stream:
        fr = "cancelled" if cancel_upto >= req_id else "max_tokens"
        print(json.dumps({"done": True, "finish_reason": fr, "tokens": i + 1,
                          "prefill_ms": 1.0, "decode_ms": 2.0}), flush=True)
    else:
        print(json.dumps({"text": "x" * 100, "tokens": 50, "finish_reason": "max_tokens",
                          "prefill_ms": 1.0, "decode_ms": 2.0}), flush=True)
