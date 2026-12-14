#!/usr/bin/env python3
# AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
# Dump GGUF v3 header: all KV metadata + tensor names/shapes/types.
import sys, struct, re

def rd_str(f):
    (l,) = struct.unpack('<Q', f.read(8))
    return f.read(l).decode('utf-8', 'replace')

# GGUF value type ids
def rd_scalar(f, t):
    if t == 0: return struct.unpack('<B', f.read(1))[0]
    if t == 1: return struct.unpack('<b', f.read(1))[0]
    if t == 2: return struct.unpack('<H', f.read(2))[0]
    if t == 3: return struct.unpack('<h', f.read(2))[0]
    if t == 4: return struct.unpack('<I', f.read(4))[0]
    if t == 5: return struct.unpack('<i', f.read(4))[0]
    if t == 6: return struct.unpack('<f', f.read(4))[0]
    if t == 7: return struct.unpack('<B', f.read(1))[0]
    if t == 8: return rd_str(f)
    if t == 10: return struct.unpack('<Q', f.read(8))[0]
    if t == 11: return struct.unpack('<q', f.read(8))[0]
    if t == 12: return struct.unpack('<d', f.read(8))[0]
    return None

def rd_val(f, t):
    if t == 5:  # array
        at, = struct.unpack('<I', f.read(4))
        n, = struct.unpack('<Q', f.read(8))
        return ('arr', [rd_scalar(f, at) for _ in range(n)])
    return ('scalar', rd_val(f, t)) if False else (t, rd_scalar(f, t))

def main(path):
    with open(path, 'rb') as f:
        magic = f.read(4)
        assert magic == b'GGUF', 'not gguf: %r' % magic
        ver, = struct.unpack('<I', f.read(4))
        n_tensors, = struct.unpack('<Q', f.read(8))
        n_kv, = struct.unpack('<Q', f.read(8))
        print('GGUF v%d  n_tensors=%d n_kv=%d' % (ver, n_tensors, n_kv), flush=True)
        for _ in range(n_kv):
            k = rd_str(f)
            t, = struct.unpack('<I', f.read(4))
            if t == 9:
                at, = struct.unpack('<I', f.read(4))
                n, = struct.unpack('<Q', f.read(8))
                vals = [rd_scalar(f, at) for _ in range(n)]
                if 'tokenizer' in k or 'vocab' in k:
                    continue
                print('KV', k, '= arr[%d] %s' % (at, vals), flush=True)
            else:
                v = rd_scalar(f, t)
                if 'tokenizer' in k or 'vocab' in k:
                    continue
                print('KV', k, '=', v, flush=True)
        print('--- tensors ---')
        names = []
        for i in range(n_tensors):
            name = rd_str(f)
            nd, = struct.unpack('<I', f.read(4))
            ne = [struct.unpack('<Q', f.read(8))[0] for _ in range(nd)]
            dt, = struct.unpack('<I', f.read(4))
            off, = struct.unpack('<Q', f.read(8))
            names.append((name, ne, dt))
            print('T', name, ne, dt, flush=True)
        pats = {}
        for name, ne, dt in names:
            p = re.sub(r'\d+', 'N', name)
            pats[p] = pats.get(p, 0) + 1
        print('--- patterns ---')
        for p in sorted(pats):
            print('P', p, pats[p])

if __name__ == '__main__':
    main(sys.argv[1])
