#!/bin/bash
# Prepend a compact AATEL v2.1 header to every engine file (my code), pointing to LICENSE.
# Engine = src/, tests/, tools/, root *.py, CMakeLists.txt. NOT ref/ (those are MIT llama.cpp).
cd "$(dirname "$(dirname "$0")")"

MARK='AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1'

emit() { # $1=comment-char
  printf '%s AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1\n' "$1"
  printf '%s Copyright (c) 2026 Mirko Perrone\n' "$1"
  printf '%s Full text + terms: see LICENSE (aatel.org mirko perrone)\n' "$1"
  printf '%s NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.\n' "$1"
  printf '%s\n' "$1"
}

for f in $(git ls-files 'src/*' 'tests/*' 'tools/*' '*.py' 'CMakeLists.txt'); do
  [ -f "$f" ] || continue
  grep -q "$MARK" "$f" && { echo "SKIP $f"; continue; }
  case "$f" in
    *.py) C='#';;
    CMakeLists.txt|*.cmake) C='#';;
    *) C='//';;
  esac
  # Python: shebang must stay line 1 -> header goes after it
  if [ "$f" = "make_fake_gguf.py" ] || [ "$f" = "tools/gen_dequant_ref.py" ]; then
    head -1 "$f" > "$f.tmp"
    emit "$C" >> "$f.tmp"
    tail -n +2 "$f" >> "$f.tmp"
  else
    { emit "$C"; cat "$f"; } > "$f.tmp"
  fi
  mv "$f.tmp" "$f"
  echo "LICENSED $f"
done
