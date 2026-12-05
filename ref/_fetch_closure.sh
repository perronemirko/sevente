#!/bin/bash
# Resolve transitive closure of local ("...") includes under ref/, fetching from llama.cpp upstream src/.
BASE=https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src
cd "$(dirname "$(dirname "$0")")"

for i in $(seq 1 20); do
  missing=0
  # collect unique local includes referenced by any header in ref/
  grep -rhoP '#include "\K[^"]+' ref 2>/dev/null | sort -u > /tmp/_need.txt
  while IFS= read -r h; do
    [ -z "$h" ] && continue
    if [ ! -f "ref/$h" ]; then
      echo "FETCH $h"
      curl -sL "$BASE/$h" -o "ref/$h"
      if [ -s "ref/$h" ]; then
        missing=1
      else
        echo "EMPTY/404 $h"
        rm -f "ref/$h"
      fi
    fi
  done < /tmp/_need.txt
  [ "$missing" = 0 ] && { echo "CLOSURE COMPLETE"; break; }
done

echo "=== ref headers ==="
ls ref/*.h
