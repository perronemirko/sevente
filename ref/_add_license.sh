#!/bin/bash
# Prepend the MIT license header to every upstream llama.cpp file copied under ref/.
# Skips non-upstream artifacts (the resolver script, notes).
cd "$(dirname "$(dirname "$0")")"

HDR='// SPDX-License-Identifier: MIT
//
// Copied verbatim from llama.cpp (https://github.com/ggml-org/llama.cpp).
//
// MIT License
//
// Copyright (c) 2023 ggml, Georg Gisinger, Juan Manuel Aragon, and contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
'

for f in $(git ls-files 'ref/*.h' 'ref/*.cpp'); do
  # skip if already licensed
  if head -1 "$f" | grep -q 'SPDX-License-Identifier'; then continue; fi
  printf '%s\n%s' "$HDR" "$(cat "$f")" > "$f.tmp" && mv "$f.tmp" "$f"
  echo "LICENSED $f"
done
