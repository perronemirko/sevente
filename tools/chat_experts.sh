#!/usr/bin/env bash
# Interactive CLI for q4_serve_cuda (JSON-lines stdin/stdout).
# Place in the project root or in ./tools/.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$SCRIPT_DIR/CMakeLists.txt" ]]; then
  ROOT="$SCRIPT_DIR"
elif [[ -f "$SCRIPT_DIR/../CMakeLists.txt" ]]; then
  ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
elif [[ -f "$PWD/CMakeLists.txt" ]]; then
  ROOT="$PWD"
else
  echo "ERRORE: CMakeLists.txt non trovato. Metti lo script nella root o in ./tools/." >&2
  exit 2
fi

SERVER_BIN="$ROOT/build_cuda/q4_serve_cuda"
MODEL="$ROOT/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
EXPERT_LIST="$ROOT/used.q4exp"
CTX=2048
MAX_TOKENS=512
TEMPERATURE=0.5
EXPERT_VRAM_PCT=""
MMAP=0
TEMPLATE="chatml"
HISTORY_TURNS=6

usage() {
  cat <<USAGE
Uso: $(basename "$0") [opzioni]
  --server PATH          Binario server
  --model PATH           Modello GGUF
  --expert-list PATH     Lista esperti (default: used.q4exp)
  --ctx N                Contesto 1..2048 (default: 2048; lae real lae e VRAM, see the engine preflight)
  --tokens N             Token massimi (default: 512)
  --temperature T        Temperatura (default: 0.5)
  --expert-vram-pct P     Budget VRAM experts, percent of total VRAM (se supportato)
  --mmap                 Usa --mmap (non usa expert-list)
  --template chatml|plain Formato prompt (default: chatml)
  -h, --help             Aiuto

Comandi chat:
  /help  /clear  /history  /tokens N  /temp T  /exit
USAGE
}

while (($#)); do
  case "$1" in
    --server) SERVER_BIN="${2:?Manca valore per --server}"; shift 2 ;;
    --model) MODEL="${2:?Manca valore per --model}"; shift 2 ;;
    --expert-list) EXPERT_LIST="${2:?Manca valore per --expert-list}"; shift 2 ;;
    --ctx) CTX="${2:?Manca valore per --ctx}"; shift 2 ;;
    --tokens) MAX_TOKENS="${2:?Manca valore per --tokens}"; shift 2 ;;
    --temperature) TEMPERATURE="${2:?Manca valore per --temperature}"; shift 2 ;;
    --expert-vram-pct) EXPERT_VRAM_PCT="${2:?Manca valore per --expert-vram-pct}"; shift 2 ;;
    --mmap) MMAP=1; shift ;;
    --template) TEMPLATE="${2:?Manca valore per --template}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Opzione sconosciuta: $1" >&2; usage >&2; exit 2 ;;
  esac
done

for cmd in jq perl; do
  command -v "$cmd" >/dev/null 2>&1 || {
    echo "ERRORE: manca $cmd. Installa con: sudo apt install jq perl" >&2
    exit 2
  }
done
[[ "$CTX" =~ ^[0-9]+$ ]] && ((CTX >= 1 && CTX <= 2048)) || { echo "ERRORE: --ctx deve essere tra 1 e 2048." >&2; exit 2; }
[[ "$MAX_TOKENS" =~ ^[0-9]+$ ]] && ((MAX_TOKENS > 0)) || { echo "ERRORE: --tokens deve essere positivo." >&2; exit 2; }
[[ "$TEMPLATE" == chatml || "$TEMPLATE" == plain ]] || { echo "ERRORE: --template chatml|plain." >&2; exit 2; }
jq -en --arg v "$TEMPERATURE" '$v|tonumber|select(. >= 0)' >/dev/null 2>&1 || { echo "ERRORE: temperatura non valida." >&2; exit 2; }

[[ "$SERVER_BIN" = /* ]] || SERVER_BIN="$ROOT/$SERVER_BIN"
[[ "$MODEL" = /* ]] || MODEL="$ROOT/$MODEL"
[[ "$EXPERT_LIST" = /* ]] || EXPERT_LIST="$ROOT/$EXPERT_LIST"
[[ -x "$SERVER_BIN" ]] || { echo "ERRORE: server non eseguibile: $SERVER_BIN" >&2; exit 2; }
[[ -f "$MODEL" ]] || { echo "ERRORE: modello non trovato: $MODEL" >&2; exit 2; }
if ((MMAP == 0)) && [[ ! -s "$EXPERT_LIST" ]]; then
  echo "ERRORE: lista esperti assente/vuota: $EXPERT_LIST (oppure avvia con --mmap)." >&2
  exit 2
fi

SERVER_ARGS=("$MODEL" --ctx "$CTX")
if ((MMAP)); then
  SERVER_ARGS+=(--mmap)
else
  SERVER_ARGS+=(--gpu-full --expert-list "$EXPERT_LIST")
  [[ -n "$EXPERT_VRAM_PCT" ]] && SERVER_ARGS+=(--expert-vram-pct "$EXPERT_VRAM_PCT")
fi

if [[ -t 1 ]]; then
  CYAN=$'\033[1;36m'; GREEN=$'\033[1;32m'; YELLOW=$'\033[1;33m'; RED=$'\033[1;31m'; DIM=$'\033[2m'; RESET=$'\033[0m'
else
  CYAN=""; GREEN=""; YELLOW=""; RED=""; DIM=""; RESET=""
fi

SERVER_PID=""
SERVER_READ_FD=""
SERVER_WRITE_FD=""
SERVER_LOG="${TMPDIR:-/tmp}/q4-chat-server-${UID:-user}.log"
cleanup() {
  if [[ -n "$SERVER_WRITE_FD" ]]; then eval "exec ${SERVER_WRITE_FD}>&-" 2>/dev/null || true; fi
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

declare -a USER_HISTORY=()
declare -a ASSISTANT_HISTORY=()

build_prompt() {
  local current="$1" prompt idx
  if [[ "$TEMPLATE" == chatml ]]; then
    prompt=$'<|im_start|>system\nSei un assistente utile, preciso e conciso. Rispondi in italiano, salvo diversa richiesta. Non mostrare passaggi di ragionamento privati: fornisci direttamente la risposta.\n<|im_end|>\n'
    for idx in "${!USER_HISTORY[@]}"; do
      prompt+=$'<|im_start|>user\n'"${USER_HISTORY[$idx]}"$'<|im_end|>\n<|im_start|>assistant\n'"${ASSISTANT_HISTORY[$idx]}"$'<|im_end|>\n'
    done
    prompt+=$'<|im_start|>user\n'"$current"$'<|im_end|>\n<|im_start|>assistant\n'
  else
    prompt=$'Sei un assistente utile, preciso e conciso. Rispondi in italiano.\n\n'
    for idx in "${!USER_HISTORY[@]}"; do
      prompt+=$'Utente: '"${USER_HISTORY[$idx]}"$'\nAssistente: '"${ASSISTANT_HISTORY[$idx]}"$'\n\n'
    done
    prompt+=$'Utente: '"$current"$'\nAssistente:'
  fi
  printf '%s' "$prompt"
}

clean_answer() {
  # Hide private-reasoning tags if the model emits them; keep only the final answer.
  # Also remove an accidentally echoed server READY line or system instruction.
  perl -0pe '
    s/^.*?\bREADY model=[^\n]*\n//m;
    s/<think>.*?<\/think>//sg;
    s/<think>.*\z//s;
    s/<\/?think>//g;
    s/^Rispondi in italiano, in modo preciso e conciso\.\s*//m;
    s/\n{3,}/\n\n/g;
    s/^\s+|\s+$//g;
  '
}

extract_reply() {
  jq -r '
    if type == "string" then .
    elif (.choices[0].message.content // .choices[0].text // .response // .text // .content // .output // .generated_text // .completion // .result // .message.content // .delta.content) != null
      then (.choices[0].message.content // .choices[0].text // .response // .text // .content // .output // .generated_text // .completion // .result // .message.content // .delta.content)
    elif .error != null then "ERRORE SERVER: \(.error|tostring)"
    else tojson end
  '
}

wait_for_ready() {
  local line
  echo -e "${CYAN}Avvio del motore e attesa del READY...${RESET}"
  while IFS= read -r -t 300 -u "$SERVER_READ_FD" line; do
    [[ -z "$line" ]] && continue
    if [[ "$line" == READY* ]]; then
      echo -e "${GREEN}Motore pronto.${RESET} ${DIM}${line}${RESET}"
      return 0
    fi
    # Any non-READY startup output is diagnostic, not chat content.
    printf '%s\n' "$line" >&2
  done
  echo -e "${RED}ERRORE: il server non ha inviato READY entro 300 secondi.${RESET}" >&2
  [[ -s "$SERVER_LOG" ]] && tail -n 40 "$SERVER_LOG" >&2
  return 1
}

read_server_reply() {
  local line reply=""
  while IFS= read -r -t 300 -u "$SERVER_READ_FD" line; do
    [[ -z "$line" ]] && continue
    # Ignore server banners/diagnostics even if they arrive after startup.
    case "$line" in
      READY*|'[gpu-full]'*|'[prefix]'*|'[server]'*|'[calib]'*) printf '%s\n' "$line" >&2; continue ;;
    esac
    if jq -e . >/dev/null 2>&1 <<< "$line"; then
      reply="$(extract_reply <<< "$line")"
      printf '%s' "$reply" | clean_answer
      return 0
    fi
    # JSON-lines is the documented protocol. Keep a plain-text fallback for older builds.
    if [[ "$line" == \[* ]]; then printf '%s\n' "$line" >&2; continue; fi
    printf '%s' "$line" | clean_answer
    return 0
  done
  echo -e "${RED}ERRORE: server terminato o nessuna risposta entro 300 secondi.${RESET}" >&2
  [[ -s "$SERVER_LOG" ]] && { echo "Log server ($SERVER_LOG):" >&2; tail -n 40 "$SERVER_LOG" >&2; }
  return 1
}

: > "$SERVER_LOG"
echo -e "${CYAN}Avvio del motore...${RESET}"
coproc Q4SERVER { exec "$SERVER_BIN" "${SERVER_ARGS[@]}" 2>"$SERVER_LOG"; }
SERVER_PID="$Q4SERVER_PID"
SERVER_READ_FD="${Q4SERVER[0]}"
SERVER_WRITE_FD="${Q4SERVER[1]}"

# Important: consume the server's READY banner BEFORE prompting the user.
# Previously it could be mistaken for the first model response when CUDA init was slow.
if ! wait_for_ready; then exit 1; fi
if [[ -s "$SERVER_LOG" ]]; then
  sed -n '1,12p' "$SERVER_LOG" | sed "s/^/${DIM}[server] /; s/$/${RESET}/" >&2
fi

echo -e "${GREEN}Chat pronta.${RESET} Motore: $(basename "$SERVER_BIN") | ctx=$CTX | max_tokens=$MAX_TOKENS | temp=$TEMPERATURE | template=$TEMPLATE"
echo -e "${DIM}Cronologia: ultimi $HISTORY_TURNS scambi. /help per i comandi, /exit per uscire.${RESET}"

while true; do
  printf '\n%s' "${GREEN}tu > ${RESET}"
  if ! IFS= read -r user_input; then echo; break; fi
  [[ -z "${user_input//[[:space:]]/}" ]] && continue
  case "$user_input" in
    /exit|/quit|/q) break ;;
    /help) usage; continue ;;
    /clear) USER_HISTORY=(); ASSISTANT_HISTORY=(); echo -e "${YELLOW}Cronologia cancellata.${RESET}"; continue ;;
    /history) echo "Scambi in memoria: ${#USER_HISTORY[@]} / $HISTORY_TURNS"; continue ;;
    /tokens\ *) value="${user_input#* }"; if [[ "$value" =~ ^[0-9]+$ ]] && ((value > 0)); then MAX_TOKENS="$value"; echo "max_tokens = $MAX_TOKENS"; else echo "Uso: /tokens 256"; fi; continue ;;
    /temp\ *) value="${user_input#* }"; if jq -en --arg v "$value" '$v|tonumber|select(. >= 0)' >/dev/null 2>&1; then TEMPERATURE="$value"; echo "temperature = $TEMPERATURE"; else echo "Uso: /temp 0.5"; fi; continue ;;
  esac

  full_prompt="$(build_prompt "$user_input")"
  request_json="$(jq -cn --arg prompt "$full_prompt" --argjson max_tokens "$MAX_TOKENS" --argjson temperature "$TEMPERATURE" '{prompt:$prompt,max_tokens:$max_tokens,temperature:$temperature}')"
  if ! printf '%s\n' "$request_json" >&"$SERVER_WRITE_FD"; then
    echo -e "${RED}ERRORE: impossibile inviare la richiesta al server.${RESET}" >&2
    break
  fi

  printf '%s' "${CYAN}esperto > ${RESET}"
  if ! answer="$(read_server_reply)"; then break; fi
  printf '%s\n' "$answer"
  USER_HISTORY+=("$user_input")
  ASSISTANT_HISTORY+=("$answer")
  if ((${#USER_HISTORY[@]} > HISTORY_TURNS)); then
    USER_HISTORY=("${USER_HISTORY[@]:1}")
    ASSISTANT_HISTORY=("${ASSISTANT_HISTORY[@]:1}")
  fi
done

echo -e "\n${DIM}Chiusura della chat...${RESET}"
