#!/usr/bin/env bash
# bench-pi.sh - milestone 9: rpi-llm against llama.cpp on the same Raspberry Pi.
#
# Run on the Pi (Raspberry Pi OS Lite 64-bit), from a directory holding:
#   rpi-llm                      the static binary (make, on the PC or the Pi)
#   models/*.asmbin              rpi-llm models (scripts/export-qwen3.sh)
#   models/*.gguf                llama.cpp models (optional)
# llama.cpp is optional: give its build directory as LLAMA=/path/to/build/bin.
#
#   ./bench-pi.sh                     everything, results in bench-<date>/
#   THREADS="1 4" ./bench-pi.sh       fewer thread counts
#   GEN=32 PP=64 ./bench-pi.sh        shorter runs
#
# What is measured, per model and thread count:
#   rpi-llm run    prompt processing (PP tokens of raw text) and generation
#                  (GEN tokens), as rpi-llm reports them on stderr
#   llama-bench    pp PP and tg GEN, the same sizes (if LLAMA is set)
#   HTTP           rpi-llm serve: one chat request cold, then the same system
#                  prompt with a new question (prefix cache), and the same
#                  through llama-server if present
# Also: the CPU, memory, temperature and throttling state before and after,
# because a Pi 3 without a heatsink slows down under a long load.

set -u
cd "$(dirname "$0")"
BIN=${BIN:-./rpi-llm}
THREADS=${THREADS:-"1 2 3 4"}
PP=${PP:-128}
GEN=${GEN:-64}
CTX=${CTX:-512}
PORT=${PORT:-18080}
LLAMA=${LLAMA:-}
OUT=bench-$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT"
SUMMARY=$OUT/summary.md

say() { echo "$*" | tee -a "$SUMMARY"; }

state() {   # temperature and throttle flags, if vcgencmd exists
    local t=""
    command -v vcgencmd >/dev/null && t="$(vcgencmd measure_temp) $(vcgencmd get_throttled)"
    [ -r /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq ] &&
        t="$t cpu0 $(( $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq) / 1000 )) MHz"
    echo "$t"
}

cool_down() {   # wait until the SoC is below 60 C (at most 2 minutes)
    command -v vcgencmd >/dev/null || return 0
    for _ in $(seq 24); do
        local c; c=$(vcgencmd measure_temp | tr -dc '0-9.' | cut -d. -f1)
        [ "${c:-0}" -lt 60 ] && return 0
        sleep 5
    done
}

# A fixed English prompt, long enough for PP tokens with every model.
prompt_text() {
    local para="The Raspberry Pi is a series of small single-board computers developed in the United Kingdom by the Raspberry Pi Foundation in association with Broadcom. It was first sold in 2012 to promote the teaching of basic computer science in schools, and it later became popular with hobbyists for robotics, home automation and media centres, because it is cheap, quiet and uses very little power. "
    for _ in 1 2 3 4 5 6; do printf '%s' "$para"; done
}

# ---------------------------------------------------------------------------
say "# rpi-llm benchmark, $(date -u +%Y-%m-%dT%H:%MZ)"
say ""
say "- board: $( { tr -d '\0' < /proc/device-tree/model; } 2>/dev/null || echo unknown)"
say "- kernel: $(uname -srm)"
say "- memory: $(free -m | awk '/^Mem:/ {print $2 " MiB total, " $7 " MiB available"}')"
say "- governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo n/a)"
say "- state at start: $(state)"
say "- sizes: PP=$PP prompt tokens, GEN=$GEN generated tokens, ctx $CTX"
say ""

[ -x "$BIN" ] || { echo "no $BIN here" >&2; exit 1; }

ASMBINS=$(ls models/*.asmbin 2>/dev/null)
GGUFS=$(ls models/*.gguf 2>/dev/null)

# The prompt cut to PP tokens of each model's tokenizer (the same for all
# Qwen3 files): tokenize, keep PP ids, detokenize.
PROMPT_FILE=$OUT/prompt.txt
first=$(echo "$ASMBINS" | head -1)
if [ -n "$first" ]; then
    ids=$(prompt_text | "$BIN" tokenize "$first" | cut -d, -f1-"$PP")
    "$BIN" detokenize "$first" "$ids" > "$PROMPT_FILE"
fi

# --- rpi-llm run --------------------------------------------------------------
say "## rpi-llm run (raw prompt, greedy)"
say ""
say "| model | threads | prompt tok/s | gen tok/s | gen tokens | state after |"
say "|---|---|---|---|---|---|"
for m in $ASMBINS; do
    cat "$m" > /dev/null          # into the page cache: time the CPU, not the SD card
    for t in $THREADS; do
        cool_down
        log=$OUT/run-$(basename "$m" .asmbin)-t$t.log
        "$BIN" run "$m" --raw --ctx "$CTX" -n "$GEN" -t "$t" < "$PROMPT_FILE" > /dev/null 2> "$log"
        pp=$(awk '/^prompt:/ {print $4}' "$log")
        tg=$(awk '/^generated:/ {print $4}' "$log")
        n=$(awk '/^generated:/ {print $2}' "$log")
        say "| $(basename "$m") | $t | ${pp:-error} | ${tg:-error} | ${n:-?} | $(state) |"
    done
done
say ""

# --- llama.cpp ----------------------------------------------------------------
if [ -n "$LLAMA" ] && [ -x "$LLAMA/llama-bench" ] && [ -n "$GGUFS" ]; then
    say "## llama.cpp llama-bench (pp$PP, tg$GEN)"
    say ""
    say "llama.cpp: $("$LLAMA/llama-bench" --version 2>&1 | head -1)"
    say ""
    for g in $GGUFS; do
        cool_down
        "$LLAMA/llama-bench" -m "$g" -p "$PP" -n "$GEN" -t "$(echo $THREADS | tr ' ' ,)" -r 2 -o md \
            2> "$OUT/llama-bench-$(basename "$g" .gguf).err" | tee -a "$SUMMARY"
        say ""
        say "state after: $(state)"
        say ""
    done
else
    say "(llama.cpp skipped: set LLAMA=/path/to/llama.cpp/build/bin, with models/*.gguf)"
    say ""
fi

# --- HTTP ---------------------------------------------------------------------
wait_port() {
    for _ in $(seq 600); do
        curl -s -o /dev/null "http://127.0.0.1:$PORT/health" && return 0
        sleep 0.1
    done
    return 1
}

chat_body() {   # $1 = system prompt, $2 = question, $3 = max tokens
    printf '{"messages":[{"role":"system","content":"%s"},{"role":"user","content":"%s"}],"max_tokens":%s,"temperature":0}' \
        "$1" "$2" "$3"
}

SYS="You are a helpful assistant running on a Raspberry Pi 3. Answer briefly and precisely. $(prompt_text | cut -c1-600)"
http_round() {   # $1 = label; prints a table row per request
    local label=$1
    for q in "What is a Raspberry Pi?" "Name three uses for one."; do
        local t0 t1 body
        t0=$(date +%s.%N)
        body=$(curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
            -d "$(chat_body "$SYS" "$q" "$GEN")")
        t1=$(date +%s.%N)
        local ptok ctok
        ptok=$(echo "$body" | grep -o '"prompt_tokens":[0-9]*' | cut -d: -f2)
        ctok=$(echo "$body" | grep -o '"completion_tokens":[0-9]*' | cut -d: -f2)
        echo "$body" >> "$OUT/http-replies.jsonl"
        if [ -z "$ptok" ]; then                   # an error: show its message
            ptok="error: $(echo "$body" | grep -o '"message":"[^"]*"' | cut -d'"' -f4)"
        fi
        say "| $label | $q | ${ptok:-?} | ${ctok:-?} | $(awk "BEGIN {printf \"%.2f\", $t1 - $t0}") |"
    done
}

say "## HTTP: two chat requests sharing a system prompt (the second reuses the KV cache)"
say ""
say "| server | question | prompt tokens | completion tokens | seconds |"
say "|---|---|---|---|---|"
T_MAX=$(echo "$THREADS" | tr ' ' '\n' | sort -n | tail -1)
for m in $ASMBINS; do
    cat "$m" > /dev/null          # into the page cache: time the CPU, not the SD card
    cool_down
    "$BIN" serve "$m" --port "$PORT" --ctx "$CTX" -t "$T_MAX" 2> "$OUT/serve-$(basename "$m" .asmbin).log" &
    pid=$!
    if wait_port; then http_round "rpi-llm $(basename "$m")"; else say "| rpi-llm $(basename "$m") | did not start | | | |"; fi
    kill $pid; wait $pid 2>/dev/null
done
if [ -n "$LLAMA" ] && [ -x "$LLAMA/llama-server" ]; then
    for g in $GGUFS; do
        cool_down
        "$LLAMA/llama-server" -m "$g" --port "$PORT" -c "$CTX" -t "$T_MAX" -np 1 \
            > "$OUT/llama-server-$(basename "$g" .gguf).log" 2>&1 &
        pid=$!
        if wait_port; then http_round "llama-server $(basename "$g")"; else say "| llama-server | did not start | | | |"; fi
        kill $pid; wait $pid 2>/dev/null
    done
fi
say ""
say "rpi-llm's own per-request speeds (prompt / generated tok/s, cached positions) are in $OUT/serve-*.log."
say ""
say "- state at end: $(state)"
echo
echo "results: $SUMMARY"
