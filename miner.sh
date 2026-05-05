#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# miner.sh — manage the Connito miner (train + model_io processes)
#
# Usage:
#   ./miner.sh start
#   ./miner.sh stop
#   ./miner.sh restart
#   ./miner.sh status
#   ./miner.sh log           # follow both logs (Ctrl-C to detach)
#   ./miner.sh log train     # follow training log only
#   ./miner.sh log model_io  # follow chain I/O log only
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

# ── paths ────────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Repo root for path resolution (matches connito.shared.config.find_project_root).
# Without this, launching from another cwd can break MinerConfig.from_path / expert_groups.
export CONNITO_ROOT="${CONNITO_ROOT:-$SCRIPT_DIR}"
CONFIG="$SCRIPT_DIR/checkpoints/miner/connito_key/connito_hotkey/legend2/config.yaml"
LOG_DIR="$SCRIPT_DIR/logs"
PID_DIR="$SCRIPT_DIR/run"

if [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
    PYTHON="$SCRIPT_DIR/.venv/bin/python"
else
    PYTHON="$(command -v python3)"
fi
if [[ -z "$PYTHON" || ! -x "$PYTHON" ]]; then
    echo "miner.sh: no Python interpreter found (.venv/bin/python or python3)" >&2
    exit 1
fi

TRAIN_LOG="$LOG_DIR/train.log"
MODEL_IO_LOG="$LOG_DIR/model_io.log"
TRAIN_PID="$PID_DIR/train.pid"
MODEL_IO_PID="$PID_DIR/model_io.pid"

# ── environment ──────────────────────────────────────────────────────────────
# Source .env so HF_TOKEN is available even when launched outside of a shell
# that already loaded it.
ENV_FILE="$SCRIPT_DIR/.env"
if [[ -f "$ENV_FILE" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    set +a
fi

export PYTHONPATH="$SCRIPT_DIR:${PYTHONPATH:-}"

# bf16 / torch.compile / VRAM tuning for RTX PRO 6000 Blackwell
export TORCHDYNAMO_CAPTURE_SCALAR_OUTPUTS=1   # required for torch.compile with scalar loss
export TOKENIZERS_PARALLELISM=false            # prevent HF tokenizer deadlocks under mp.spawn
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # better VRAM fragmentation handling
export NCCL_DEBUG=WARN                         # suppress noisy NCCL INFO logs
# Optional: uncomment if hf_transfer is installed for faster model downloads
# export HF_HUB_ENABLE_HF_TRANSFER=1

# ── helpers ──────────────────────────────────────────────────────────────────
_ensure_dirs() {
    mkdir -p "$LOG_DIR" "$PID_DIR"
}

_is_running() {
    local pid_file="$1"
    if [[ -f "$pid_file" ]]; then
        local pid
        pid=$(cat "$pid_file")
        if kill -0 "$pid" 2>/dev/null; then
            return 0  # running
        fi
    fi
    return 1  # not running
}

_start_process() {
    local name="$1"      # train | model_io
    local module="$2"    # Python module path
    local log_file="$3"
    local pid_file="$4"

    if _is_running "$pid_file"; then
        echo "[$name] already running (PID $(cat "$pid_file"))"
        return
    fi

    echo "[$name] starting..."
    (
        cd "$SCRIPT_DIR" || exit 1
        nohup "$PYTHON" -m "$module" \
            --path "$CONFIG" \
            >> "$log_file" 2>&1 &
        echo $! > "$pid_file"
    )
    local pid
    pid=$(cat "$pid_file")
    echo "[$name] started   PID=$pid  log=$log_file"
}

_stop_process() {
    local name="$1"
    local pid_file="$2"
    local signal="${3:-TERM}"

    if ! _is_running "$pid_file"; then
        echo "[$name] not running"
        rm -f "$pid_file"
        return
    fi

    local pid
    pid=$(cat "$pid_file")
    echo "[$name] stopping  PID=$pid ..."
    kill "-$signal" "$pid" 2>/dev/null || true

    # Wait up to 30 s for clean exit, then SIGKILL
    local waited=0
    while _is_running "$pid_file" && (( waited < 30 )); do
        sleep 1
        (( waited++ ))
    done

    if _is_running "$pid_file"; then
        echo "[$name] did not exit cleanly — sending SIGKILL"
        kill -9 "$pid" 2>/dev/null || true
    fi

    rm -f "$pid_file"
    echo "[$name] stopped"
}

# ── commands ─────────────────────────────────────────────────────────────────
_ensure_docker_paths() {
    # This host has /.dockerenv but uses a non-standard mount layout:
    #   repo  → /root/Connito   (not /data)
    #   data  → /data            (only checkpoints/ and metrics/)
    #
    # 1. /app/expert_groups must point to the real expert_groups directory so
    #    that any code path still using the Docker expert-group path works.
    # 2. /data/checkpoints must resolve to /root/Connito/checkpoints so that
    #    legacy /data references land on the canonical checkpoint tree.
    if [[ -f "/.dockerenv" ]]; then
        if [[ ! -e "/app/expert_groups" ]]; then
            mkdir -p /app
            ln -sfn "$SCRIPT_DIR/expert_groups" /app/expert_groups
            echo "[setup] Created /app/expert_groups → $SCRIPT_DIR/expert_groups"
        fi
        if [[ ! -L "/data/checkpoints" ]]; then
            mkdir -p /data
            rm -rf /data/checkpoints
            ln -sfn "$SCRIPT_DIR/checkpoints" /data/checkpoints
            echo "[setup] Created /data/checkpoints → $SCRIPT_DIR/checkpoints"
        fi
    fi
}

cmd_start() {
    _ensure_dirs
    _ensure_docker_paths
    echo "=== Starting Connito miner ==="
    echo "    config  : $CONFIG"
    echo "    logs    : $LOG_DIR"
    echo ""

    _start_process "train"    "connito.miner.train"    "$TRAIN_LOG"    "$TRAIN_PID"
    _start_process "model_io" "connito.miner.model_io" "$MODEL_IO_LOG" "$MODEL_IO_PID"

    echo ""
    echo "Both processes launched.  Use './miner.sh log' to follow output."
}

cmd_stop() {
    echo "=== Stopping Connito miner ==="
    _stop_process "train"    "$TRAIN_PID"
    _stop_process "model_io" "$MODEL_IO_PID"
    echo "Done."
}

cmd_restart() {
    cmd_stop
    echo ""
    sleep 2
    cmd_start
}

cmd_status() {
    echo "=== Connito miner status ==="
    echo ""

    for entry in "train:$TRAIN_PID:$TRAIN_LOG" "model_io:$MODEL_IO_PID:$MODEL_IO_LOG"; do
        local name="${entry%%:*}"
        local rest="${entry#*:}"
        local pid_file="${rest%%:*}"
        local log_file="${rest#*:}"

        if _is_running "$pid_file"; then
            local pid
            pid=$(cat "$pid_file")
            local cpu mem
            cpu=$(ps -p "$pid" -o %cpu= 2>/dev/null | xargs || echo "?")
            mem=$(ps -p "$pid" -o %mem= 2>/dev/null | xargs || echo "?")
            echo "  [$name]  RUNNING   PID=$pid  CPU=${cpu}%  MEM=${mem}%"
        else
            echo "  [$name]  STOPPED"
        fi

        # Show last 3 lines of log for quick health check
        if [[ -f "$log_file" ]]; then
            echo "           last log lines:"
            tail -n 3 "$log_file" 2>/dev/null | sed 's/^/             /'
        fi
        echo ""
    done

    # GPU status
    if command -v nvidia-smi &>/dev/null; then
        echo "  [GPU]"
        nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu \
            --format=csv,noheader,nounits 2>/dev/null \
            | awk -F',' '{printf "    %-36s  GPU=%s%%  VRAM=%s/%s MiB  Temp=%s°C\n", $1, $2, $3, $4, $5}'
        echo ""
    fi
}

cmd_log() {
    local target="${1:-both}"

    case "$target" in
        train)
            echo "=== Following train log (Ctrl-C to detach) ==="
            tail -f "$TRAIN_LOG"
            ;;
        model_io)
            echo "=== Following model_io log (Ctrl-C to detach) ==="
            tail -f "$MODEL_IO_LOG"
            ;;
        both|*)
            echo "=== Following both logs (Ctrl-C to detach) ==="
            echo "    [T] = train    [M] = model_io"
            echo ""
            # Use tail --follow on both files with labels; prefix each line with its tag
            tail -f "$TRAIN_LOG" -f "$MODEL_IO_LOG" 2>/dev/null \
            | awk '
                /==> .*train\.log <==/ { src="[T]"; next }
                /==> .*model_io\.log <==/ { src="[M]"; next }
                { print src " " $0 }
                BEGIN { src="[T]" }
            '
            ;;
    esac
}

# ── entry point ──────────────────────────────────────────────────────────────
CMD="${1:-help}"
shift 2>/dev/null || true

case "$CMD" in
    start)   cmd_start   ;;
    stop)    cmd_stop    ;;
    restart) cmd_restart ;;
    status)  cmd_status  ;;
    log)     cmd_log "${1:-both}" ;;
    *)
        cat <<'EOF'
Usage: ./miner.sh <command> [args]

  start          Start train + model_io processes
  stop           Gracefully stop both processes
  restart        Stop then start
  status         Show PID, CPU/MEM %, last log lines, GPU stats
  log            Follow both logs interleaved  (Ctrl-C to detach)
  log train      Follow training log only
  log model_io   Follow chain I/O log only
EOF
        ;;
esac
