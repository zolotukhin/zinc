#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ ! -f .env ]]; then
  echo "Missing .env in repo root" >&2
  exit 1
fi

source .env

rdna_node_var() {
  local suffix="$1"
  local fallback="${2:-}"
  local node="${ZINC_RDNA_NODE:-${ZINC_NODE:-}}"

  if [[ -n "$node" ]]; then
    local normalized
    normalized="$(printf '%s' "$node" | tr '[:lower:]-' '[:upper:]_')"
    normalized="${normalized//-/_}"
    local key="ZINC_${normalized}_${suffix}"
    if [[ -n "${!key:-}" ]]; then
      printf '%s' "${!key}"
      return
    fi
  fi

  local rdna_key="ZINC_RDNA_${suffix}"
  if [[ -n "${!rdna_key:-}" ]]; then
    printf '%s' "${!rdna_key}"
    return
  fi

  local generic_key="ZINC_${suffix}"
  if [[ -n "${!generic_key:-}" ]]; then
    printf '%s' "${!generic_key}"
    return
  fi

  printf '%s' "$fallback"
}

ZINC_HOST="$(rdna_node_var HOST)"
ZINC_PORT="$(rdna_node_var PORT 22)"
ZINC_USER="$(rdna_node_var USER root)"
REMOTE_DIR="$(rdna_node_var REMOTE_DIR /root/zinc)"
MODEL_PATH="$(rdna_node_var REMOTE_MODEL /root/models/Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf)"
PORT="$(rdna_node_var SERVER_PORT 9090)"
LOG_PATH="$(rdna_node_var REMOTE_LOG /tmp/zinc_${PORT}.log)"
# ROCm is the AMD backend; ZINC_RDNA_BACKEND=vulkan deploys the legacy Vulkan path.
BACKEND="${ZINC_RDNA_BACKEND:-rocm}"
case "$BACKEND" in
  rocm) SERVER_ENV="" ;;
  vulkan) SERVER_ENV="RADV_PERFTEST=coop_matrix" ;;
  *) echo "ZINC_RDNA_BACKEND must be rocm or vulkan" >&2; exit 1 ;;
esac

if [[ -z "$ZINC_HOST" ]]; then
  echo "Missing RDNA host. Set ZINC_RDNA_NODE=rdna1|rdna2 with ZINC_RDNA1_HOST/ZINC_RDNA2_HOST, or set ZINC_RDNA_HOST/ZINC_HOST." >&2
  exit 1
fi

do_sync=1
do_build=1
do_restart=1
do_healthcheck=1

usage() {
  cat <<EOF
Usage: scripts/deploy_rdna4_server.sh [options]

Options:
  --no-sync         Skip rsync to the remote node
  --no-build        Skip the remote ReleaseFast build
  --no-restart      Skip restarting the remote server
  --no-healthcheck  Skip final /health check
  --help            Show this help

Environment overrides:
  ZINC_RDNA_NODE    Optional selected node alias (for example rdna1 or rdna2)
  ZINC_REMOTE_DIR    Remote checkout path (default: $REMOTE_DIR)
  ZINC_REMOTE_MODEL  Remote model path (default: $MODEL_PATH)
  ZINC_SERVER_PORT   Remote server port (default: $PORT)
  ZINC_REMOTE_LOG    Remote log path (default: $LOG_PATH)
  ZINC_RDNA_BACKEND  rocm (default) or vulkan for the legacy AMD path
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-sync)
      do_sync=0
      ;;
    --no-build)
      do_build=0
      ;;
    --no-restart)
      do_restart=0
      ;;
    --no-healthcheck)
      do_healthcheck=0
      ;;
    --help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
  shift
done

ssh_target="${ZINC_USER}@${ZINC_HOST}"
ssh_cmd=(ssh -p "$ZINC_PORT" "$ssh_target")

if (( do_sync )); then
  echo "==> Syncing source to $ssh_target:$REMOTE_DIR"
  rsync -az --delete \
    --exclude '.git' \
    --exclude '.zig-cache' \
    --exclude 'zig-out' \
    --exclude 'node_modules' \
    --exclude '.DS_Store' \
    --exclude 'site' \
    -e "ssh -p $ZINC_PORT" \
    . "$ssh_target:$REMOTE_DIR/"
fi

if (( do_build )); then
  echo "==> Building on remote node"
  "${ssh_cmd[@]}" "cd '$REMOTE_DIR' && ./scripts/zig.sh build -Dbackend=$BACKEND -Doptimize=ReleaseFast"
fi

if (( do_restart )); then
  echo "==> Restarting server on port $PORT"
  "${ssh_cmd[@]}" "pid=\$(ss -ltnp | sed -n 's/.*:${PORT} .*pid=\\([0-9][0-9]*\\).*/\\1/p' | head -n1); if [ -n \"\$pid\" ]; then kill -KILL \"\$pid\" 2>/dev/null || true; sleep 1; fi; cd '$REMOTE_DIR' && nohup env $SERVER_ENV ./zig-out/bin/zinc --model '$MODEL_PATH' --port '$PORT' >'$LOG_PATH' 2>&1 </dev/null & echo \$!"
fi

if (( do_healthcheck )); then
  echo "==> Waiting for health check"
  for i in $(seq 1 60); do
    if "${ssh_cmd[@]}" "curl -fsS --max-time 2 http://127.0.0.1:${PORT}/health" 2>/dev/null; then
      echo ""
      echo "==> Server healthy after ${i}s"
      break
    fi
    if (( i == 60 )); then
      echo "==> Health check failed after 60s" >&2
      exit 1
    fi
    sleep 1
  done
fi
