#!/usr/bin/env bash
# SAVAGENIGHTS LLABS — One-command end-to-end deployer for DeepSeek-V4.1-Flash-1214
# (All-40-Layer EXL3 3.0bpw + 4-bit MTP + Unlocked Sampling · NVIDIA Hyperflare TP=2) on 2x DGX Spark (GB10).
#
# Run on the PRIMARY DGX Spark (rank 0 / head). It will:
#   1. Bootstrap scripts/local.sh (if --worker is passed and local.sh does not exist)
#   2. Preflight both GB10 Sparks (GPUs, passwordless SSH, 200G CX7 RoCE links, disk, memory)
#   3. Verify/install native flare CLI on both Sparks
#   4. Clone & patch local-inference-lab/hyperflare-recipes @ 36505f3 + Ignition GB10 UMA patches on both Sparks
#   5. SHA-256 verify & download PixelML 3.0bpw (67 files) + Base 1214 FP8 Engram shards 47-48 (4 files)
#   6. Build ExLlamaV3 (sm_121a) and convert 622 backbone non-routed + 4-bit EXL3 mtp.{0,1,2} (skipped if already converted)
#   7. Stage zero-copy 48-shard unified checkpoint (192,495 tensors, 422.05 GB) in ./flare-src
#   8. Compile & export custom TP=2 Hyperflare core (110 CUDA graphs, 1M ctx, C16, unlocked sampling, BF16 vision)
#   9. Install & enable power-outage-resilient systemd autostart (dsv41-1214-hyperflare.service, Linger=yes)
#  10. Start Hyperflare TP=2 on port 8889 and run live smoke test (temp=0.01 arithmetic + BF16 vision + tok/s)
#
# Usage:
#   ./deploy.sh --worker user@10.100.32.2 [--converted-dir /path/to/converted] [--force-verify] [--no-autostart] [--no-start] [--no-smoke]
#   ./deploy.sh --dry-run
set -euo pipefail
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1
cd "$(dirname "$(readlink -f "$0")")"

CLI_WORKER=""
CLI_PORT=""
CLI_CONVERTED=""
FORCE_VERIFY=0
SINGLE_NODE_CONVERT=0
INSTALL_AUTOSTART=1
DO_START=1
DO_SMOKE=1
DRY_RUN=0

while (( $# )); do
  case "$1" in
    --worker) shift; CLI_WORKER="${1:-}" ;;
    --port) shift; CLI_PORT="${1:-}" ;;
    --converted-dir) shift; CLI_CONVERTED="${1:-}" ;;
    --force-verify) FORCE_VERIFY=1 ;;
    --single-node-convert) SINGLE_NODE_CONVERT=1 ;;
    --no-autostart) INSTALL_AUTOSTART=0 ;;
    --no-start) DO_START=0; DO_SMOKE=0 ;;
    --no-smoke) DO_SMOKE=0 ;;
    --dry-run) DRY_RUN=1 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    *) echo "ERROR: unknown flag: $1" >&2; exit 2 ;;
  esac
  shift
done

if (( DRY_RUN )) && [[ -z "$CLI_WORKER" && ! -f scripts/local.sh ]]; then
  echo "[dry-run] Would run phases: preflight -> flare -> recipes -> download -> exl3 -> convert -> stage -> export"
  (( INSTALL_AUTOSTART )) && echo "[dry-run] Would install & enable systemd user unit dsv41-1214-hyperflare.service (Linger=yes)"
  (( DO_START )) && echo "[dry-run] Would start Hyperflare TP=2 on :8889 (rendezvous :29600)"
  (( DO_SMOKE )) && echo "[dry-run] Would run tools/smoke_test.py against http://127.0.0.1:8889"
  echo "[dry-run] No scripts/local.sh found; pass --worker user@<secondary-200g-ip> to configure a real deploy."
  exit 0
fi

if [[ ! -f scripts/local.sh ]]; then
  if [[ -n "$CLI_WORKER" ]]; then
    cp scripts/local.sh.example scripts/local.sh
    sed -i "s|^WORKER=.*|WORKER=${CLI_WORKER}|" scripts/local.sh
    [[ -z "$CLI_PORT" ]] || sed -i "s|^PORT=.*|PORT=${CLI_PORT}|" scripts/local.sh
    [[ -z "$CLI_CONVERTED" ]] || printf '\nCONVERTED_DIR=%q\n' "$CLI_CONVERTED" >> scripts/local.sh
    echo "[deploy.sh] Created scripts/local.sh (WORKER=$CLI_WORKER)"
  else
    echo "ERROR: scripts/local.sh not found. Pass --worker user@<secondary-200g-ip> or copy scripts/local.sh.example -> scripts/local.sh" >&2
    exit 1
  fi
fi

[[ -z "$CLI_WORKER" ]] || export WORKER="$CLI_WORKER"
[[ -z "$CLI_PORT" ]] || export PORT="$CLI_PORT"
[[ -z "$CLI_CONVERTED" ]] || export CONVERTED_DIR="$CLI_CONVERTED"
(( SINGLE_NODE_CONVERT == 1 )) && export CONVERT_PARALLEL=0

source ./scripts/config.sh
mkdir -p "$LOG_DIR"

echo "================================================================================"
echo " SAVAGENIGHTS LLABS | DeepSeek-V4.1-Flash-1214 (3.0bpw Hyperflare) | 2x GB10 TP=2"
echo " Head: $(hostname)  |  Worker: $WORKER  |  Port: $PORT  |  Profile: $FLARE_PROFILE"
echo "================================================================================"

if (( DRY_RUN )); then
  echo "[dry-run] Would run phases: preflight -> flare -> recipes -> download -> exl3 -> convert -> stage -> export"
  (( INSTALL_AUTOSTART )) && echo "[dry-run] Would install & enable systemd user unit dsv41-1214-hyperflare.service (Linger=yes)"
  (( DO_START )) && echo "[dry-run] Would start Hyperflare TP=2 on :$PORT (rendezvous :$FLARE_RENDEZVOUS_PORT)"
  (( DO_SMOKE )) && echo "[dry-run] Would run tools/smoke_test.py against http://127.0.0.1:$PORT"
  exit 0
fi

prep_args=()
(( FORCE_VERIFY == 1 )) && prep_args+=(--force-verify)
(( SINGLE_NODE_CONVERT == 1 )) && prep_args+=(--single-node-convert)

for phase in preflight flare recipes download exl3 convert stage export; do
  log ">>> Running phase: $phase (log: $LOG_DIR/deploy-${phase}.log)"
  ./scripts/prepare.sh --only "$phase" "${prep_args[@]}" 2>&1 | tee "$LOG_DIR/deploy-${phase}.log"
done

if (( INSTALL_AUTOSTART )); then
  log ">>> Installing power-outage-resilient systemd autostart (dsv41-1214-hyperflare.service)"
  ./autostart/install-autostart.sh 2>&1 | tee "$LOG_DIR/deploy-autostart.log"
fi

if (( DO_START )); then
  if (( INSTALL_AUTOSTART )); then
    log ">>> Starting dsv41-1214-hyperflare.service via systemd"
    systemctl --user restart dsv41-1214-hyperflare.service
    t0=$SECONDS
    until curl -sf --max-time 5 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
      systemctl --user is-active --quiet dsv41-1214-hyperflare.service || {
        journalctl --user -u dsv41-1214-hyperflare.service -n 40 --no-pager >&2 || true
        die "dsv41-1214-hyperflare.service exited before becoming ready"
      }
      (( SECONDS - t0 < 600 )) || die "timed out waiting for :$PORT"
      sleep 3
    done
    log ">>> dsv41-1214-hyperflare.service LIVE on :$PORT in $((SECONDS - t0))s"
  else
    log ">>> Starting Hyperflare TP=2 via ./start.sh"
    ./start.sh restart 2>&1 | tee "$LOG_DIR/deploy-start.log"
  fi
fi

if (( DO_SMOKE )); then
  log ">>> Running live smoke test (temp=0.01 arithmetic, BF16 vision, streaming tok/s)"
  python3 tools/smoke_test.py --port "$PORT" --model "$SERVED_NAME" 2>&1 | tee "$LOG_DIR/deploy-smoke.log"
fi

echo
log "DEPLOYMENT COMPLETE!"
echo "  API Base URL : http://$(hostname -I | awk '{print $1}'):$PORT/v1"
echo "  Model ID     : $SERVED_NAME"
echo "  Status       : ./status.sh"
echo "  Logs         : journalctl --user -u dsv41-1214-hyperflare -f"
