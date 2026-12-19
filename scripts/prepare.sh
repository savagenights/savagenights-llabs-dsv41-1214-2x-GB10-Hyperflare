#!/usr/bin/env bash
# Modular 8-phase preparation pipeline for SAVAGENIGHTS 3.0bpw Hyperflare TP=2 on 2x DGX Spark (GB10).
# Every phase is idempotent & resumable.
#
# Phases:
#   preflight  - Check GB10 GPUs, passwordless SSH, 200G CX7 RoCE links, disk, and memory on both Sparks
#   flare      - Verify/install flare CLI (v0.7.5+) on both Sparks
#   recipes    - Clone pinned local-inference-lab/hyperflare-recipes @ 36505f3, build .venv, apply GB10 3bpw + Ignition patches identically on BOTH Sparks
#   download   - SHA-256 verify & download PixelML 3bpw (67 files) + Base 1214 FP8 Engram shards 47-48 (4 files)
#   exl3       - Build turboderp ExLlamaV3 (sm_121a aarch64) for non-routed + 4-bit MTP EXL3 conversion
#   convert    - Convert 622 backbone non-routed + 4-bit EXL3 mtp.{0,1,2} across both Sparks (skips if CONVERTED_DIR already has 47 valid shards!)
#   stage      - Stage zero-copy 48-shard unified checkpoint in FLARE_SRC_DIR (192,495 tensors, 422.05 GB)
#   export     - Compile & export custom TP=2 Hyperflare core via scripts/export-core.sh
#
# Usage:
#   ./scripts/prepare.sh --only <phase> [--force-verify] [--single-node-convert]
set -euo pipefail
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh
source ./scripts/nodes.sh

ONLY=""
FORCE_VERIFY=0
while (( $# )); do
  case "$1" in
    --only) shift; ONLY="${1:-}" ;;
    --force-verify) FORCE_VERIFY=1 ;;
    --single-node-convert) CONVERT_PARALLEL=0 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
  shift
done

run_preflight() {
  check_workers
  need_worker 1
  detect_links
  log "Head GPU  : $(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | head -n 1)"
  log "Worker GPU: $(worker 1 'nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | head -n 1')"
  local h_mem w_mem h_disk w_disk
  h_mem=$(awk '/^MemAvailable:/ {printf "%.1f", $2/1048576}' /proc/meminfo)
  w_mem=$(worker 1 "awk '/^MemAvailable:/ {printf \"%.1f\", \$2/1048576}' /proc/meminfo")
  h_disk=$(df -h "$HOME" | awk 'NR==2{print $4}')
  w_disk=$(worker 1 'df -h "$HOME" | awk "NR==2{print \$4}"')
  log "Memory    : head=${h_mem} GiB avail | worker=${w_mem} GiB avail"
  log "Disk free : head=${h_disk} | worker=${w_disk}"
  log "RoCE rails: head=${NODE_HCAS[0]} | worker=${NODE_HCAS[1]} | link=${LINK_HEAD_ADDR[1]:-$MASTER_ADDR}"
}

run_flare() {
  check_workers; need_worker 1
  if [[ -x "$FLARE_BIN" ]]; then
    log "Head flare CLI: $("$FLARE_BIN" --version 2>&1)"
  else
    log "Installing flare CLI on primary Spark..."
    curl -fsSL https://get.hyperflare.ai/install.sh | sh
    [[ -x "$FLARE_BIN" ]] || die "flare CLI still not found at $FLARE_BIN after install"
  fi
  if worker 1 "test -x $FLARE_WORKER_BIN"; then
    log "Worker flare CLI: $(worker 1 "$FLARE_WORKER_BIN --version 2>&1")"
  else
    log "Installing flare CLI on secondary Spark..."
    worker 1 'curl -fsSL https://get.hyperflare.ai/install.sh | sh'
    worker 1 "test -x $FLARE_WORKER_BIN" || die "flare CLI not found at $FLARE_WORKER_BIN on worker"
  fi
}

setup_recipes_on_host() {
  local dir="$1"
  mkdir -p "$(dirname "$dir")"
  if [[ ! -d "$dir/.git" ]]; then
    git clone "$RECIPES_REPO" "$dir"
  fi
  (
    cd "$dir"
    git fetch origin --quiet
    git checkout --force "$RECIPES_REF"
    git reset --hard "$RECIPES_REF"
  )
}

run_recipes() {
  check_workers; need_worker 1
  local patch_file="$PWD/patches/hyperflare-recipes-36505f3-gb10-3bpw.patch"
  [[ -s "$patch_file" ]] || die "missing patch file $patch_file"

  log "Preparing pinned hyperflare-recipes @ ${RECIPES_REF:0:7} on head ($RECIPES_DIR)..."
  setup_recipes_on_host "$RECIPES_DIR"
  (
    cd "$RECIPES_DIR"
    git apply --check "$patch_file" && git apply "$patch_file"
    if [[ ! -x ".venv/bin/ignition" ]]; then
      command -v uv >/dev/null 2>&1 || die "uv is required to install hyperflare-recipes .venv (https://docs.astral.sh/uv/)"
      uv sync
    fi
  )
  python3 tools/patch_ignition_gb10.py --venv "$RECIPES_DIR/.venv"

  log "Preparing pinned hyperflare-recipes @ ${RECIPES_REF:0:7} on worker ($WORKER_RECIPES_DIR)..."
  worker 1 "
    set -euo pipefail
    mkdir -p \"\$(dirname $WORKER_RECIPES_DIR)\"
    if [ ! -d $WORKER_RECIPES_DIR/.git ]; then
      git clone '$RECIPES_REPO' $WORKER_RECIPES_DIR
    fi
    cd $WORKER_RECIPES_DIR
    git fetch origin --quiet
    git checkout --force '$RECIPES_REF'
    git reset --hard '$RECIPES_REF'
  "
  worker 1 "cd $WORKER_RECIPES_DIR && git apply -" < "$patch_file"
  worker 1 "
    set -euo pipefail
    cd $WORKER_RECIPES_DIR
    if [ ! -x .venv/bin/ignition ]; then
      export PATH=\"\$HOME/.local/bin:\$PATH\"
      uv sync
    fi
  "
  worker 1 "python3 - --venv $WORKER_RECIPES_DIR/.venv" < tools/patch_ignition_gb10.py

  # Verify identical SHA-256 hashes of all 5 patched recipe files across both Sparks
  local files=(
    hyperflare_recipes/components/paged_schedule.py
    hyperflare_recipes/components/projection_overlap.py
    hyperflare_recipes/recipes/deepseek41/bootstrap.py
    hyperflare_recipes/recipes/deepseek41/recipe.py
    hyperflare_recipes/recipes/deepseek41/staged.py
  )
  local h_sum w_sum
  h_sum=$(cd "$RECIPES_DIR" && sha256sum "${files[@]}")
  w_sum=$(worker 1 "cd $WORKER_RECIPES_DIR && sha256sum ${files[*]}")
  [[ "$h_sum" == "$w_sum" ]] || die "Recipe patch SHA-256 mismatch between head and worker!"
  log "Verified identical patched hyperflare-recipes + Ignition on both Sparks!"
}

run_download() {
  mkdir -p "$STATE_DIR"
  local p_snap e_snap p_stamp e_stamp v_args=()
  p_snap="$(model_cache_dir)/snapshots/$(snapshot_rev)"
  e_snap="$(engram_cache_dir)/snapshots/$(engram_rev)"
  p_stamp="$STATE_DIR/sha256-pixelml-${MODEL_REVISION:0:8}.json"
  e_stamp="$STATE_DIR/sha256-engram-${ENGRAM_REVISION:0:8}.json"
  (( FORCE_VERIFY == 1 )) && v_args+=(--force)

  # Ensure PixelML-1214 3bpw snapshot exists & passes pinned SHA-256
  if ! python3 tools/verify_sha256.py --dir "$p_snap" --manifest manifests/pixelml-1214-dd1c6a72.sha256 --stamp "$p_stamp" --remove-bad "${v_args[@]}"; then
    log "Downloading missing/repaired PixelML-1214 3bpw files (~223 GB)..."
    python3 - "$MODEL_ID" "$MODEL_REVISION" "$HF_CACHE" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], cache_dir=sys.argv[3] + "/hub")
PY
    python3 tools/verify_sha256.py --dir "$p_snap" --manifest manifests/pixelml-1214-dd1c6a72.sha256 --stamp "$p_stamp" --force
  fi

  # Ensure Base 1214 Engram shards 47-48 exist & pass pinned SHA-256
  if ! python3 tools/verify_sha256.py --dir "$e_snap" --manifest manifests/engram-1214-8108c1f4.sha256 --stamp "$e_stamp" --remove-bad "${v_args[@]}"; then
    log "Downloading missing/repaired Base 1214 FP8 Engram shards 47-48 (~203 GB)..."
    python3 - "$ENGRAM_ID" "$ENGRAM_REVISION" "$HF_CACHE" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id=sys.argv[1],
    revision=sys.argv[2],
    cache_dir=sys.argv[3] + "/hub",
    allow_patterns=["model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors", "config.json", "model.safetensors.index.json"],
)
PY
    python3 tools/verify_sha256.py --dir "$e_snap" --manifest manifests/engram-1214-8108c1f4.sha256 --stamp "$e_stamp" --force
  fi
  log "All 71 pinned checkpoint & Engram files SHA-256 verified!"
}

run_exl3() {
  if [[ -d "$EXL3_BUILD_DIR/site-packages/exllamav3" ]]; then
    log "ExLlamaV3 sm_121a build already present at $EXL3_BUILD_DIR/site-packages"
    return 0
  fi
  mkdir -p "$EXL3_BUILD_DIR"
  if [[ ! -d "$EXL3_BUILD_DIR/src/.git" ]]; then
    git clone "$EXL3_REPO" "$EXL3_BUILD_DIR/src"
  fi
  ( cd "$EXL3_BUILD_DIR/src" && git fetch origin --quiet && git checkout --force "$EXL3_REF" )
  python3 tools/patch_exllamav3_aarch64.py "$EXL3_BUILD_DIR/src"
  log "Building ExLlamaV3 sm_121a extension inside $BASE_IMAGE..."
  docker run --rm --gpus all \
    -v "$EXL3_BUILD_DIR:/work" \
    -e TORCH_CUDA_ARCH_LIST="12.1a" \
    "$BASE_IMAGE" bash -lc '
      set -euo pipefail
      pip install --no-build-isolation --no-deps --target /work/site-packages /work/src
    '
  log "Built ExLlamaV3 sm_121a extension in $EXL3_BUILD_DIR/site-packages"
}

run_convert() {
  local conv_shards=0
  [[ -d "$CONVERTED_DIR" ]] && conv_shards=$(find "$CONVERTED_DIR" -maxdepth 1 -name "model-*-of-00047.safetensors" 2>/dev/null | wc -l)
  if (( conv_shards >= 46 )) && [[ -s "$CONVERTED_DIR/model.safetensors.index.json" && -s "$CONVERTED_DIR/config.json" ]]; then
    log "Converted 3.0bpw + 4-bit MTP checkpoint already complete in $CONVERTED_DIR ($conv_shards shards)"
    return 0
  fi
  local p_snap="$(model_cache_dir)/snapshots/$(snapshot_rev)"
  [[ -d "$p_snap" ]] || die "PixelML snapshot missing at $p_snap (run --only download first)"
  local e_snap="$(engram_cache_dir)/snapshots/$(engram_rev)"
  [[ -s "$e_snap/model-00047-of-00048.safetensors" && -s "$e_snap/model-00048-of-00048.safetensors" ]] || die "Engram shards missing at $e_snap (run --only download first; converter shard 47 reads layers.{1,14}.engram.* from them)"
  [[ -d "$EXL3_BUILD_DIR/site-packages/exllamav3" ]] || die "ExLlamaV3 build missing (run --only exl3 first)"
  mkdir -p "$CONVERTED_DIR"
  log "Converting 622 backbone non-routed + 4-bit EXL3 mtp.{0,1,2} into $CONVERTED_DIR (resumable per shard)..."
  docker run --rm --gpus all --ipc=host \
    -v "$p_snap:/in:ro" \
    -v "$e_snap:/engram:ro" \
    -v "$CONVERTED_DIR:/out" \
    -v "$EXL3_BUILD_DIR/site-packages:/exl3:ro" \
    -v "$PWD/tools:/tools:ro" \
    -e PYTHONPATH="/exl3" \
    -e HF_HUB_DISABLE_TELEMETRY=1 \
    "$BASE_IMAGE" \
    python3 /tools/convert_pixelml_to_tf.py --src-model /in --src-engram /engram --dst /out --mtp-expert-bits "$MTP_EXPERT_BITS"
}

run_stage() {
  local e_snap="$(engram_cache_dir)/snapshots/$(engram_rev)"
  [[ -s "$CONVERTED_DIR/model.safetensors.index.json" ]] || die "missing converted shards at $CONVERTED_DIR (run --only convert or point CONVERTED_DIR in scripts/local.sh)"
  [[ -s "$e_snap/model-00047-of-00048.safetensors" ]] || die "missing Engram shards at $e_snap (run --only download)"
  python3 tools/stage_flare_checkpoint.py --converted "$CONVERTED_DIR" --engram "$e_snap" --out "$FLARE_SRC_DIR"
}

run_export() {
  ./scripts/export-core.sh
}

if [[ -n "$ONLY" ]]; then
  case "$ONLY" in
    preflight) run_preflight ;;
    flare)     run_flare ;;
    recipes)   run_recipes ;;
    download)  run_download ;;
    exl3)      run_exl3 ;;
    convert)   run_convert ;;
    stage)     run_stage ;;
    export)    run_export ;;
    *) die "unknown phase '$ONLY' (expected: preflight|flare|recipes|download|exl3|convert|stage|export)" ;;
  esac
  exit 0
fi

for phase in preflight flare recipes download exl3 convert stage export; do
  log "=== Phase: $phase ==="
  "run_${phase}"
done
