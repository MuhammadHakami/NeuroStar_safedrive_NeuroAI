#!/usr/bin/env bash
# Closed-loop Track 3 run of the agent on both benchmarks, then the local Track 3 score.
#   CARLA_ROOT=/path/to/carla0915 bash scripts/track3.sh <tag> [slots=8] <carla_f routes dir> <b2d_c routes dir>
# Results: work_dirs/track3/<tag>/{carla_f,b2d_c}/*.json (the route files that are uploaded) and score.txt.
# GPU (default 0) holds every slot; B2D-C towns with traffic need about 8-9 GB per slot (CARLA server + agent).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
TAG="${1:?tag}"; SLOTS="${2:-8}"
ROUTES_F="$(realpath "${3:?carla_f routes dir}")"; ROUTES_C="$(realpath "${4:?b2d_c routes dir}")"
: "${CARLA_ROOT:?set CARLA_ROOT to the CARLA 0.9.15 folder}"; export CARLA_ROOT
export PYTHONPATH="${PWD}" TOKENIZERS_PARALLELISM=false SAFEDRIVE_SAVE_VIZ="${SAFEDRIVE_SAVE_VIZ:-0}" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2   # several agents share the CPU
GPU="${GPU:-0}"
CKPT="$(realpath "${CKPT:-ckpts/safedrive-vla/safedrive_vla/model.ckpt}")"
OUT=work_dirs/track3/$TAG
run() {  # name routes agent base_port
  # A route that is alive is never cut and run again; only crashes are re-run (a second attempt would replace a result).
  python tools/run_distributed_eval.py --routes-dir "$2" --output-dir "$OUT/$1" --agent "$3" --launch-gap 25 \
    --route-walltime 14400 --carla-grace 14400 \
    --agent-config "$CKPT" --gpu-ids "$(printf "$GPU,%.0s" $(seq "$SLOTS") | sed 's/,$//')" --base-port "$4" --base-tm-port "$(( $4 + 5000 ))"
}
PORT="${PORT:-2000}"
run carla_f "$ROUTES_F" team_code/agent_track3_carla_f.py "$PORT"
run b2d_c "$ROUTES_C" team_code/agent_track3_b2d_c.py "$PORT"
python tools/track3_score.py --carla-f "$OUT/carla_f" --b2d-c "$OUT/b2d_c" --routes-f "$ROUTES_F" --routes-c "$ROUTES_C" | tee "$OUT/score.txt"
