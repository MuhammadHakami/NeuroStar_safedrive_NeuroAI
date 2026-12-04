#!/usr/bin/env bash
# The build on routes it was never tuned or judged on: the B2D-C routes of benchmark/data/b2d_c that are not track routes, then some
# of them under changed weather and traffic (tools/make_scenes.py). The reports read the result files and the route files only.
#   T3_START=work_dirs/start_memory.pt CARLA_ROOT=/path/to/carla0915 GPU=0 bash scripts/robustness.sh <tag> <slots> <the track's b2d_c routes dir> [set ...]
# Sets: nontrack (110 routes), then the ten scene settings; default: all of them, in that order. Results: work_dirs/track3/<tag>_<set>/b2d_c.
# A finished route is skipped on a rerun. One slot = one CARLA server + one agent, 8-9 GB of GPU memory.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
TAG="${1:?tag}"; SLOTS="${2:?slots}"; TRACK="$(realpath "${3:?b2d_c routes dir of the track}")"; shift 3
: "${CARLA_ROOT:?set CARLA_ROOT to the CARLA 0.9.15 folder}"; export CARLA_ROOT
export PYTHONPATH="${PWD}" TOKENIZERS_PARALLELISM=false SAFEDRIVE_SAVE_VIZ="${SAFEDRIVE_SAVE_VIZ:-0}" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2   # several agents share the CPU
GPU="${GPU:-0}"; PORT="${PORT:-2000}"; R=work_dirs/robustness/routes
CKPT="$(realpath "${CKPT:-ckpts/safedrive-vla/safedrive_vla/model.ckpt}")"
python tools/make_scenes.py "$TRACK" "$R"
SCENES="$(cd "$R" && ls -d */ | tr -d / | grep -v '^nontrack$' | tr '\n' ' ')"
for s in ${*:-nontrack $SCENES}; do
  # as scripts/track3.sh: a route that is alive is never cut and run again; only crashes are re-run
  python tools/run_distributed_eval.py --routes-dir "$R/$s" --output-dir "work_dirs/track3/${TAG}_$s/b2d_c" --agent team_code/agent_track3_b2d_c.py --launch-gap 25 \
    --route-walltime 14400 --carla-grace 14400 \
    --agent-config "$CKPT" --gpu-ids "$(printf "$GPU,%.0s" $(seq "$SLOTS") | sed 's/,$//')" --base-port "$PORT" --base-tm-port "$(( PORT + 5000 ))"
done
python tools/ood_report.py "non-track routes=work_dirs/track3/${TAG}_nontrack:$R/nontrack" | tee "work_dirs/track3/${TAG}_nontrack/report.txt"
# shellcheck disable=SC2086
python tools/scenes_report.py work_dirs/track3 "$TAG" "${TAG}_nontrack" $SCENES | tee "work_dirs/track3/${TAG}_scenes.txt"
