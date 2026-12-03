#!/usr/bin/env bash
# The expert data of the one training phase: the archives of the public SimLingo / PDM-Lite set (RenzKa/simlingo on Hugging Face)
# that hold the frames pinned in data/spells_stage{1,2}.json.gz, streamed through tools/expert_stream.py.
# Kept under database/simlingo/data/simlingo/: boxes, measurements and results of every route + the front images around standing frames.
#   bash scripts/get_data.sh       # 3 streams; ends as soon as every pinned frame is on disk (during stage-2 chunk 4: about 1 h 15 min).
#                                  # Run it again after a broken download: finished archives are skipped. scripts/train_head.sh checks it again.
# Not needed: the full download of docs/install.md (that is for training SafeDrive-VLA itself, which stays frozen here).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
L=lb1_split_routes_training
T=training_1_scenario_routes_training_random_weather_seed_1_balanced_150

# stage 1: 6 scenario archives of lb1_split (48 GB); stage 2: training_1_scenario chunks in this order (25 GB each) until the pinned frames are complete
printf '%s\n' "${L}_ControlLoss 1" "${L}_DynamicObjectCrossing 1" "${L}_noScenarios 1" "${L}_OppositeVehicleRunningRedLight 1" \
  "${L}_SignalizedJunctionLeftTurn 1" "${L}_SignalizedJunctionRightTurn 1" "$T 1" "$T 2" "$T 3" "$T 4" "$T 5" "$T 6" "$T 7" "$T 8" "$T 11" |
  xargs -P 3 -L 1 sh -c 'python tools/expert_stream.py "$@" || python tools/expert_stream.py "$@" || python tools/expert_stream.py "$@"' _
python -c "import sys; sys.path.insert(0, 'tools'); import expert_stream as e; m = e.pinned_missing(); print(f'{m} pinned files missing: run it again' if m else 'every pinned frame is on disk'); sys.exit(bool(m))"
