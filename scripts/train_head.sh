#!/usr/bin/env bash
# The one training phase behind the 92.3996 submission: the CMM temporal decision head (0.5 M weights) on frozen SafeDrive-VLA features.
# Nothing else in the agent is trained here: SafeDrive-VLA and the COCO detector are the released weights, LoopedWSP's weights are written.
#   CARLA_ROOT=/path/to/carla0915 bash scripts/train_head.sh   # -> work_dirs/start_memory.pt; drive it with T3_START=work_dirs/start_memory.pt bash scripts/track3.sh ...
# Needs scripts/setup.sh and the expert data of scripts/get_data.sh (database/simlingo/data/simlingo/{lb1_split,training_1_scenario}).
# Tested on one 80 GB GPU (the tools cap themselves at 15 % / 8 % of its memory); about 50 min for the two feature caches (+ labels), about 10 min for the training.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${CARLA_ROOT:?set CARLA_ROOT to the CARLA 0.9.15 folder}"   # no simulator runs here; the policy loads through the leaderboard's agent class, which imports CARLA's PythonAPI
export PYTHONPATH=$PWD:$PWD/third_party/bench2drive/leaderboard:$PWD/third_party/bench2drive/scenario_runner:$CARLA_ROOT/PythonAPI/carla
A=database/video_cache_stage1 B=database/video_cache_stage2
mkdir -p work_dirs

# 1. The frames, pinned: data/spells_stage{1,2}.json.gz (standing spells of the expert routes, 0.25 s apart, held-out routes marked)
#    -> each cache's spells.pt, which the cache tools take as given.
python - <<'EOF'
import gzip, json, os, torch
root = os.path.abspath("database/simlingo/data/simlingo")
for n in (1, 2):
    S = json.load(gzip.open(f"data/spells_stage{n}.json.gz", "rt"))
    miss = [(s["path"], f) for s in S for f in s["frames"] for k, e in (("rgb", "jpg"), ("measurements", "json.gz"), ("boxes", "json.gz"))
            if not os.path.exists(f"{root}/{s['path'].replace('measurements', k)}/{f:04}.{e}")]
    assert not miss, f"stage {n}: {len(miss)} pinned files missing, e.g. {miss[0]}: run bash scripts/get_data.sh"   # the cache would drop them silently
    print(f"stage {n}: {len(S)} spells, {sum(len(s['frames']) for s in S)} pinned frames on disk")
    out = f"database/video_cache_stage{n}"; os.makedirs(out, exist_ok=True)
    if not os.path.exists(f"{out}/spells.pt"):
        torch.save([dict(s, path=f"{root}/{s['path']}") for s in S], f"{out}/spells.pt")
EOF

# 2. Inputs and labels (resumable). Features of every frame through the frozen policy: 64 image tokens, the last prompt token's
#    states after layers 12/16/20/24, the mode token's log-odds. Labels from the expert's recorded future (training only).
VC_OUT=$A python tools/video_cache.py
VC_OUT=$B python tools/video_cache.py
VC_OUT=$B python tools/probes/conflict_time.py     # s until a road user reaches the next 15 m of the ego's path
VC_OUT=$B python tools/probes/go_time.py           # s until a start now meets a road user
VC_OUT=$B python tools/box_tokens.py               # the expert set's cars as tele-camera track tokens (noised like the live tracker)

# 3. Training: one head, two curriculum steps.
#    (a) when does the expert start from standstill (launch within 0.25 / 0.5 / 1 / 2.5 s), all standing spells, 12 epochs;
#    (b) the same cell and questions kept, + road-user answers (conflict 1 / 2 / 3.5 / 6 s, start meets 2 / 4 / 8 / 12 s), the tele
#        camera's track tokens and the token-max read-out, on the spells at junction manoeuvres and obstacles, 4 epochs.
VC_OUT=$A python tools/video_train.py --model sakana_cmm --tokens all --epochs 12 --lr 1e-3 \
  --out work_dirs/head_stage1.pt --scores work_dirs/head_stage1.npz
VC_OUT=$B python tools/video_train.py --init work_dirs/head_stage1.pt --focus --target all --tokmax --tokens all+box --epochs 4 --lr 3e-4 \
  --out work_dirs/start_memory.pt --scores work_dirs/start_memory.npz
# Held-out check of the shipped head on the same split (prints the same RESULT line):
#   VC_OUT=$B python tools/video_train.py --init weights/start_memory.pt --focus --target all --tokmax --tokens all+box --epochs 0 --out work_dirs/check.pt
