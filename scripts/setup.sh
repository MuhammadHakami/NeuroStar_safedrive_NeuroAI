#!/usr/bin/env bash
# One-time setup on top of docs/install.md (conda env, CARLA 0.9.15, `hf download Danielxsy/safedrive-vla --local-dir ckpts/safedrive-vla`):
# the two third-party pieces of the Track 3 agent and the frozen weights it reads, each pinned and checked.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# 1. Continuous Memory Machine cell (SakanaAI), at the commit the head was trained with. Not vendored: the repository ships no licence file.
[[ -d third_party/continuous-memory-machines ]] || git clone https://github.com/SakanaAI/continuous-memory-machines third_party/continuous-memory-machines
git -C third_party/continuous-memory-machines checkout -q 2bdb6a4

# 2. BoxMOT OccluBoost tracker (AGPL-3.0) into its own folder, without its dependencies (the agent uses its motion-only tracker).
[[ -d third_party/boxmot/boxmot ]] || pip install --no-deps --target third_party/boxmot boxmot==26.0.0 lapcpp==1.2.1

# 3. The released SafeDrive-VLA checkpoint, unmodified (frozen in the agent): same bytes as on Hugging Face.
echo "12b76dc28754994e9c407ef0bbd3a41e607a359019ad623bde061c6a5d30d161  ckpts/safedrive-vla/safedrive_vla/model.ckpt" | sha256sum -c -

# 4. Stock COCO detector (torchvision Faster R-CNN MobileNetV3-FPN), cached before the closed-loop run (no training).
python -c "import torchvision; torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights='DEFAULT')"

# 5. The trained decision head that drove the 92.3996 submission (or your own from scripts/train_head.sh).
sha256sum weights/start_memory.pt
