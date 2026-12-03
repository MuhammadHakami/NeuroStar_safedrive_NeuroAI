# NeuroStar — a memory clock for a frozen driving VLA

**SafeDrive-VLA + a CMM temporal decision head · RoboWorld 2026, Track 3 (SafeDrive-VLA)**

> A policy that looks at one frame cannot tell time. We keep the released SafeDrive-VLA **frozen** and add a small biologically inspired memory, a **Continuous Memory Machine (CMM)** cell, that reads the policy's own features four times a second and decides *when* a standing car may go. It is the only trained part: 0.51 M parameters, one training phase.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig_scores_dark.png">
  <img src="assets/fig_scores_light.png" width="820" alt="Track 3 scores: organisers' baseline 58.28, submitted build v30 92.40, this repository's build x10 93.59">
</picture>

- **The leaderboard score is 92.3996**, from build `v30` (`results/submission_1074312.zip`).
- **`x10` is the build in this repository. It was not submitted.** Same frozen policy, same head recipe, three guard files changed after the deadline ([what changed](#after-the-deadline-v30--x10)).
- Each bar is one closed-loop run of one build over all 80 routes.

```bash
# reproduce x10: clone, set up, collect the data, train the head, drive the 80 routes
git clone https://github.com/MuhammadHakami/NeuroStar_safedrive_NeuroAI.git && cd NeuroStar_safedrive_NeuroAI
git clone https://github.com/roboworld2026/track3.git ../track3
bash scripts/setup.sh && bash scripts/get_data.sh                    # after docs/install.md
CARLA_ROOT=/path/to/carla0915 CUDA_VISIBLE_DEVICES=0 bash scripts/train_head.sh
T3_START=work_dirs/start_memory.pt CARLA_ROOT=/path/to/carla0915 GPU=0 bash scripts/track3.sh x10 4 ../track3/routes/carla_f ../track3/routes/b2d_c
```

[The problem](#the-problem-in-one-picture) · [The idea](#the-idea-in-one-picture) · [Four skills](#four-time-sensitive-skills-on-camera) · [Architecture](#architecture-backbone-neck-head) · [The CMM cell](#the-cmm-cell-a-memory-clock) · [Results](#results-route-by-route) · [Reproduce](#reproduce) · [Rules](#rule-compliance-track-3-rule-4)

---

## The problem, in one picture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig_problem_dark.png">
  <img src="assets/fig_problem_light.png" width="980" alt="One stand of 107 s at a junction: ground truth, the frozen policy's plan and the memory head's answer over time">
</picture>

A standing car has one decision that a per-frame policy gets wrong both ways: it goes into the stream, or it waits forever. On this stand the frozen policy's plan said "go" on 194 looks, 163 of them into a car. The memory head held on every one. (Route 104 of the `x10` run; the car finished the route with a full score.)

## The idea, in one picture

```mermaid
flowchart LR
  F["one frame<br/>+ instruction"] --> P["SafeDrive-VLA<br/>frozen"]
  P -- "path · speed plan" --> D["throttle · brake · steer"]
  P -. "its own features<br/>4 times a second" .-> M["CMM memory clock<br/>0.51 M trained"]
  T["tele-camera tracks"] -.-> M
  M -- "start / hold" --> D
```

No retraining of the policy and no second vision model. The policy already sees the scene; the head adds the memory it lacks.

## Four time-sensitive skills, on camera

Front camera of the `x10` run, one frame per look of the head, twice real time. The panel draws only what the agent logged: the two answers the start is decided on, and which layer held the car.

| | |
|---|---|
| ![Pedestrians cross at night in rain](assets/gifs/pedestrians_night_rain.gif) | ![A red light turns green](assets/gifs/red_to_green.gif) |
| **Hold for a road user about to be in the way.** The plan keeps rolling; the head's answer climbs from 0.13 to 0.64 and holds the car for 7 s, then releases it. | **Start when the light turns green.** Green at t = 135.1 s; the launch answer is above 0.6 from 0.15 s later and the car rolls 1.3 s after the green. |
| ![A left turn across an oncoming stream](assets/gifs/left_turn_oncoming_stream.gif) | ![A pass around an accident with oncoming traffic](assets/gifs/pass_accident_oncoming.gif) |
| **Wait out a stream.** 107 s at an unprotected left turn; at 348 of 428 looks a start would have met a car within 4 s. | **Pass when the oncoming lane clears.** The tracker's arrival gate holds the pass; the head's answer falls from 0.76 to 0.20 as the last car goes by. |

| In the `x10` run | |
|---|---|
| The head overrode the policy's plan | **2,132 ticks (107 s) at 21 of 40 routes** |
| A start on those ticks would have met a road user (ground truth, 25 routes) | within 4 s on 40 %, within 8 s on 64 % |
| **Still wrong**: starts into a road user within 4 s | 33; the head had said "hold" at 27 of them, and a wait budget started the car anyway |

Closing that last row is the work that follows this release.

## Does the memory know what the frame does not?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig_auc_dark.png">
  <img src="assets/fig_auc_light.png" width="820" alt="Held-out AUC of the released policy's mode token against the CMM head on three timing questions">
</picture>

Same held-out expert routes, same questions. The policy's own mode token is close to chance on "would a start now meet a road user"; the head is at 0.85.

---

## Architecture: backbone, neck, head

A **backbone** that extracts features, a **neck** that fuses them over sources *and over time*, a **head** that answers twelve timing questions.

```mermaid
flowchart LR
  subgraph IN["Permitted inputs"]
    F["front camera<br/>1024×512, 110°"]
    T["tele camera<br/>1024×320, 40°"]
    I["instruction stream"]
    E["speedometer"]
  end
  subgraph BB["BACKBONE · frozen"]
    V1["InternVL3 vision encoder<br/>4 tiles × 256 tokens"]
    V2["Qwen2 language model<br/>24 layers, d = 896"]
    DET["COCO detector → OccluBoost tracker<br/>8 tracks × last 4 looks"]
  end
  subgraph NK["NECK · trained, 0.49 M"]
    N1["token builder<br/>78 tokens, d = 128"]
    N2["cross-attention read<br/>query = the cell's own activity"]
    N3["CMM cell<br/>state kept over the whole route"]
  end
  subgraph HD["HEAD · trained, 0.02 M"]
    H1["read-out<br/>Linear + token-max"]
    H2["12 answers, 4 Hz"]
  end
  DEC["decision rule<br/>start / hold"]
  CTRL["control block + guards<br/>throttle · brake · steer"]

  F --> V1 --> V2
  I --> V2
  T --> DET
  V1 -- "64 pooled image tokens" --> N1
  V2 -- "last-token states,<br/>layers 12 / 16 / 20 / 24" --> N1
  V2 -- "mode log-odds" --> N1
  DET -- "track tokens" --> N1
  E -- "speed" --> N1
  I -- "manoeuvre" --> N1
  N1 --> N2 --> N3 --> H1 --> H2 --> DEC --> CTRL
  N3 -. "next look's query" .-> N2
  V2 -- "path · speed plan" --> CTRL
```

| Stage | What | Output | Trained |
|---|---|---|---|
| **Backbone** | SafeDrive-VLA (InternVL3-1B), byte for byte the release; COCO detector + tracker | 64 image tokens, language states at 4 depths, mode log-odds, 8 tracks | no |
| **Neck** | token builder → cross-attention read → CMM cell | one 128-wide synchronisation vector per look | 487,552 |
| **Head** | Linear + token-max read-out | 12 answers: launch ≤ 0.25 / 0.5 / 1 / 2.5 s · road user on the next 15 m ≤ 1 / 2 / 3.5 / 6 s · a start now meets a road user ≤ 2 / 4 / 8 / 12 s | 19,608 |

<details>
<summary><b>Layers and parameters, block by block</b></summary>

| Stage | Block | Layers | Tensor | Parameters |
|---|---|---|---|---|
| Neck | Image-token projection | LayerNorm(896), Linear(896→128) | 64×896 → 64×128 | 116,608 |
| Neck | Language-state projection | LayerNorm(896), Linear(896→128) | 4×896 → 4×128 | 116,608 |
| Neck | Positions | learned, 68×128 | | 8,704 |
| Neck | Track-token MLP | Linear(16→128), GELU, Linear(128→128) | 8×16 → 8×128 | 18,688 |
| Neck | Ego token, manoeuvre token | Linear(2→128), Embedding(8,128) | → 2×128 | 1,408 |
| Neck | Cross-attention read | q, k, v, out: 128×128 each, 4 heads, no bias | 78×128 → 128 | 65,536 |
| Neck · CMM | Synapses | Linear(256→128), Tanh, Linear(128→128), LayerNorm | → 128 | 49,664 |
| Neck · CMM | Memory transformer + long-term memory | 1 block (attention + FFN 128→128→128), sink, positions 33×128, LayerNorm; 16 slots | 33×128 | 105,472 |
| Neck · CMM | Neuron-level models | per-neuron weights 16×2×128, GLU, LayerNorm | 128×16 → 128 | 4,352 |
| Neck · CMM | Two synchronisers | decays r and RMSNorm, 128 pairs each | 128 → 128 | 512 |
| Head | Read-out | Linear(128→12); token-max Linear(128→128), Linear(128→12) | → 12 | 19,608 |
| | **Total trained** | | | **507,160 (≈ 0.51 M)** |

The 78 tokens of one look: 64 image tokens (the projector's output, 4×4 average pool per tile), 4 language-state tokens (the last prompt token after layers 12, 16, 20, 24, as a feature pyramid takes four stages), 8 track tokens (centre, width, bottom edge, seen, over the last 4 looks), 1 ego token (speed, mode log-odds), 1 manoeuvre token. Dropout 0.2. The read-out works on the cell's output synchronisation S_t: `Linear(128→12)` plus the maximum over the 64 image tokens of `Linear(GELU(token + Linear(S_t)))`.

</details>

<details>
<summary><b>Every part of the agent, and where it comes from</b></summary>

| Part | Role | Weights | Source |
|---|---|---|---|
| SafeDrive-VLA | camera + instruction → path, speed plan, driving mode; the features the head reads | frozen, sha256 `12b76dc2…d161` | [Danielxsy/safedrive-vla](https://huggingface.co/Danielxsy/safedrive-vla) |
| **CMM temporal decision head** (`safedrive_vla/models/start_memory.py`) | when to start, and whether a start now meets a road user | **trained by us, 0.51 M** | `scripts/train_head.sh` |
| CMM cell | the head's recurrent core | trained with the head | [SakanaAI/continuous-memory-machines](https://github.com/SakanaAI/continuous-memory-machines) @ `2bdb6a4` |
| Vehicle / person detector | boxes on the tele, front, side and rear cameras | frozen COCO weights (Faster R-CNN MobileNetV3-FPN) | torchvision |
| Tele tracker (`team_code/tele_tracks.py`) | boxes → tracks → the head's track tokens | none (Kalman + association) | BoxMOT 26.0.0 OccluBoost (AGPL-3.0) |
| LoopedWSP control block (`team_code/looped_wsp.py`) | instruction words → speed governor, throttle / brake, steering PID, as one transformer block looped 12 times | **written, not trained**; a Python copy checks it every tick | `build_weights()` in `team_code/looped_wsp.py` |
| Agent (`team_code/agent_track3.py`) | instruction parsing, manoeuvre memory, geometric guards | none | this repository |

</details>

---

## The CMM cell: a memory clock

```mermaid
flowchart LR
  X["read r_t (128)"] --> SYN
  Z0["post-activation z_{t-1}"] --> SYN
  SYN["Synapses<br/>Linear(256→128) → Tanh → Linear → LayerNorm"] --> PRE["pre-activation a_t"]
  PRE --> STM["Short-term memory<br/>FIFO of the last 16 a (4 s)<br/>128 neurons × 16"]
  STM --> MT
  LTM["Long-term memory<br/>16 slots × 128"] --> MT
  MT["Memory transformer, 1 block, 4 heads<br/>[sink | 16 LTM | 16 STM] + position<br/>attention + FFN → rewrites STM and LTM"]
  MT --> LTM
  MT --> NLM["Neuron-level models<br/>each neuron: private weights over its own<br/>16-step history → 2 → GLU → LayerNorm"]
  NLM --> Z["post-activation z_t (128)"]
  Z --> SO["Output synchronisation<br/>S_t = RMSNorm(α_t / β_t)<br/>α_t = e^{-r} α_{t-1} + z_i z_j over 128 neuron pairs"]
  Z --> SI["Input synchronisation<br/>(same, own pairs and decays)"]
  SO --> OUTS["→ read-out (head)"]
  SI --> Q["→ next look's attention query"]
  Z -.-> Z0
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig_clocks_dark.png">
  <img src="assets/fig_clocks_light.png" width="980" alt="Left: time constants of the cell's 256 leaky timers. Right: the launch clock at a green light">
</picture>

**Three clocks, fast to slow.** A 4 s sliding window (short-term memory). 256 leaky timers, one per synchronised neuron pair, read here from the shipped weights: 0.24 s to 165 s. A launch clock in the decision rule, which sums the launch answer while the car stands, so the car starts on 1.5 s of agreement and never on one frame.

| Mechanism in the cell | Modelled on | What it gives the driver |
|---|---|---|
| **Neuron-level models**: private weights over each neuron's last 16 inputs | a neuron integrating its own recent input | reacts to a *trend*: a gap opening, a box growing |
| **Synchronisation as the representation**: decayed co-activity of neuron pairs | spike-timing synchrony, coincidence detection | *how long* things have been true, with no fixed window |
| **Short-term memory**: the last 16 pre-activations | working memory | "the last car passed 2 s ago" |
| **Long-term memory**: 16 slots, rewritten every look | consolidation into a longer-lived store | a stream that keeps coming, a light phase |
| **Self-driven attention**: the query is the cell's own activity | top-down attention | looks at the tracks and image region that matter now |
| **Continuous time**: state never reset during a route | an always-on recurrent circuit | a long wait is remembered as a long wait |
| **Launch clock** (our rule, not part of the cell) | ramp-to-threshold accumulation | a start that is due does come |

The cell is SakanaAI's Continuous Memory Machine, used as published. These are design principles taken from neuroscience, not a claim that the cell reproduces a brain circuit.

<details>
<summary><b>How the answers drive the car, and where the head stops deciding</b></summary>

The head runs in the B2D-C agent. The CARLA-F agent, which is scored on following instructions, drives on the frozen policy, the instruction parser and the control block.

When a manoeuvre is instructed (turn, lane change, go straight at a junction), the car may be standing or rolling up to it. In that case:
- It starts when the mean **P(launch ≤ 1 s)** over 3 looks (0.75 s) is above **0.6**.
- It holds while **P(a start now meets a road user ≤ 4 s)** is above **0.3**. This threshold holds 94 % of the expert-set starts that would meet a car within 4 s.
- It stays put when **P(launch ≤ 1 s)** is below **0.1**.

Where no manoeuvre is instructed (a stop on the road, a pass around an obstacle), the launch answers and the launch clock time the start, and the tracker's arrival gate holds a pass while a vehicle is coming. The launch clock reads P(launch ≤ 2.5 s) as a rate: C_t = C_{t−1} + 0.25 · (−ln(1 − p_t) / 2.5). The car starts when C passes 2.0 and the current frame agrees.

Around the head, `agent_track3.py` keeps two kinds of hand-written logic:
- **Geometric guards** that hold or slow the car: stopping distance to the car ahead, side-camera cross traffic, red light read by colour, persons near the path.
- **Wait budgets** that end a stand which lasts too long, because a scenario that times out scores less than a late start. The head's hold ends after 40 s at one manoeuvre, the arrival gate after 120 s, and the head is not asked again once the manoeuvre has begun.

All of them use the same inputs as the head, and none of them depends on the route. The wait budgets are where the remaining collisions come from.

</details>

---

## Results, route by route

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig_routes_dark.png">
  <img src="assets/fig_routes_light.png" width="980" alt="Points lost on each of the 40 B2D-C routes, submitted build v30 against this repository's build x10, grouped by scenario family">
</picture>

One tile per B2D-C route. Every point either build loses is at a junction turn into traffic or at an obstacle pass: the time-sensitive decisions. Pedestrians, lights and cut-ins are at full score in both.

| Build | CARLA-F NCR | B2D-C DS | SE | **Score** |
|---|---|---|---|---|
| Submitted `v30`, Codabench 1074312 | 98.4615 | 86.739 | 0.2005 | **92.3996** |
| This repository `x10`, first local run | 96.92 | 90.66 | 0.20 | **93.59** |
| `x10` rerun from a fresh copy, local | 96.92 | 88.36 | 0.20 | 92.44 |
| `v30` rerun from a fresh copy, local | 96.92 | 80.89 | 0.20 | 88.71 |

<details>
<summary><b>What a rerun scores</b></summary>

A rerun does not give the same number, and not necessarily one within 1 % of it.
- The closed loop is not deterministic. Two runs of the same build already generate different action tokens 1 to 15 ticks into a route, because CARLA's rendering and the policy's bf16 generation are not bit-exact.
- About ten B2D-C routes are close calls that go either way. Each one moves the score by 0.5 to 1.25 points.
- Full runs of the `v30` agent family on our machine (builds v19–v42, same scorer) scored 89.46, 91.61, 91.68, **92.40** (the submitted run, the highest), 91.32 and 88.01. The `v30` test from a fresh copy scored **88.71**.
- `x10` scored **93.59** in its first full run: NCR 96.92 (63 of 65 instructions), SE 0.20, DS 90.66 (32 of 40 routes at 100).
- A second full run of `x10`, from a fresh copy of this repository with the released head and step 4's command, scored **92.44**: NCR 96.92, SE 0.20, DS 88.36 (29 of 40 routes at 100). That is 1.15 points (1.2 %) below the first run. The CARLA-F half came out the same; every B2D-C route that changed is a start into a junction (104, 204, 208, 210, 217 lower; 207, 215, 218, 70 higher).

</details>

---

## Reproduce

```mermaid
flowchart LR
  S0["0 · install<br/>env, CARLA 0.9.15,<br/>released weights"] --> S1["1 · setup<br/>minutes"] --> S2["2 · data<br/>1 h 10 min"] --> S3["3 · train the head<br/>1 h"] --> S4["4 · drive 80 routes<br/>3.5–5 h"] --> S5["5 · score<br/>minutes"]
  W["weights/start_memory_x10.pt<br/>the head of the 93.59 run"] -. "skip 2 and 3" .-> S4
  Z["results/*.zip<br/>both runs, as driven"] -. "skip 4" .-> S5
```

| # | Command | Result |
|---|---|---|
| 0 | [docs/install.md](docs/install.md) (skip its SimLingo download) | conda env `safedrive`, CARLA, `ckpts/safedrive-vla/safedrive_vla/model.ckpt` |
| 1 | `bash scripts/setup.sh` | CMM @ `2bdb6a4`, BoxMOT 26.0.0, checksums |
| 2 | `bash scripts/get_data.sh` | the pinned expert frames, 47 GB kept |
| 3 | `CARLA_ROOT=… CUDA_VISIBLE_DEVICES=0 bash scripts/train_head.sh` | `work_dirs/start_memory.pt` + a `RESULT` line |
| 4 | `T3_START=work_dirs/start_memory.pt CARLA_ROOT=… GPU=0 bash scripts/track3.sh x10 4 ../track3/routes/carla_f ../track3/routes/b2d_c` | `work_dirs/track3/x10/score.txt` |
| 5 | `python tools/track3_score.py …` | `SCORE` line |

Steps 0–3 reproduce exactly: bit-identical features and labels, a head within ±0.002 AUC of ours. Step 4 is a new draw each time.

<details>
<summary><b>Check both results without driving</b></summary>

`results/submission_1074312.zip` is the file uploaded as submission 1074312; Codabench scored it at `92.3996000000`. `results/x10_local_run.zip` holds the 80 route files of the `x10` run, packed by the same tool.

```bash
for z in submission_1074312 x10_local_run; do
  mkdir -p work_dirs/$z && unzip -q results/$z.zip -d work_dirs/$z
  CARLA_ROOT=/path/to/carla0915 python tools/track3_score.py --carla-f work_dirs/$z/carla_f --b2d-c work_dirs/$z/b2d_c \
      --routes-f ../track3/routes/carla_f --routes-c ../track3/routes/b2d_c --quiet
done
# submission_1074312:  CARLA-F NCR=98.46 SE=0.20 (n=35)   B2D-C DS=86.74   SCORE 92.3996
# x10_local_run:       CARLA-F NCR=96.92 SE=0.20 (n=35)   B2D-C DS=90.66   SCORE 93.5888
```

</details>

<details>
<summary><b>Step 2 in detail: the data</b></summary>

The head is trained on frames of the public SimLingo / PDM-Lite expert set ([RenzKa/simlingo](https://huggingface.co/datasets/RenzKa/simlingo)). The script streams the archives that hold the pinned frames of `data/spells_stage{1,2}.json.gz`, 3 at a time, through `tools/expert_stream.py`, and stops as soon as every pinned frame is on disk:

| Stage | Archives (`data_simlingo_…_chunk_NNN.tar.gz`) | Download |
|---|---|---|
| 1 | `lb1_split_routes_training_{ControlLoss, DynamicObjectCrossing, noScenarios, OppositeVehicleRunningRedLight, SignalizedJunctionLeftTurn, SignalizedJunctionRightTurn}`, chunk 1 | 48 GB |
| 2 | `training_1_scenario_routes_training_random_weather_seed_1_balanced_150`, chunks 1–3 and the first part of chunk 4 (the script lists more chunks, in case a pinned route were missing) | ≈ 90 GB |

- The archives are never stored. For every route the script keeps the boxes, measurements and results, plus the front images 10 frames before to 8 frames after each frame where the expert stands or creeps. That is 47 GB in all.
- Every pinned frame lies inside that window. Stage 2's frames were chosen from data streamed this way, and stage 1's were checked against the fully extracted archives.
- A route's boxes, measurements and results come before its images in the archive, so once its pinned images are on disk the labels have the whole recorded future they need.
- The stream stops when less than 90 GB of disk is left, so start with about 150 GB free.
- A stream that breaks is retried twice. Running the script again skips the archives that are already finished (`database/simlingo/.done/`), and it does nothing once every pinned frame is on disk.
- Tested from a fresh copy of this folder: 1 h 10 min with 3 streams, `every pinned frame is on disk`, 0 of the 70,841 pinned frames missing.

</details>

<details>
<summary><b>Step 3 in detail: the one training phase</b></summary>

**Data.** Subsets `lb1_split` and `training_1_scenario` of the expert set. The training frames are pinned: `data/spells_stage{1,2}.json.gz` list every standing "spell", meaning frames 0.25 s apart around each stop of the expert, with held-out routes marked. Stage 1 has 1,062 spells and 30,845 frames; stage 2 has 1,770 spells and 39,996 frames. No route of either benchmark is in this data.

**Inputs** are cached once through the frozen SafeDrive-VLA (`tools/video_cache.py`), with the same prompt and the same pooling as at driving time.

**Labels** come from the expert's recorded future, and are used in training only: when the expert starts; when a road user reaches the next 15 m of its path (`tools/probes/conflict_time.py`); when a start now would meet one (`tools/probes/go_time.py`); the tele-camera track tokens (`tools/box_tokens.py`), which are the dataset's boxes noised to look like the live tracker's output.

| Step | Data | Answers | Tokens | Epochs, LR |
|---|---|---|---|---|
| (a) | all standing spells (stage 1) | 4 launch horizons | image + language-state + ego + manoeuvre | 12, 1e-3 |
| (b) | spells at junction manoeuvres and obstacles (stage 2) | + 4 conflict + 4 meet horizons | + 8 track tokens, token-max read-out | 4, 3e-4 |

AdamW, weight decay 0.05, batches of 16 spells; 30-step warm-up, then cosine decay; gradient clipping at 1.0; frame-weighted BCE; back-propagation through time over each whole spell; seed 0. Step (b) keeps step (a)'s cell and questions and adds the new ones.

| Sub-step | Tool | Writes | Time |
|---|---|---|---|
| 3.1 Check that the 70,841 pinned frames are on disk, then expand the spell lists | inline | `database/video_cache_stage{1,2}/spells.pt` | seconds |
| 3.2 Run every frame through the frozen SafeDrive-VLA (resumable) | `tools/video_cache.py` | `tok.npy`, `read.npy`, `margin.npy`, `lab.pt` | ≈ 50 min for 3.2 + 3.3 |
| 3.3 Labels from the expert's recorded future, stage 2 | `tools/probes/conflict_time.py`, `tools/probes/go_time.py`, `tools/box_tokens.py` | `tconf.npy`, `tgo.npy`, `tele_gt.npy` | |
| 3.4 Curriculum step (a) | `tools/video_train.py` | `work_dirs/head_stage1.pt` | ≈ 10 min for 3.4 + 3.5 |
| 3.5 Curriculum step (b) | `tools/video_train.py` | `work_dirs/start_memory.pt` | |

- If any pinned frame is missing, the script stops at 3.1 rather than train on less data.
- The last line of 3.5 is `RESULT {…}`: for each answer and each group of held-out spells, `[AUC of the head, AUC of the released mode token]`.
- **It reproduces.** From a fresh copy, with a new environment and every model downloaded from its source, the feature caches and labels are bit-identical to ours, and all 11 answers that have both outcomes among the held-out spells are within ±0.002 AUC. The weights differ slightly, because GPU training is not bit-deterministic. That retrained head is `weights/start_memory_x10.pt`.
- The same line for the shipped head: `VC_OUT=database/video_cache_stage2 python tools/video_train.py --init weights/start_memory.pt --focus --target all --tokmax --tokens all+box --epochs 0 --out work_dirs/check.pt`.

| held-out answer | shipped head AUC | retrained AUC | released mode token AUC |
|---|---|---|---|
| launch ≤ 1 s, all | 0.946 | 0.946 | 0.869 |
| launch ≤ 1 s, junction + obstacle spells | 0.939 | 0.940 | 0.916 |
| road user ≤ 3.5 s, all | 0.904 | 0.905 | 0.662 |
| start meets a road user ≤ 4 s, all | 0.847 | 0.848 | 0.563 |
| start meets a road user ≤ 8 s, all | 0.850 | 0.850 | 0.670 |

</details>

<details>
<summary><b>Step 4 in detail: the closed loop, and the submitted build</b></summary>

The slots share one GPU through CUDA MPS. Start its daemon once, without `CUDA_VISIBLE_DEVICES`, in the shell that then runs the agents. Without MPS a tick takes about twice as long:

```bash
export CUDA_MPS_PIPE_DIRECTORY=$PWD/work_dirs/mps CUDA_MPS_LOG_DIRECTORY=$PWD/work_dirs/mps/log
mkdir -p $CUDA_MPS_LOG_DIRECTORY && env -u CUDA_VISIBLE_DEVICES nvidia-cuda-mps-control -d    # stop it later: echo quit | nvidia-cuda-mps-control
```

```bash
# build x10 (this repository) with the head of step 3: the run behind the 93.59
T3_START=work_dirs/start_memory.pt CARLA_ROOT=/path/to/carla0915 GPU=0 bash scripts/track3.sh x10 4 ../track3/routes/carla_f ../track3/routes/b2d_c
#   the same head without steps 2 and 3:   T3_START=weights/start_memory_x10.pt

# build v30, exactly as submitted: put its three files back, and drive the submitted head (the default)
cp results/v30_team_code/*.py team_code/
CARLA_ROOT=/path/to/carla0915 GPU=0 bash scripts/track3.sh v30 8 ../track3/routes/carla_f ../track3/routes/b2d_c
```

- `scripts/track3.sh` runs `slots` CARLA servers and agents side by side on one GPU, then prints the local score into `work_dirs/track3/<tag>/score.txt`.
- B2D-C towns with traffic need about 8–9 GB of GPU memory per slot, and each CARLA server takes 3–14 GB of RAM. The submitted run used 8 slots on one 80 GB GPU; the `x10` run used 4 (3 for CARLA-F).
- An interrupted run resumes if you run the same command again. Finished routes are kept.

Score, pack, check:

```bash
CARLA_ROOT=/path/to/carla0915 python tools/track3_score.py --carla-f work_dirs/track3/x10/carla_f --b2d-c work_dirs/track3/x10/b2d_c \
    --routes-f ../track3/routes/carla_f --routes-c ../track3/routes/b2d_c      # = score.txt: per route, then NCR, SE, DS, SCORE
HERE=$PWD; cd ../track3
python tools/pack_submission.py --carla-f $HERE/work_dirs/track3/x10/carla_f --b2d-c $HERE/work_dirs/track3/x10/b2d_c -o submission.zip
python tools/check_submission.py submission.zip
```

`tools/track3_score.py` uses the server's formula. It leaves out the 5 CARLA-F routes the server does not score, and it needs `CARLA_ROOT` for the OpenDRIVE maps.

Module self-checks, with `PYTHONPATH` set to `$CARLA_ROOT/PythonAPI/carla:.:third_party/bench2drive/leaderboard:third_party/bench2drive/scenario_runner`: `python team_code/agent_track3.py`, `python -m safedrive_vla.models.start_memory`, `python team_code/looped_wsp.py`, `python team_code/cross_traffic.py`, `python tools/expert_stream.py x`.

The figures and clips of this page: `python tools/make_figures.py` (from `assets/fig_data.json`) and `python tools/make_gifs.py` (from a run recorded with `SAFEDRIVE_SAVE_RAW=2`).

</details>

---

## After the deadline: `v30` → `x10`

The submitted build rescored 88.71 from a fresh copy: the run-to-run spread. We then traced the lost routes tick by tick on recordings, with the ground truth logged beside the drive for analysis, and changed three guard files. The frozen policy, the head's architecture, its data and its training recipe are untouched, and nothing reads a route or a scenario.

| Change | Why |
|---|---|
| A vehicle's arrival is read from the growth of its whole box | with nothing coming, the old reader called the road busy on 79 % of the stand ticks at obstacles and 63 % at junctions; now 34 % and 19 % |
| A rear camera, the fifth of six allowed | a pass on a one-way road was hit from behind, where no camera looked |
| A red light counts on plain road only if it hangs 2.5° or more above the horizon | a red dot 100 m ahead held the car on a free road for 31 and 79 s |
| An obstacle pass that starts is driven through | passes ended in a stop-and-look loop beside the obstacle |
| Side cameras read a vehicle's approach from its box height | merging boxes of parked cars raised false alarms; a vehicle behind a sign was missed |

The three `v30` files are kept in `results/v30_team_code/`, so the submitted build can be driven as it was.

## Rule compliance (Track 3, rule 4)

| | |
|---|---|
| **Inputs** | cameras (front in both agents; tele, left, right, rear in the B2D-C agent: five of the six allowed), the instruction stream, the baseline's speedometer and IMU |
| **Never used** | route-planner commands, target points (zeroed before the model sees them), route polylines, route XML, scenario definitions, maps, privileged simulator state, LiDAR, radar |
| **Ground truth** | training labels from the public expert set only; the numbers on this page come from a passive logger beside the `x10` run, read after the drive, never by the agent |
| **Route-specific code** | none: `python tools/track3_rules_audit.py .` prints `no finding in 12 files` |
| **One build, one run** | each zip in `results/` is one closed-loop run of one build, nothing edited or assembled |

<details>
<summary><b>Details</b></summary>

- The baseline agent also mounts GNSS for its instruction schedule (the official interface, unchanged). Our code does not read it. The submitted `v30` build had no rear camera.
- The audit checks four things: the only sensor we add is a camera; no simulator, planner or route access; no route, town or scenario identifier in any code token; the target points are zeroed.
- Comments in `agent_track3.py` cite the route numbers on which a constant was *measured* during development. No code path reads a route, town or scenario.
- `scripts/track3.sh` does not start the ground-truth logger.

</details>

<details>
<summary><b>Repository map</b></summary>

| Path | What |
|---|---|
| `team_code/agent_track3.py`, `agent_track3_{carla_f,b2d_c}.py` | the Track 3 agent (entry points for the two benchmarks) |
| `safedrive_vla/models/start_memory.py` | the temporal decision head: token builder, CMM wrapper, read-out, runtime `StartMemory` |
| `team_code/tele_tracks.py`, `cross_traffic.py`, `lights.py`, `stop_mark.py` | detector, tracker and the geometric guards |
| `team_code/looped_wsp.py`, `junction_wsp.py` | the written-weight control blocks |
| `tools/expert_stream.py`, `tools/video_cache.py`, `tools/video_train.py`, `tools/box_tokens.py`, `tools/probes/` | data streaming, features, labels, training |
| `scripts/setup.sh`, `scripts/get_data.sh`, `scripts/train_head.sh`, `scripts/track3.sh` | setup, the data, the training phase, the closed-loop run |
| `tools/track3_score.py`, `tools/track3_rules_audit.py` | local Track 3 score (run folders or a packed zip), rules audit |
| `tools/make_figures.py`, `tools/make_gifs.py`, `assets/` | the figures and clips of this page, their data and the tools that draw them |
| `weights/start_memory.pt` | the submitted head |
| `weights/start_memory_x10.pt` | the head step 3 trained from scratch, driven by the `x10` run |
| `results/submission_1074312.zip` | the 80 route files as uploaded (server score 92.3996) |
| `results/v30_team_code/` | the three agent files of the submitted build |
| `results/x10_local_run.zip` | the 80 route files of the `x10` run (local score 93.5888) |
| `data/spells_stage{1,2}.json.gz` | the pinned training frames |
| `docs/safedrive_vla_baseline.md`, `docs/install.md` | the SafeDrive-VLA baseline's README and install guide |

</details>

## Licences and credits

- The baseline repository is SafeDrive-VLA (Apache-2.0, `LICENSE`), and its checkpoint is used unmodified.
- The CMM cell is SakanaAI's Continuous Memory Machines. `scripts/setup.sh` clones it at a pinned commit rather than vendoring it, because that repository ships no licence file.
- BoxMOT is AGPL-3.0 and is installed into `third_party/boxmot` by `scripts/setup.sh`.
- Bench2Drive leaderboard and scenario runner: `third_party/bench2drive` (their licence). Two infrastructure-only changes were made in `leaderboard_evaluator.py`: it waits for the CARLA port instead of sleeping 60 s, and it kills a crashed server by port.
- SimLingo / PDM-Lite expert data: RenzKa/simlingo.
