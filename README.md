# NeuroStar — a memory clock for a frozen driving VLA

**SafeDrive-VLA + a CMM temporal decision head · RoboWorld 2026, Track 3 (SafeDrive-VLA)**

A driving policy that looks at one frame cannot tell time. It cannot know that the light turned green half a second ago, that the last oncoming car has just passed, or that it has already waited two minutes. Our entry keeps the released SafeDrive-VLA policy **frozen** and adds one small recurrent module that can: a **Continuous Memory Machine (CMM)** cell, a biologically inspired memory that reads the policy's own features four times a second and decides *when* a standing car may go. It is the only trained part (0.51 M parameters, one training phase).

| Build | CARLA-F NCR | B2D-C DS | SE | **Score** |
|---|---|---|---|---|
| **Submitted**: Codabench submission 1074312, build `v30` (`results/v30_team_code/`, head `weights/start_memory.pt`) | 98.4615 | 86.739 | 0.2005 | **92.3996** |
| **This repository**: build `x10`, head retrained from scratch by §7 step 3, guards updated after the deadline (§8). One local run, local scorer | 96.92 | 90.66 | 0.20 | **93.59** |
| `v30` rerun from a fresh copy, head retrained by step 3, local scorer | 96.92 | 80.89 | 0.20 | 88.71 |

Score = (NCR + DS) / 2 − SE. Every row is one closed-loop run of one build over all 80 routes, with no route re-run by choice.

- **The leaderboard score is 92.3996**, from build `v30`. The uploaded file is `results/submission_1074312.zip`.
- **`x10` was not submitted.** It is the build this repository now holds: the same frozen policy, the same head architecture, data and training recipe, and three guard files changed after the deadline (§8). Its result files are in `results/x10_local_run.zip`.
- Both zips rescore locally without driving (§7).

## Reproduce `x10` in a few lines

```bash
git clone https://github.com/MuhammadHakami/NeuroStar_safedrive_NeuroAI.git && cd NeuroStar_safedrive_NeuroAI
git clone https://github.com/roboworld2026/track3.git ../track3      # the 80 official route files and the packing tools
# environment, CARLA 0.9.15 and the released SafeDrive-VLA weights: docs/install.md (skip its SimLingo download)
bash scripts/setup.sh                                                # CMM, BoxMOT, checksums
bash scripts/get_data.sh                                             # the pinned expert frames, about 1 h 10 min
CARLA_ROOT=/path/to/carla0915 CUDA_VISIBLE_DEVICES=0 bash scripts/train_head.sh        # the one training phase -> work_dirs/start_memory.pt, about 1 h
T3_START=work_dirs/start_memory.pt CARLA_ROOT=/path/to/carla0915 GPU=0 \
  bash scripts/track3.sh x10 4 ../track3/routes/carla_f ../track3/routes/b2d_c         # 80 routes -> work_dirs/track3/x10/score.txt
```

- To skip the data and the training, drive the head that produced the 93.59: `T3_START=weights/start_memory_x10.pt`.
- To skip the driving, rescore the recorded run: see "Check the results without driving" in §7.
- A closed-loop run is a new draw each time; §7 says what a rerun scores and why.

---

## Contents

1. [The story: a policy that cannot tell time](#1-the-story-a-policy-that-cannot-tell-time)
2. [Visual evidence: four time-sensitive scenes](#2-visual-evidence-four-time-sensitive-scenes)
3. [Architecture: backbone, neck, head](#3-architecture-backbone-neck-head)
4. [The CMM cell: a memory clock, and why it is called biologically plausible](#4-the-cmm-cell-a-memory-clock-and-why-it-is-called-biologically-plausible)
5. [From answers to actions](#5-from-answers-to-actions)
6. [Training: one phase](#6-training-one-phase-scriptstrain_headsh)
7. [Reproduce it, step by step](#7-reproduce-it-step-by-step)
8. [What changed after the deadline (`v30` → `x10`)](#8-what-changed-after-the-deadline-v30--x10)
9. [Rule compliance](#9-rule-compliance-track-3-rule-4)
10. [Repository map](#10-repository-map)
11. [Licences and credits](#11-licences-and-credits)

---

## 1. The story: a policy that cannot tell time

**The baseline.** SafeDrive-VLA maps one camera frame and one instruction to a path, a speed plan and a driving mode, anew on every tick. The organisers' baseline entry stood at 58.28 on the Track 3 leaderboard when we started (24 November 2026).

**Where it fails.** A standing car has one decision that a per-frame policy gets wrong in both directions: it goes too early into a stream of traffic, or it waits forever and the scenario times out. The right answer is not in the frame. It is in what happened over the last seconds.

| Skill we wanted | What one frame cannot tell | The answer of the head that supplies it |
|---|---|---|
| Start when the light turns green | whether the light *has just changed* | launch within 1 s |
| Hold for a road user about to be in the way | how fast it is coming | a start now meets a road user within 4 s |
| Wait out a stream at an unprotected turn | that the stream keeps coming, and for how long it has | the same answer, held by the long-term memory |
| Pass an obstacle on a two-way road | when the last oncoming car has gone by | launch within 1 s and the launch clock (§4.1), behind the tracker's arrival gate |

**The idea.** We did not retrain the policy or add a second vision model. The policy already sees the scene; what it lacks is a memory that runs on a clock. So the head reads the frozen policy's own features (image tokens, language-model states, its mode token) plus the tracked vehicles of a tele camera, once every 0.25 s, and carries a state over the whole route. The recurrent core is a CMM cell, chosen because its building blocks are the ones a timing decision needs: neurons that respond to trends, a short-term and a long-term store, and a read-out built on how long neurons have been active together (§4).

**What it gave.** On held-out expert routes the head answers the timing questions that the released policy's own mode token cannot (§6):

| Held-out question | Released mode token, AUC | CMM head, AUC |
|---|---|---|
| launch within 1 s | 0.869 | 0.946 |
| a road user reaches the next 15 m within 3.5 s | 0.662 | 0.904 |
| a start now meets a road user within 4 s | 0.563 | 0.847 |

In the closed loop the whole agent (frozen policy, head, control block, guards) scored 92.3996 on the leaderboard. The head is one part of that gain, not all of it; §2 shows what the head itself did in the run.

---

## 2. Visual evidence: four time-sensitive scenes

Each clip is the front camera of the `x10` run (the 93.59 above), one frame per look of the head, played at twice real time. The panel under it draws only what the agent logged on that tick: the two answers the start is decided on, and which layer held the car. Clips are made by `tools/make_gifs.py` from the run's recorded frames and drive log.

| | |
|---|---|
| ![Pedestrians cross at night in rain](assets/gifs/pedestrians_night_rain.gif) | ![A red light turns green](assets/gifs/red_to_green.gif) |
| **Pedestrians at night, in rain (route 203, score 100).** The policy's own plan keeps rolling. As pedestrians step onto the road, the head's "a start now meets a road user" answer climbs from 0.13 to 0.64 and the head holds the car for 7 s. When they are across it falls below 0.30, the launch answer is at 0.79, and the car starts. | **Red to green (route 206, score 100).** While the light is red and traffic crosses, the meet answer stays between 0.51 and 0.59, above its hold line, and the colour reader holds as well. The launch answer alone would not have been enough: it touches 0.80 once during the red. The light turns green at t = 135.1 s. The launch answer is above 0.6 from 0.15 s later, and the car is rolling 1.3 s after the green. |
| ![A left turn across an oncoming stream](assets/gifs/left_turn_oncoming_stream.gif) | ![A pass around an accident with oncoming traffic](assets/gifs/pass_accident_oncoming.gif) |
| **Left turn across an oncoming stream (route 104, score 100).** The car stands for 107 s while cars keep crossing its way. The answer stays above 0.30 for the whole stand. Ground truth logged beside the drive (analysis only) says that at 348 of the 428 looks of this stand a start would have met a car within 4 s. | **Passing an accident on a two-way road (route 172, score 100).** Oncoming cars use the lane the car needs. The pass itself is held by the tracker's arrival gate; the head's meet answer, drawn here for comparison, falls from 0.76 to 0.20 as the last of them goes by, and the car pulls out. |

**The run in numbers.** A hold by the head is logged only on ticks where the policy's own plan wanted to move. In the `x10` run:
- The head overrode the policy's plan on **2,132 ticks (107 s), at 21 of the 40 B2D-C routes**.
- For the 25 routes whose ground-truth log is complete, a start on those ticks would have met a road user within 4 s on 40 % of the looks, and within 8 s on 64 %.

**What it still gets wrong.** The same ground truth shows 33 starts into a road user within 4 s in that run. The head had answered "hold" at 27 of them. The start came from a wait budget that ran out, or from a restart inside a junction, where the head's answer is no longer asked (§5). Three of the five worst routes of the run (215, 218, 85) are of this kind. Closing that gap is the work that follows this release.

---

## 3. Architecture: backbone, neck, head

In the terms of the detection literature: a **backbone** that extracts features, a **neck** that fuses them, and a **head** that predicts. Here the backbone is frozen, the neck fuses over sources *and over time*, and the head answers twelve timing questions.

```mermaid
flowchart LR
  subgraph IN["Permitted inputs"]
    F["front camera<br/>1024×512, 110°"]
    T["tele camera<br/>1024×320, 40°"]
    I["instruction stream<br/>(official interface)"]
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

The instruction is the only navigation signal. Target points, route-planner commands, maps and simulator state never reach the model, the head or the rules (§9).

### 3.1 Backbone (frozen)

| Block | Role | Output the neck reads | Weights |
|---|---|---|---|
| InternVL3 vision encoder + projector | the front frame as 4 tiles × 256 tokens | 64 image tokens (4×4 average pool per tile), 896 wide | frozen, as released |
| Qwen2 language model, 24 layers | frame + instruction + speed → path, speed plan, mode token | the last prompt token after layers 12, 16, 20 and 24 (four depths, as a feature pyramid takes four stages), and the mode token's log-odds | frozen, as released |
| Faster R-CNN MobileNetV3-FPN + OccluBoost | vehicles in the tele camera, tracked | 8 tracks × (centre, width, bottom edge, seen) over the last 4 looks | frozen COCO weights; the tracker has none |

The policy is SafeDrive-VLA (InternVL3-1B with a mode token and world-model dreaming), byte for byte the release: sha256 `12b76dc2…d161`, checked by `scripts/setup.sh`. Source: [Danielxsy/safedrive-vla](https://huggingface.co/Danielxsy/safedrive-vla).

### 3.2 Neck (trained): tokens, read, memory

```mermaid
flowchart TB
  subgraph TOK["78 tokens per look (d = 128)"]
    A1["64 image tokens<br/>LayerNorm(896) → Linear(896→128) + position"]
    A2["4 language-state tokens<br/>LayerNorm(896) → Linear(896→128) + position"]
    A3["8 track tokens<br/>Linear(16→128) → GELU → Linear(128→128)"]
    A4["1 ego token<br/>speed / 5, mode log-odds / 5 → Linear(2→128)"]
    A5["1 manoeuvre token<br/>Embedding(8, 128)"]
  end
  DROP["Dropout 0.2"]
  READ["Cross-attention read, 4 heads<br/>query = the cell's input synchronisation<br/>keys / values = the 78 tokens"]
  CELL["CMM cell (§4)<br/>one tick per look, state kept across the route"]
  TOK --> DROP --> READ --> CELL
  CELL -. "input synchronisation → next look's query" .-> READ
```

### 3.3 Head (trained): twelve answers

The read-out works on the cell's output synchronisation S_t: `Linear(128→12)` plus a token-max term, the maximum over the 64 image tokens of `Linear(GELU(token + Linear(S_t)))`. Twelve sigmoid answers come out every 0.25 s:

| Answers | Question | Horizons |
|---|---|---|
| 1–4 | does the expert launch within … | 0.25 / 0.5 / 1 / 2.5 s |
| 5–8 | does a road user reach the next 15 m of the path within … | 1 / 2 / 3.5 / 6 s |
| 9–12 | does a start now meet a road user within … | 2 / 4 / 8 / 12 s |

### 3.4 Layers and parameters of the trained part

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

### 3.5 Everything in the agent, and where it comes from

| Part | Role | Weights | Source |
|---|---|---|---|
| SafeDrive-VLA | camera + instruction → path, speed plan, driving mode; **the features the head reads** | frozen | [Danielxsy/safedrive-vla](https://huggingface.co/Danielxsy/safedrive-vla) |
| **CMM temporal decision head** (`safedrive_vla/models/start_memory.py`) | when to start from standstill, and whether a start now meets a road user | **trained by us, 0.51 M** | `scripts/train_head.sh` |
| CMM cell | the head's recurrent core | trained with the head | [SakanaAI/continuous-memory-machines](https://github.com/SakanaAI/continuous-memory-machines) @ `2bdb6a4` |
| Vehicle / person detector | boxes on the tele, front, side and rear cameras | frozen COCO weights (Faster R-CNN MobileNetV3-FPN) | torchvision |
| Tele tracker (`team_code/tele_tracks.py`) | boxes → tracks → the head's track tokens | none (Kalman + association) | BoxMOT 26.0.0 OccluBoost (AGPL-3.0) |
| LoopedWSP control block (`team_code/looped_wsp.py`) | instruction words → speed governor, throttle / brake, steering PID, as one transformer block looped 12 times | **written, not trained**: the weights encode the control law, and a Python copy checks it every tick | `build_weights()` in `team_code/looped_wsp.py` |
| Agent (`team_code/agent_track3.py`) | instruction parsing, manoeuvre memory, geometric guards | none | this repository |

---

## 4. The CMM cell: a memory clock, and why it is called biologically plausible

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

### 4.1 Three clocks

Time enters the decision in three places, from fast to slow.

| Clock | Where | Time scale | What it keeps |
|---|---|---|---|
| **Sliding window** | short-term memory: the last 16 pre-activations of every neuron | 4 s at 4 Hz | "the last car passed 2 s ago" |
| **Leaky timers** | the two synchronisers: for each of 128 neuron pairs, α_t = e^{−r} α_{t−1} + z_i z_j with a learned decay r ∈ [0, 15] | from one look (r large) to the whole route (r = 0) | how long two neurons have been active together: a bank of 256 learned timers, with no fixed window |
| **Launch clock** | the decision rule: P(launch ≤ 2.5 s) is read as a rate and summed while the car stands, C_t = C_{t−1} + 0.25 · (−ln(1 − p_t) / 2.5) | seconds to minutes | an answer that stays high must end in a start. The car starts when C passes 2.0 and the current frame agrees. This clock times the start where no manoeuvre is instructed (road following, a pass); at an instructed manoeuvre the launch and meet answers decide directly (§5) |

The state is never reset during a route, so a long wait is remembered as a long wait. Training uses clips around each stand (§6); driving runs the same cell continuously.

### 4.2 Why it is called biologically plausible

The cell is SakanaAI's Continuous Memory Machine, which builds on the Continuous Thought Machine: neurons with their own temporal dynamics, and synchrony between neurons as the representation. We use the cell as published; the table says what each mechanism is modelled on and what it does for driving. These are design principles taken from neuroscience, not a claim that the cell reproduces a brain circuit.

| Mechanism in the cell | Biological counterpart it is modelled on | What it does for the driving decision |
|---|---|---|
| **Neuron-level models**: each of the 128 neurons has its own weights over its last 16 pre-activations | a neuron integrates its own recent input over time (dendritic and membrane dynamics) instead of applying one shared static non-linearity | a neuron can respond to a *trend* (a gap opening, a box growing) rather than to a single frame |
| **Synchronisation as the representation**: the output is the decayed co-activity of 128 neuron pairs, with a learned decay per pair | population coding through spike-timing synchrony and coincidence detection | the read-out sees which neurons have been active *together* and for how long |
| **Short-term memory**: a sliding window of the last 16 pre-activations | working memory | the last seconds, exactly |
| **Long-term memory**: 16 learned slots, rewritten every look by a memory transformer that lets the two stores exchange | consolidation from working memory into a longer-lived store | patterns that outlast 4 s, such as a stream that keeps coming or a light phase |
| **Attention driven by the network's own state**: the query is the input synchronisation, not a fixed learned query | top-down attention: what the population is doing decides where it looks next | while waiting it can attend to the tracks and the image region that matter for this decision |
| **Continuous time**: one tick per look, state never reset during a route | an always-on recurrent circuit rather than a clip classifier | no window to fall out of |
| **Launch clock** (our decision rule, not part of the cell) | ramp-to-threshold accumulation, as in models of interval timing and evidence accumulation | a start that is due does come, and never on one frame's say |

### 4.3 How it joins the baseline

- **It reads, it does not replace.** The head's inputs are the frozen policy's own image tokens and language-model states. No second vision model looks at the scene, and the policy's bytes do not change, so the baseline's driving is kept.
- **It gates one decision.** While the car moves, the policy drives. The head decides the start of a standing or creeping car, and can hold a plan that rolls into a manoeuvre (§5).
- **It is small.** 0.51 M trained parameters against roughly one billion frozen ones; about 10 minutes of training after a 50-minute feature cache.

---

## 5. From answers to actions

The head runs in the B2D-C agent. The CARLA-F agent, which is scored on following instructions, drives on the frozen policy, the instruction parser and the control block.

When a manoeuvre is instructed (turn, lane change, go straight at a junction), the car may be standing or rolling up to it. In that case:
- It starts when the mean **P(launch ≤ 1 s)** over 3 looks (0.75 s) is above **0.6**.
- It holds while **P(a start now meets a road user ≤ 4 s)** is above **0.3**. This threshold holds 94 % of the expert-set starts that would meet a car within 4 s.
- It stays put when **P(launch ≤ 1 s)** is below **0.1**.

Where no manoeuvre is instructed (a stop on the road, a pass around an obstacle), the launch answers and the launch clock of §4.1 time the start, and the tracker's arrival gate holds a pass while a vehicle is coming.

Around the head, `agent_track3.py` keeps two kinds of hand-written logic:
- **Geometric guards** that hold or slow the car: stopping distance to the car ahead, side-camera cross traffic, red light read by colour, persons near the path.
- **Wait budgets** that end a stand which lasts too long, because a scenario that times out scores less than a late start. The head's hold ends after 40 s at one manoeuvre, the arrival gate after 120 s, and the head is not asked again once the manoeuvre has begun.

All of them use the same inputs as the head, and none of them depends on the route. The wait budgets are where the remaining collisions come from (§2): they trade a certain time-out for a start the head advised against.

---

## 6. Training: one phase (`scripts/train_head.sh`)

**Data.** The data is the public SimLingo / PDM-Lite expert set ([RenzKa/simlingo](https://huggingface.co/datasets/RenzKa/simlingo)), subsets `lb1_split` and `training_1_scenario`. The training frames are pinned: `data/spells_stage{1,2}.json.gz` list every standing "spell", meaning frames 0.25 s apart around each stop of the expert, with held-out routes marked. Stage 1 has 1,062 spells and 30,845 frames; stage 2 has 1,770 spells and 39,996 frames. No route of either benchmark is in this data. `scripts/get_data.sh` collects exactly the archives these frames come from (§7, step 2).

**Inputs** are cached once through the frozen SafeDrive-VLA (`tools/video_cache.py`), with the same prompt and the same pooling as at driving time.

**Labels** come from the expert's recorded future. They are used in training only:
- when the expert starts;
- when a road user reaches the next 15 m of its path (`tools/probes/conflict_time.py`);
- when a start now would meet one (`tools/probes/go_time.py`);
- the tele-camera track tokens (`tools/box_tokens.py`). These are the dataset's boxes, noised to look like the live tracker's output.

**Optimisation.** One head trained through two curriculum steps in one script:

| Step | Data | Answers | Tokens | Epochs, LR | 
|---|---|---|---|---|
| (a) | all standing spells (stage 1) | 4 launch horizons | image + language-state + ego + manoeuvre | 12, 1e-3 |
| (b) | spells at junction manoeuvres and obstacles (stage 2) | + 4 conflict + 4 meet horizons | + 8 track tokens, token-max read-out | 4, 3e-4 |

Common settings:
- AdamW, weight decay 0.05, batches of 16 spells.
- 30-step warm-up, then cosine decay; gradient clipping at 1.0.
- Frame-weighted BCE; back-propagation through time over each whole spell; seed 0.
- Step (b) keeps step (a)'s cell and questions and adds the new ones.

**It reproduces.** We ran §7 from a fresh copy of this folder, with a new environment and every model downloaded from its source:
- The feature caches and labels that step 3 builds are bit-identical to ours.
- The retrained head matches the shipped weights on the held-out routes. All 11 answers that have both outcomes among the held-out spells are within ±0.002 AUC. (The 12th, a meeting within 12 s, is positive on every held-out frame.)
- The weights themselves differ slightly, because GPU training is not bit-deterministic. That retrained head is `weights/start_memory_x10.pt`, the one the `x10` run drove.

For scale, the last column is the AUC of the released mode token on the same question:

| held-out answer | shipped head AUC | retrained AUC | released mode token AUC |
|---|---|---|---|
| launch ≤ 1 s, all | 0.946 | 0.946 | 0.869 |
| launch ≤ 1 s, junction + obstacle spells | 0.939 | 0.940 | 0.916 |
| road user ≤ 3.5 s, all | 0.904 | 0.905 | 0.662 |
| start meets a road user ≤ 4 s, all | 0.847 | 0.848 | 0.563 |
| start meets a road user ≤ 8 s, all | 0.850 | 0.850 | 0.670 |

The time is about 50 min for the two feature caches and their labels, and about 10 min for the training, on one 80 GB GPU.

---

## 7. Reproduce it, step by step

Steps 0–3 reproduce exactly: the same data, bit-identical features and labels, and a head within ±0.002 AUC of the shipped one. Step 4, the closed loop, gives a new draw of the score each time; see "What a rerun scores" below.

Every command runs from this folder (`conda activate safedrive`). The official Track 3 toolkit sits next to it:

```bash
git clone https://github.com/roboworld2026/track3.git ../track3     # the 80 route files, pack_submission.py, check_submission.py
```

| # | Step | Command | Result | Time |
|---|---|---|---|---|
| 0 | Environment and released weights | [docs/install.md](docs/install.md): conda env `safedrive`, CARLA 0.9.15, InternVL3-1B, `hf download Danielxsy/safedrive-vla --local-dir ckpts/safedrive-vla`. **Skip its SimLingo download**: step 2 fetches only what the head needs. | `ckpts/safedrive-vla/safedrive_vla/model.ckpt` | — |
| 1 | Third-party pieces, checksums | `bash scripts/setup.sh` | CMM @ `2bdb6a4` and BoxMOT 26.0.0 in `third_party/`, `model.ckpt: OK`, COCO detector cached, sha256 of the submitted head `354cfcb8…` | minutes |
| 2 | Collect the expert data | `bash scripts/get_data.sh` | the SimLingo archives that hold the pinned frames, streamed into `database/simlingo/data/simlingo/{lb1_split,training_1_scenario}` (47 GB kept); ends with `every pinned frame is on disk` | ≈ 1 h 10 min |
| 3 | Preprocess + train (the one phase) | `CARLA_ROOT=/path/to/carla0915 CUDA_VISIBLE_DEVICES=0 bash scripts/train_head.sh` | `work_dirs/start_memory.pt` and a `RESULT` line | ≈ 1 h |
| 4 | Closed loop, all 80 routes | `bash scripts/track3.sh …` (below) | `work_dirs/track3/<tag>/{carla_f,b2d_c}`, `score.txt` | 3.5–5 h (CARLA-F about 30–45 min, then B2D-C) |
| 5 | Score, pack, check | `tools/track3_score.py`, `../track3/tools/pack_submission.py` | `SCORE` line, `submission.zip` | minutes |

Steps 2 and 3 can be skipped: `weights/start_memory_x10.pt` is the head step 3 gave us, and `weights/start_memory.pt` is the head that was submitted. The steps are there to show where the head comes from.

### Step 2 — collect the data (`scripts/get_data.sh`)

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

### Step 3 — preprocess and train (`scripts/train_head.sh`)

| Sub-step | Tool | Writes | Time |
|---|---|---|---|
| 3.1 Check that the 70,841 pinned frames are on disk (30,845 for stage 1, 39,996 for stage 2), then expand the spell lists | inline | `database/video_cache_stage{1,2}/spells.pt` | seconds |
| 3.2 Run every frame through the frozen SafeDrive-VLA, with the same prompt and pooling as in the car (resumable) | `tools/video_cache.py` | `tok.npy` (64 image tokens), `read.npy` (last-token states after layers 12/16/20/24), `margin.npy` (mode log-odds), `lab.pt` (speed, light, command, lead per frame) | ≈ 50 min for 3.2 + 3.3 (cache: 19 min stage 1, 30 min stage 2) |
| 3.3 Labels from the expert's recorded future, stage 2 | `tools/probes/conflict_time.py`, `tools/probes/go_time.py`, `tools/box_tokens.py` | `tconf.npy` (s until a road user reaches the next 15 m), `tgo.npy` (s until a start now meets one), `tele_gt.npy` (tele-camera track tokens) | |
| 3.4 Curriculum step (a): stage 1, 4 launch answers, 12 epochs | `tools/video_train.py` | `work_dirs/head_stage1.pt` | ≈ 10 min for 3.4 + 3.5 |
| 3.5 Curriculum step (b): stage 2, all 12 answers, track tokens, token-max, 4 epochs | `tools/video_train.py` | `work_dirs/start_memory.pt` | |

- If any pinned frame is missing, the script stops at 3.1 rather than train on less data, because `video_cache.py` would drop the spell silently.
- The last line of 3.5 is `RESULT {…}`. For each answer and each group of held-out spells, it gives `[AUC of the head, AUC of the released mode token]`. The head's AUC matches the table in §6 within ±0.002.
- Measured from a fresh copy: 3.1–3.3 take 35 min (cache 14 min for stage 1, 18 min for stage 2) and 3.4–3.5 take 4 min, on one RTX PRO 6000.
- The same line for the shipped head: `VC_OUT=database/video_cache_stage2 python tools/video_train.py --init weights/start_memory.pt --focus --target all --tokmax --tokens all+box --epochs 0 --out work_dirs/check.pt`.

### Step 4 — closed loop on the 80 routes

The slots share one GPU through CUDA MPS. Start its daemon once, without `CUDA_VISIBLE_DEVICES`, in the shell that then runs the agents. Without MPS a tick takes about twice as long:

```bash
export CUDA_MPS_PIPE_DIRECTORY=$PWD/work_dirs/mps CUDA_MPS_LOG_DIRECTORY=$PWD/work_dirs/mps/log
mkdir -p $CUDA_MPS_LOG_DIRECTORY && env -u CUDA_VISIBLE_DEVICES nvidia-cuda-mps-control -d    # stop it later: echo quit | nvidia-cuda-mps-control
```

Then run the 80 routes, with `GPU` set to the index of the GPU that holds the slots:

```bash
# build x10 (this repository) with the head of step 3: the run behind the 93.59
T3_START=work_dirs/start_memory.pt CARLA_ROOT=/path/to/carla0915 GPU=0 bash scripts/track3.sh x10 4 ../track3/routes/carla_f ../track3/routes/b2d_c
#   the same head without steps 2 and 3:   T3_START=weights/start_memory_x10.pt

# build v30, exactly as submitted: put its three files back, and drive the submitted head (the default)
cp results/v30_team_code/*.py team_code/
CARLA_ROOT=/path/to/carla0915 GPU=0 bash scripts/track3.sh v30 8 ../track3/routes/carla_f ../track3/routes/b2d_c
```

- `scripts/track3.sh` runs `slots` CARLA servers and agents side by side on one GPU, then prints the local score into `work_dirs/track3/<tag>/score.txt`.
- B2D-C towns with traffic need about 8–9 GB of GPU memory per slot, and each CARLA server takes 3–14 GB of RAM. The submitted run used 8 slots on one 80 GB GPU, through CUDA MPS; the `x10` run used 4 (3 for CARLA-F). Use fewer slots when RAM is short: the GPU is the bottleneck, so 5 slots finish in about the same time as 8.
- An interrupted run resumes if you run the same command again. Finished routes are kept, and only the routes without a complete result are driven again.

**What a rerun scores.** A rerun does not give the same number, and not necessarily one within 1 % of it.
- The closed loop is not deterministic. Two runs of the same build, on the same routes, already generate different action tokens 1 to 15 ticks into a route, before the car has moved, because CARLA's rendering and the policy's bf16 generation are not bit-exact. From there each run is its own draw.
- About ten B2D-C routes are close calls that go either way: a gap taken or missed, a late pass around an obstacle, a red light read late. Each one moves the score by 0.5 to 1.25 points.
- Full runs of the `v30` agent family on our machine (builds v19–v42, same scorer) scored 89.46, 91.61, 91.68, **92.40** (the submitted run, the highest), 91.32 and 88.01. The `v30` test from a fresh copy (step 3's own head, 5 then 4 slots) scored **88.71**.
- `x10` scored **93.59** in its one full run: NCR 96.92 (63 of 65 instructions), SE 0.20, DS 90.66. Its lost routes are the close calls named above: starts into a flow with no gap (routes 197, 198, 215, 218, 85), a pass around an accident on a two-way road (70), and one scenario time-out (10).

### Step 5 — score, pack, check

```bash
CARLA_ROOT=/path/to/carla0915 python tools/track3_score.py --carla-f work_dirs/track3/x10/carla_f --b2d-c work_dirs/track3/x10/b2d_c \
    --routes-f ../track3/routes/carla_f --routes-c ../track3/routes/b2d_c      # = score.txt: per route, then NCR, SE, DS, SCORE
HERE=$PWD; cd ../track3
python tools/pack_submission.py --carla-f $HERE/work_dirs/track3/x10/carla_f --b2d-c $HERE/work_dirs/track3/x10/b2d_c -o submission.zip
python tools/check_submission.py submission.zip
```

`tools/track3_score.py` uses the server's formula. It leaves out the 5 CARLA-F routes the server does not score, and it needs `CARLA_ROOT` for the OpenDRIVE maps.

### Check the results without driving

`results/submission_1074312.zip` is the file uploaded as submission 1074312; Codabench scored it at `92.3996000000`. `results/x10_local_run.zip` holds the 80 route files of the `x10` run, packed by the same tool. The local scorer reads both as they are:

```bash
for z in submission_1074312 x10_local_run; do
  mkdir -p work_dirs/$z && unzip -q results/$z.zip -d work_dirs/$z
  CARLA_ROOT=/path/to/carla0915 python tools/track3_score.py --carla-f work_dirs/$z/carla_f --b2d-c work_dirs/$z/b2d_c \
      --routes-f ../track3/routes/carla_f --routes-c ../track3/routes/b2d_c --quiet
done
# submission_1074312:  CARLA-F NCR=98.46 SE=0.20 (n=35)   B2D-C DS=86.74   SCORE 92.3996
# x10_local_run:       CARLA-F NCR=96.92 SE=0.20 (n=35)   B2D-C DS=90.66   SCORE 93.5888
```

### Module self-checks

Set `PYTHONPATH` to `$CARLA_ROOT/PythonAPI/carla:.:third_party/bench2drive/leaderboard:third_party/bench2drive/scenario_runner` first, then run:
- `python team_code/agent_track3.py`
- `python -m safedrive_vla.models.start_memory`
- `python team_code/looped_wsp.py`
- `python team_code/cross_traffic.py`
- `python tools/expert_stream.py x`

---

## 8. What changed after the deadline (`v30` → `x10`)

After the deadline we reran §7 from a fresh copy and the submitted build scored 88.71, which is the run-to-run spread described above. We then traced the lost routes tick by tick, from the camera to the controls, on recordings of the 80 routes with the ground truth logged beside the drive for analysis, and changed three files. None of the changes touches the frozen policy, the head's architecture, its data or its training recipe, and none reads a route or a scenario.

| File | Change | Why |
|---|---|---|
| `team_code/cross_traffic.py`, `team_code/agent_track3.py` | The arrival of a vehicle is read from the growth of its whole box, and for a pass only in the next lane. | Against ground truth, the old reader's gate was busy on 79 % of the stand ticks with nothing coming at obstacles and on 63 % at junctions (cars driving away, cars two lanes over, box noise). The new one: 34 % and 19 %, with the cars that do come still read. |
| `team_code/agent_track3.py` | A rear camera, the fifth of the six allowed, for a pass on a one-way road. | A pass into the next lane was hit from behind, where no camera looked. |
| `team_code/lights.py`, `team_code/agent_track3.py` | A traffic-light box counts only if it hangs above the camera. The far signal head is read only inside an instructed junction manoeuvre. With no manoeuvre instructed, the red-light hold takes only a light at least 2.5° above the horizon. | A red dot 100 m ahead, read at night from a queue, held the car on a free road for 31 and 79 s; the start that followed met an oncoming car. |
| `team_code/agent_track3.py` | Obstacle pass: a start into a stream that comes from behind is driven on the policy's own path for a fixed time; head-on traffic seen in the next lane confirms a two-way road; on a road with neither, the pass starts after a quiet stand and is driven through. | Passes ended in a stop-and-look loop beside the obstacle. |
| `team_code/cross_traffic.py` | Side cameras: a vehicle's approach is read from the height of its box over the whole window, for boxes at least 50 px high; boxes of 65 px or more are read by their width at the two ends of the window. | Boxes of parked cars that merge and split raised false alarms, and a vehicle that came out from behind a sign was missed. |

The three `v30` files are kept in `results/v30_team_code/`, so the submitted build can be driven as it was (§7, step 4). The head `x10` drives is the one step 3 trains from scratch, not the submitted file.

---

## 9. Rule compliance (Track 3, rule 4)

- **Inputs.**
  - Camera images: the baseline's front camera in both agents; the B2D-C agent adds tele, left, right and rear RGB cameras (five in all, of the six allowed). The submitted `v30` build had no rear camera.
  - The instruction stream, delivered through the official interface.
  - The baseline agent's own speedometer and IMU, for ego speed and heading.
  - The baseline agent also mounts GNSS for its instruction schedule (the official interface, unchanged). Our code does not read it.
  - No LiDAR, radar or other sensor.
- **Never used:**
  - route-planner commands;
  - target points: the base agent's target points are zeroed before the model sees them;
  - route polylines, the route XML, scenario definitions, maps;
  - privileged simulator state.

  The ground-truth boxes, ids and futures of the expert data are used as **training labels only**. The ground-truth numbers quoted in §2 come from a logger that ran as a separate, passive process beside the `x10` run, for analysis after the drive. No agent module reads it, and `scripts/track3.sh` does not start it.
- **No route- or scenario-specific behaviour.**
  - `python tools/track3_rules_audit.py .` checks our 12 agent files and prints `no finding in 12 files`. It checks four things:
    - the only sensor we add is a camera;
    - no simulator, planner or route access;
    - no route, town or scenario identifier in any code token;
    - the target points are zeroed.
  - Comments in `agent_track3.py` cite the route numbers on which a constant was *measured* during development. No code path reads a route, town or scenario.
- **One build, one run.** All 80 route files of each zip in `results/` come from one closed-loop run of one build. Nothing was edited, assembled from several runs or re-run selectively.

## 10. Repository map

| Path | What |
|---|---|
| `team_code/agent_track3.py`, `agent_track3_{carla_f,b2d_c}.py` | the Track 3 agent (entry points for the two benchmarks) |
| `safedrive_vla/models/start_memory.py` | the temporal decision head: token builder, CMM wrapper, read-out, runtime `StartMemory` |
| `team_code/tele_tracks.py`, `cross_traffic.py`, `lights.py`, `stop_mark.py` | detector, tracker and the geometric guards |
| `team_code/looped_wsp.py`, `junction_wsp.py` | the written-weight control blocks |
| `tools/expert_stream.py`, `tools/video_cache.py`, `tools/video_train.py`, `tools/box_tokens.py`, `tools/probes/` | data streaming, features, labels, training |
| `scripts/setup.sh`, `scripts/get_data.sh`, `scripts/train_head.sh`, `scripts/track3.sh` | setup, the data, the training phase, the closed-loop run |
| `tools/track3_score.py`, `tools/track3_rules_audit.py` | local Track 3 score (run folders or a packed zip), rules audit |
| `tools/make_gifs.py`, `assets/gifs/` | the clips of §2 and the tool that draws them from a recorded run |
| `weights/start_memory.pt` | the submitted head |
| `weights/start_memory_x10.pt` | the head step 3 trained from scratch, driven by the `x10` run |
| `results/submission_1074312.zip` | the 80 route files as uploaded (server score 92.3996) |
| `results/v30_team_code/` | the three agent files of the submitted build |
| `results/x10_local_run.zip` | the 80 route files of the `x10` run (local score 93.5888) |
| `data/spells_stage{1,2}.json.gz` | the pinned training frames |
| `docs/safedrive_vla_baseline.md`, `docs/install.md` | the SafeDrive-VLA baseline's README and install guide |

## 11. Licences and credits

- The baseline repository is SafeDrive-VLA (Apache-2.0, `LICENSE`), and its checkpoint is used unmodified.
- The CMM cell is SakanaAI's Continuous Memory Machines. `scripts/setup.sh` clones it at a pinned commit rather than vendoring it, because that repository ships no licence file.
- BoxMOT is AGPL-3.0 and is installed into `third_party/boxmot` by `scripts/setup.sh`.
- Bench2Drive leaderboard and scenario runner: `third_party/bench2drive` (their licence). Two infrastructure-only changes were made in `leaderboard_evaluator.py`: it waits for the CARLA port instead of sleeping 60 s, and it kills a crashed server by port.
- SimLingo / PDM-Lite expert data: RenzKa/simlingo.
