# NVIDIA Kimodo motions (with constraints) on Kaggle T4 x2

kimodo.cpp (the local Radeon path, `~/kimodo/vector2motion`) has no constraint input yet: hands can't be pinned
to a desk, a start pose can't be set. NVIDIA's own PyTorch Kimodo can (full-body keyframes, hand/foot
positions, root paths) and also cleans up foot skate. This runs it on the notebook GPUs.

```text
laptop                                       Kaggle T4 (one worker per GPU)
kimodo_motion.py ──► queue_server ◄──── handler kimodo-motion
  prompt, constraints.json                    ├─ kmd-encode-serve   Q8_0 text encoder (~9 GB), as for kimodo_encode
  ◄── motion folder in ~/kimodo/vector2motion/out/
                                              └─ motion_serve.py    NVIDIA Kimodo, PyTorch (~1.1 GB per model), own venv
```

The prompt is encoded with the same Q8_0 encoder as before and only the embedding goes to NVIDIA's model, so
its 8B text model never loads. Output is the **somaskel30** skeleton in the same files kmd-sample-embedding
writes, so `export_glb.py`, compare.html and skintokens' `retarget-generated` take it unchanged.

| File | Role |
|---|---|
| `worker/kimodo/setup_motion.sh` | Session phase after `setup.sh`: clones nv-tlabs/kimodo at `e1c219c`, venv with the image's torch, `pip install -e` (builds MotionCorrection), downloads `nvidia/Kimodo-SOMA-RP-v1.1` and `-v1.2` (not gated). |
| `worker/kimodo/motion_serve.py` | Resident model process in that venv, JSON lines over stdin/stdout. Keeps the 30 joints (switches off the 77-joint expansion). `noise: numpy` reproduces vector2motion's starting noise for a seed. |
| `worker/handlers/kimodo_motion.py` | Handler `kimodo-motion`: encodes, calls the model process, uploads the motion files. |
| `laptop/kimodo_motion.py` | Submits, waits, saves `<prompt>…-nv11/` (or `-nv12`) with `animation.glb` and `info.json`. |
| `tools/kimodo_motion_compare.py` | Compares two motion folders (model state, joint positions, hand heights, first-frame hand speed). |
| `tests/test_kimodo_motion.py` | Queue + handler + laptop save with stand-ins for both GPU processes. |

## Running it

Same as [kimodo-t4.md](kimodo-t4.md), with one more phase and the other handler:

```bash
--session-args '--session kaggleA --phases preflight,kimodo,motion,workers
  --cmd "kimodo=bash worker/kimodo/setup.sh" --cmd "motion=bash worker/kimodo/setup_motion.sh"
  --worker-args "--handler kimodo-motion=handlers.kimodo_motion:KimodoMotion" --budget-minutes 120'
```

Then:

```bash
python3 laptop/kimodo_motion.py "a person sits at a desk and turns a page" --frames 135
python3 laptop/kimodo_motion.py "..." --constraints hands.json --model Kimodo-SOMA-RP-v1.2
```

## Parity check (is the conversion right?)

Same embedding, same starting noise, v1.1, no post-processing, against a local kimodo.cpp clip:

```bash
C=~/kimodo/vector2motion/out/<local clip>
python3 laptop/kimodo_motion.py --embedding $C/embedding.f32 --frames <its frames> --no-postprocess --label parity
python3 tools/kimodo_motion_compare.py $C ~/kimodo/vector2motion/out/parity-<frames>f-nv11-nopp
```

## Constraints

kimodo's `constraints.json` format (see upstream `docs/source/user_guide/constraints.md`): Y up, metres, the
root starts at XZ (0, 0) facing +Z. Hand/foot constraints carry a full pose (`local_joints_rot` axis-angle for
every joint + `root_positions`); the constrained hand position comes from that pose by forward kinematics.
`tools/kimodo_hand_constraints.py` builds such a file from a pose in an existing clip plus target points:

```bash
python3 tools/kimodo_hand_constraints.py --pose-from ~/kimodo/vector2motion/out/<seated clip> --pose-frame 110 \
    --right-hand=-0.15,0.76,0.33@0,95 --left-hand 0.15,0.76,0.30@0 -o examples/kimodo-constraints/desk_hands_reading.json
```

Left is +X (the body faces +Z). A negative first number needs `--right-hand=-0.15,...` (with `=`).

## Status

Tested locally with stand-ins only (`tests/test_kimodo_motion.py`). Not yet run with the real model.
