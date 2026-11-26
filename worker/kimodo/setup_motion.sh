#!/usr/bin/env bash
# Prepare NVIDIA's own Kimodo (PyTorch, with constraints + post-processing) next to the kimodo.cpp text encoder.
# Run as a session phase AFTER worker/kimodo/setup.sh (the motion handler encodes prompts with that encoder):
#   --phases preflight,kimodo,motion,workers --cmd "kimodo=bash worker/kimodo/setup.sh" \
#   --cmd "motion=bash worker/kimodo/setup_motion.sh"
# Custom phases start once per GPU; a lock makes the first copy do the work and the others wait for it.
#
# What it does:
#   - clones nv-tlabs/kimodo at a pinned commit
#   - makes a venv with --system-site-packages, so the image's CUDA torch is used (kimodo doesn't pin torch),
#     and installs kimodo into it (its exact transformers==5.1.0 pin stays inside the venv)
#   - builds MotionCorrection (C++, the foot-skate/constraint cleanup) as part of that install
#   - downloads the motion weights (not gated) for the models in KIMODO_MOTION_MODELS
# Writes $KIMODO_HOME/motion_ready.json, which handlers/kimodo_motion.py reads.
set -euo pipefail

if [ -d /kaggle/working ]; then KIMODO_HOME=${KIMODO_HOME:-/kaggle/working/kimodo}; else KIMODO_HOME=${KIMODO_HOME:-$PWD/kimodo}; fi
NV_REPO=${KIMODO_NV_REPO:-https://github.com/nv-tlabs/kimodo.git}
NV_COMMIT=${KIMODO_NV_COMMIT:-e1c219c}                  # main on 2026-10-15
MODELS=${KIMODO_MOTION_MODELS:-"Kimodo-SOMA-RP-v1.1 Kimodo-SOMA-RP-v1.2"}
NV_SRC="$KIMODO_HOME/nv-kimodo"
VENV="$KIMODO_HOME/nv-venv"
export HF_HOME=${HF_HOME:-/tmp/hf-home}                 # /tmp: not saved with the notebook output

mkdir -p "$KIMODO_HOME"
exec 9>"$KIMODO_HOME/.setup_motion.lock"
flock 9
if [ -f "$KIMODO_HOME/motion_ready.json" ]; then echo "kimodo motion already set up: $(cat "$KIMODO_HOME/motion_ready.json")"; exit 0; fi
t0=$(date +%s)
log() { echo "[kimodo-motion-setup +$(( $(date +%s) - t0 ))s] $*"; }

if [ ! -d "$NV_SRC/.git" ]; then
  log "cloning $NV_REPO at $NV_COMMIT"
  git clone -q "$NV_REPO" "$NV_SRC"
  git -C "$NV_SRC" checkout -q "$NV_COMMIT"
fi

if [ ! -x "$VENV/bin/python" ]; then
  log "venv on $(python3 --version) with the image's packages visible"
  python3 -m venv --system-site-packages "$VENV"
fi
"$VENV/bin/python" - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
EOF

# cmake >= 3.18 for MotionCorrection; pybind11 and Eigen are fetched by its CMakeLists if missing
command -v cmake >/dev/null || "$VENV/bin/pip" install -q cmake
log "installing kimodo (pip; builds MotionCorrection)"
"$VENV/bin/pip" install -e "$NV_SRC" > "$KIMODO_HOME/motion_pip.log" 2>&1 \
  || { tail -60 "$KIMODO_HOME/motion_pip.log"; exit 1; }
"$VENV/bin/python" - <<'EOF'
import torch, transformers, kimodo, motion_correction
from kimodo.skeleton import SOMASkeleton30
print("kimodo ok: torch", torch.__version__, "transformers", transformers.__version__, "cuda", torch.cuda.is_available())
EOF

for m in $MODELS; do
  log "weights nvidia/$m"
  "$VENV/bin/python" -c "from huggingface_hub import snapshot_download as s; print(s('nvidia/$m'))"
done

cat > "$KIMODO_HOME/motion_ready.json" <<EOF
{"python": "$VENV/bin/python", "src": "$NV_SRC", "commit": "$NV_COMMIT", "hf_home": "$HF_HOME",
 "models": "$MODELS"}
EOF
log "ready: $(cat "$KIMODO_HOME/motion_ready.json")"
