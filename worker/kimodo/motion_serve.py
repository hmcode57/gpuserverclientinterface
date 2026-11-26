#!/usr/bin/env python3
"""NVIDIA Kimodo motion sampling as a long-lived process: one JSON request line in, one JSON answer line out.

Runs inside the venv from worker/kimodo/setup_motion.sh (its own transformers pin), started by
handlers/kimodo_motion.py. No text encoder is loaded here: each request brings the 4096-float prompt
embedding that kimodo.cpp's Q8_0 encoder made, so the 8B LLM2Vec model never loads.

Request  {"model": "Kimodo-SOMA-RP-v1.1", "prompt": str, "embedding": path to 4096 float32,
          "frames": int, "steps": int, "seed": int, "noise": "numpy"|"torch",
          "cfg_weight": [text, constraint], "cfg_type": null|"separated"|"regular"|"nocfg",
          "postprocess": bool, "first_heading_angle": float, "constraints": path|null, "out_dir": path}
Answer   {"ok": true, "metrics": {...}}  or  {"ok": false, "error": str}

noise "numpy" draws the starting noise exactly as ~/kimodo/vector2motion/run.py does
(np.random.default_rng(seed).standard_normal(frames * 369)), so a seed means the same start here as in a
local kimodo.cpp run. "torch" uses kimodo's own torch.randn after seed_everything(seed).

Outputs in out_dir, in the layout kmd-sample-embedding writes (somaskel30, the skeleton skintokens takes):
  local_rotations_xyzw.f32  [frames, 30, 4]   root_positions.f32  [frames, 3]   skeleton.json
  sampling_final_state.f32  [frames, 369] normalised model state before decoding (for parity checks)
  posed_joints.f32 [frames, 30, 3]   foot_contacts.f32 [frames, 4]
The model's somaskel77 expansion (relaxed finger joints) is switched off, so nothing is lost: the 77-joint
version only adds fixed finger poses.
"""
import json, os, sys, time

# Answers go to the real stdout; everything else (prints, tqdm, warnings) to stderr.
PROTO = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr

import numpy as np
import torch

from kimodo import load_model
from kimodo.constraints import load_constraints_lst
from kimodo.model.registry import get_short_key
from kimodo.tools import seed_everything
from scipy.spatial.transform import Rotation

DEVICE = os.environ.get("KIMODO_MOTION_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")


class GivenEmbedding:
    """Stands in for the text encoder: returns the embedding of the current request."""

    def __init__(self):
        self.embedding = None  # torch [4096]

    def to(self, device=None, dtype=None):
        return self

    def __call__(self, texts):
        n = 1 if isinstance(texts, str) else len(texts)
        return self.embedding.reshape(1, 1, -1).repeat(n, 1, 1).to(DEVICE), [1] * n


ENCODER = GivenEmbedding()
MODELS = {}


def model_for(name):
    if name not in MODELS:
        key = get_short_key(f"nvidia/{name}") or name
        t0 = time.time()
        m = load_model(key, device=DEVICE, text_encoder=ENCODER)
        sk = m.skeleton
        if type(sk).__name__ != "SOMASkeleton30":
            raise ValueError(f"{name}: skeleton {type(sk).__name__}, this server only writes somaskel30")
        sk.output_to_SOMASkeleton77 = lambda output: output  # keep the 30 joints the model predicts
        MODELS[name] = (m, round(time.time() - t0, 2))
        print(f"loaded {name} ({key}) on {DEVICE} in {MODELS[name][1]}s", flush=True)
    return MODELS[name][0]


def skeleton_json(sk, frames):
    """Same fields as kmd-sample-embedding's skeleton.json; offsets from the model's own T-pose."""
    names = [n for n, _ in sk.bone_order_names_with_parents]
    parents = [-1 if p is None else names.index(p) for _, p in sk.bone_order_names_with_parents]
    eye = torch.eye(3).repeat(1, len(names), 1, 1)
    _, rest, _ = sk.fk(eye.to(DEVICE), torch.zeros(1, 3, device=DEVICE))
    rest = rest.reshape(len(names), 3).cpu().numpy()
    offsets = [[0.0, 0.0, 0.0] if p < 0 else (rest[j] - rest[p]).tolist() for j, p in enumerate(parents)]
    return {"key": "soma30", "frames": frames, "fps": 30, "names": names, "parents": parents, "offsets": offsets}


def generate(req):
    model = model_for(req.get("model", "Kimodo-SOMA-RP-v1.1"))
    frames, steps, seed = int(req["frames"]), int(req.get("steps", 100)), int(req.get("seed", 0))
    dim = model.motion_rep.motion_rep_dim
    ENCODER.embedding = torch.from_numpy(np.fromfile(req["embedding"], "<f4").copy())
    if ENCODER.embedding.numel() != 4096:
        raise ValueError(f"embedding has {ENCODER.embedding.numel()} floats, not 4096")

    constraints = []
    if req.get("constraints"):
        constraints = load_constraints_lst(req["constraints"], model.skeleton, device=DEVICE)
    seed_everything(seed)

    final = {}
    gen = model._generate
    def keep_final(*a, **k):
        final["state"] = gen(*a, **k)
        return final["state"]
    model._generate = keep_final

    replaced = {"n": 0}
    randn = torch.randn
    if req.get("noise", "numpy") == "numpy":
        start = np.random.default_rng(seed).standard_normal(frames * dim).astype("<f4").reshape(1, frames, dim)
        def given_randn(*shape, **kw):
            s = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list, torch.Size)) else shape
            if tuple(s) == (1, frames, dim) and not replaced["n"]:
                replaced["n"] += 1
                return torch.from_numpy(start).to(kw.get("device") or DEVICE)
            return randn(*shape, **kw)
        torch.randn = given_randn
    t0 = time.time()
    try:
        kw = {}
        if req.get("cfg_type"):
            kw["cfg_type"] = req["cfg_type"]
        out = model(req.get("prompt") or "motion", frames, steps,
                    constraint_lst=constraints, cfg_weight=req.get("cfg_weight", [2.0, 2.0]),
                    first_heading_angle=float(req.get("first_heading_angle", 0.0)),
                    post_processing=bool(req.get("postprocess", True)), return_numpy=True, **kw)
    finally:
        torch.randn = randn
        model._generate = gen
    if req.get("noise", "numpy") == "numpy" and replaced["n"] != 1:
        raise RuntimeError(f"starting noise was used {replaced['n']} times, expected once")
    secs = round(time.time() - t0, 2)

    rot = np.asarray(out["local_rot_mats"], dtype=np.float64)  # [T, 30, 3, 3]
    if rot.shape != (frames, 30, 3, 3):
        raise RuntimeError(f"unexpected local_rot_mats shape {rot.shape}")
    xyzw = Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_quat().astype("<f4")  # scipy order: x, y, z, w
    d = req["out_dir"]
    os.makedirs(d, exist_ok=True)
    xyzw.tofile(os.path.join(d, "local_rotations_xyzw.f32"))
    np.asarray(out["root_positions"], "<f4").tofile(os.path.join(d, "root_positions.f32"))
    np.asarray(out["posed_joints"], "<f4").tofile(os.path.join(d, "posed_joints.f32"))
    np.asarray(out["foot_contacts"], "<f4").tofile(os.path.join(d, "foot_contacts.f32"))
    final["state"].detach().reshape(frames, dim).float().cpu().numpy().astype("<f4").tofile(
        os.path.join(d, "sampling_final_state.f32"))
    with open(os.path.join(d, "skeleton.json"), "w") as f:
        json.dump(skeleton_json(model.skeleton, frames), f)
    return {"sample_s": secs, "constraint_sets": len(constraints), "device": DEVICE, "motion_dim": dim,
            "load_s": MODELS[req.get("model", "Kimodo-SOMA-RP-v1.1")][1]}


def main():
    for name in [m for m in os.environ.get("KIMODO_MOTION_PRELOAD", "").split(",") if m]:
        model_for(name)
    PROTO.write(json.dumps({"ready": True, "device": DEVICE, "torch": torch.__version__}) + "\n")
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            ans = {"ok": True, "metrics": generate(json.loads(line))}
        except Exception as e:
            import traceback
            traceback.print_exc()
            ans = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        PROTO.write(json.dumps(ans) + "\n")


if __name__ == "__main__":
    main()
