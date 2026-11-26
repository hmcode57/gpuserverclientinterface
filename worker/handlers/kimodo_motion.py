"""NVIDIA Kimodo motions with constraints as a queue handler: prompt (+ constraints) in, somaskel30 motion out.

Two processes per GPU worker, both resident for the whole session:
  kmd-encode-serve   kimodo.cpp Q8_0 text encoder (~9 GB), the same one handlers/kimodo_encode.py uses
  motion_serve.py    NVIDIA's PyTorch Kimodo (~1.1 GB per model) in the venv from worker/kimodo/setup_motion.sh
The prompt is encoded by the first and the 4096-float embedding handed to the second, so the 8B LLM2Vec
model of upstream Kimodo is never loaded.

  python3 laptop/kimodo_motion.py "a person sits at a desk and turns a page" --constraints hands.json
  python3 laptop/submit.py --kind motion --family kimodo-motion --params '{"prompt": "a person waves"}'

Worker: --handler kimodo-motion=handlers.kimodo_motion:KimodoMotion
        (after worker/kimodo/setup.sh and worker/kimodo/setup_motion.sh)
Options (--opt): everything handlers/kimodo_encode.py takes, plus
                 preload=Kimodo-SOMA-RP-v1.1,... (models loaded at start; default the v1.1 model)
                 motion_python=..., motion_serve=... (override motion_ready.json / the serve script; tests)

params:  prompt               text (required unless embedding.f32 is uploaded; still used as the label)
         frames 120, steps 100, seed 0, model "Kimodo-SOMA-RP-v1.1"
         noise "numpy"        same starting noise as a local vector2motion run with this seed; "torch" = kimodo's
         cfg_weight [2, 2], cfg_type (model default: separated), postprocess true, first_heading_angle 0
         constraints          list in kimodo's constraints.json format (or upload constraints.json)
inputs:  embedding.f32        optional: use this embedding instead of encoding the prompt (parity tests)
         constraints.json     optional
outputs: local_rotations_xyzw.f32, root_positions.f32, skeleton.json, sampling_final_state.f32,
         posed_joints.f32, foot_contacts.f32, embedding.f32, result.json
"""
import json, os, subprocess, sys, tempfile, threading, time

from runtime import Handler
from handlers.kimodo_encode import KimodoEncode

HERE = os.path.dirname(os.path.abspath(__file__))
SERVE = os.path.join(os.path.dirname(HERE), "kimodo", "motion_serve.py")
OUTPUTS = ["local_rotations_xyzw.f32", "root_positions.f32", "skeleton.json", "sampling_final_state.f32",
           "posed_joints.f32", "foot_contacts.f32"]
DEFAULT_MODEL = "Kimodo-SOMA-RP-v1.1"


class KimodoMotion(Handler):
    def load(self):
        o = self.options
        self.encoder = KimodoEncode(self.device, o)
        self.encoder.load()  # refuses CPU unless allow_cpu=1
        home = o.get("home") or os.environ.get("KIMODO_HOME") or "/kaggle/working/kimodo"
        ready_path = os.path.join(home, "motion_ready.json")
        ready = json.load(open(ready_path)) if os.path.exists(ready_path) else {}
        python = o.get("motion_python") or ready.get("python")
        if not python:
            raise RuntimeError(f"kimodo motion not set up: no {ready_path} (run worker/kimodo/setup_motion.sh) "
                               "and no --opt motion_python=...")
        env = {**os.environ, "LOCAL_CACHE": "True",            # kimodo: use the downloaded weights, don't re-check
               "KIMODO_MOTION_PRELOAD": o.get("preload", DEFAULT_MODEL),
               "KIMODO_MOTION_DEVICE": "cpu" if self.device == "cpu" else "cuda"}
        if ready.get("hf_home"):
            env["HF_HOME"] = ready["hf_home"]
        t0 = time.time()
        self.proc = subprocess.Popen([python, o.get("motion_serve", SERVE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, env=env)
        self.stderr_tail = []
        threading.Thread(target=self._drain, daemon=True).start()
        first = self.proc.stdout.readline()
        if not first:
            raise RuntimeError(f"motion_serve.py failed to start (exit {self.proc.wait(10)}): "
                               + " | ".join(self.stderr_tail))
        self.serve_info = json.loads(first)
        if self.device != "cpu" and self.serve_info.get("device") != "cuda":
            raise RuntimeError(f"motion_serve.py came up on {self.serve_info.get('device')}, not cuda")
        self.motion_load_s = round(time.time() - t0, 2)
        print(f"kimodo motion ready on {self.serve_info} in {self.motion_load_s}s", flush=True)

    def _drain(self):
        for line in self.proc.stderr:
            line = line.rstrip()
            self.stderr_tail = (self.stderr_tail + [line])[-30:]
            print("motion_serve:", line, flush=True)

    def info(self):
        return {**self.encoder.info(), "motion": getattr(self, "serve_info", None),
                "motion_load_s": getattr(self, "motion_load_s", None)}

    def ask(self, req):
        try:
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        except (BrokenPipeError, OSError):
            line = ""
        if not line:  # process died: fail the job, the worker restarts and reloads cleanly
            raise RuntimeError(f"motion_serve.py exited ({self.proc.poll()}): {' | '.join(self.stderr_tail)}")
        ans = json.loads(line)
        if not ans.get("ok"):
            raise ValueError(ans.get("error"))
        return ans["metrics"]

    def run(self, job, ctx):
        p = ctx.params
        prompt = p.get("prompt")
        with tempfile.TemporaryDirectory() as tmp:
            emb_path = os.path.join(tmp, "embedding.f32")
            if "embedding.f32" in job["files"]:
                emb = ctx.input("embedding.f32")
                encode_s = 0.0
            else:
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError("params.prompt must be a non-empty string (or upload embedding.f32)")
                t0 = time.time()
                emb = self.encoder.encode(prompt)
                encode_s = round(time.time() - t0, 3)
            if len(emb) != 4096 * 4:
                raise ValueError(f"embedding has {len(emb)} bytes, expected {4096 * 4}")
            open(emb_path, "wb").write(emb)

            cons_path = None
            if "constraints.json" in job["files"]:
                cons_path = os.path.join(tmp, "constraints.json")
                open(cons_path, "wb").write(ctx.input("constraints.json"))
            elif p.get("constraints"):
                cons_path = os.path.join(tmp, "constraints.json")
                json.dump(p["constraints"], open(cons_path, "w"))

            out_dir = os.path.join(tmp, "out")
            req = {"model": p.get("model", DEFAULT_MODEL), "prompt": prompt or "motion", "embedding": emb_path,
                   "frames": int(p.get("frames", 120)), "steps": int(p.get("steps", 100)),
                   "seed": int(p.get("seed", 0)), "noise": p.get("noise", "numpy"),
                   "cfg_weight": p.get("cfg_weight", [2.0, 2.0]), "cfg_type": p.get("cfg_type"),
                   "postprocess": bool(p.get("postprocess", True)),
                   "first_heading_angle": float(p.get("first_heading_angle", 0.0)),
                   "constraints": cons_path, "out_dir": out_dir}
            ctx.progress(stage="sampling")
            metrics = self.ask(req)
            for name in OUTPUTS:
                ctx.output(name, open(os.path.join(out_dir, name), "rb").read())
            if "embedding.f32" not in job["files"]:  # an uploaded one is already on the job
                ctx.output("embedding.f32", emb)
            settings = {k: v for k, v in req.items() if k not in ("embedding", "constraints", "out_dir")}
            ctx.output("result.json", json.dumps({**settings, "constrained": bool(cons_path),
                                                  "constraints": p.get("constraints"),
                                                  "encode_s": encode_s, **metrics,
                                                  "encoder_backend": self.encoder.backend}, indent=2))
        return {"encode_s": encode_s, **metrics}

    def close(self):
        p = getattr(self, "proc", None)
        if p and p.poll() is None:
            try:
                p.stdin.close()
                p.wait(10)
            except Exception:
                p.kill()
        if getattr(self, "encoder", None):
            self.encoder.close()
