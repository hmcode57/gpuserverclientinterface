#!/usr/bin/env python3
"""Make motions with NVIDIA's Kimodo on the notebook GPUs (handler kimodo-motion), with optional constraints,
and save them next to the local kimodo.cpp motions, so ~/kimodo/vector2motion's compare.html shows both.

  python3 laptop/kimodo_motion.py "a person sits at a desk and turns a page" --frames 135
  python3 laptop/kimodo_motion.py "a person sits at a desk and turns a page" --constraints hands.json
  python3 laptop/kimodo_motion.py --embedding ~/kimodo/vector2motion/out/<clip>/embedding.f32 \
      --frames 135 --no-postprocess --label <clip>          # parity check against a local clip
  python3 laptop/kimodo_motion.py --fetch JOB_ID [...]       # download earlier jobs

Each motion lands in ~/kimodo/vector2motion/out/<prompt>[-seedN][-Nf][-Nsteps]-nv11[-<constraints>][-nopp]/
with the files a local run makes (local_rotations_xyzw.f32, root_positions.f32, skeleton.json, info.json,
animation.glb from ~/kimodo/scripts/export_glb.py), so skintokens' retarget-generated takes it the same way.
QUEUE_URL / QUEUE_TOKEN as for submit.py.
"""
import argparse, importlib.util, json, os, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "worker"))
sys.path.insert(0, os.path.join(ROOT, "laptop"))
from client import Queue
from submit import token

FAMILY, KIND = "kimodo-motion", "motion"
KIMODO = os.path.expanduser("~/kimodo")
OUT = os.path.join(KIMODO, "vector2motion", "out")
EXPORT = os.path.join(KIMODO, "scripts", "export_glb.py")
FILES = ["local_rotations_xyzw.f32", "root_positions.f32", "skeleton.json", "sampling_final_state.f32",
         "posed_joints.f32", "foot_contacts.f32", "embedding.f32", "result.json"]
MODEL_TAGS = {"Kimodo-SOMA-RP-v1.1": "nv11", "Kimodo-SOMA-RP-v1.2": "nv12"}


def slug(text, n=80):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:n].rstrip("-")


def folder_name(label, r):
    extra = [f"seed{r['seed']}" if r["seed"] != 0 else "",
             f"{r['frames']}f" if r["frames"] != 120 else "",
             f"{r['steps']}steps" if r["steps"] != 100 else "",
             MODEL_TAGS.get(r["model"], slug(r["model"])),
             slug(r["constraints_name"], 30) if r.get("constraints_name") else "",
             "nopp" if not r["postprocess"] else ""]
    return "-".join([slug(label)] + [x for x in extra if x])


def write_index():
    spec = importlib.util.spec_from_file_location("v2m_run", os.path.join(KIMODO, "vector2motion", "run.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.write_index()


def save(q, jid, label=None):
    result = json.loads(q.download(jid, "result.json"))
    result["constraints_name"] = (q.job(jid).get("params") or {}).get("constraints_name_local") or ""
    d = os.path.join(OUT, folder_name(label or result["prompt"], result))
    os.makedirs(d, exist_ok=True)
    for name in FILES:
        with open(os.path.join(d, name), "wb") as f:
            f.write(q.download(jid, name))
    if result.get("constraints"):
        json.dump(result["constraints"], open(os.path.join(d, "constraints.json"), "w"))
    subprocess.run([sys.executable, EXPORT, "--motion-dir", d, "--output", os.path.join(d, "animation.glb")],
                   check=True, capture_output=True)
    json.dump({"prompt": result["prompt"], "source": f"kaggle job {jid}", "engine": "nvidia-kimodo",
               "model": result["model"], "frames": result["frames"], "fps": 30, "steps": result["steps"],
               "seed": result["seed"], "noise": result["noise"], "postprocess": result["postprocess"],
               "constrained": result["constrained"], "cfg_weight": result["cfg_weight"],
               "sample_s": result.get("sample_s"), "made": time.strftime("%Y-%m-%d %H:%M")},
              open(os.path.join(d, "info.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    write_index()
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompts", nargs="*")
    ap.add_argument("--frames", type=int, default=120, help="length at 30 fps (default 120 = 4 s)")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0, help="same starting noise as a local run with this seed")
    ap.add_argument("--model", default="Kimodo-SOMA-RP-v1.1", choices=sorted(MODEL_TAGS))
    ap.add_argument("--constraints", help="constraints.json in kimodo's format")
    ap.add_argument("--embedding", help="use this 4096-float embedding instead of encoding a prompt")
    ap.add_argument("--label", help="folder name base (default: the prompt)")
    ap.add_argument("--no-postprocess", action="store_true", help="skip foot-skate/constraint cleanup")
    ap.add_argument("--noise", default="numpy", choices=["numpy", "torch"])
    ap.add_argument("--cfg", type=float, nargs=2, default=[2.0, 2.0], metavar=("TEXT", "CONSTRAINT"))
    ap.add_argument("--heading", type=float, default=0.0, help="first heading angle in radians (0 = facing +Z)")
    ap.add_argument("--priority", type=int, default=0)
    ap.add_argument("--url", default=os.environ.get("QUEUE_URL", "http://127.0.0.1:8787"))
    ap.add_argument("--fetch", nargs="+", metavar="JOB_ID", help="download earlier jobs")
    a = ap.parse_args()
    q = Queue(a.url, token(), "laptop")

    if a.fetch:
        for jid in a.fetch:
            print(f"[saved] {jid} -> {save(q, jid, a.label)}")
        return

    files = {}
    if a.constraints:
        files["constraints.json"] = open(a.constraints, "rb").read()
    if a.embedding:
        files["embedding.f32"] = open(a.embedding, "rb").read()
        if not a.prompts:
            meta = os.path.join(os.path.dirname(a.embedding), "info.json")
            a.prompts = [json.load(open(meta))["prompt"]] if os.path.exists(meta) else ["embedding"]
    if not a.prompts:
        ap.error("give a prompt (or --embedding, or --fetch)")
    if a.embedding and len(a.prompts) > 1:
        ap.error("--embedding takes one prompt (the label)")

    params = {"frames": a.frames, "steps": a.steps, "seed": a.seed, "model": a.model, "noise": a.noise,
              "postprocess": not a.no_postprocess, "cfg_weight": a.cfg, "first_heading_angle": a.heading,
              "constraints_name_local": os.path.splitext(os.path.basename(a.constraints))[0] if a.constraints else ""}
    jobs = []
    for p in a.prompts:
        outputs = [f for f in FILES if f not in files]  # an uploaded embedding.f32 is an input, not an output
        jid = q.submit(KIND, FAMILY, {**params, "prompt": p}, files=files, priority=a.priority, outputs=outputs)
        print(f"[queued] {jid}: {p}", flush=True)
        jobs.append(jid)
    pending = set(jobs)
    while pending:
        for jid in sorted(pending):
            j = q.job(jid)
            if j["state"] == "done":
                d = save(q, jid, a.label)
                m = j.get("metrics") or {}
                print(f"[done] {jid} -> {d}  ({m.get('sample_s')} s sampling on {j.get('worker')})", flush=True)
                pending.discard(jid)
            elif j["state"] in ("failed", "cancelled"):
                err = (j.get("last_error") or "").strip().splitlines()[-1:] or [""]
                print(f"[{j['state']}] {jid}: {err[0][:300]}", file=sys.stderr, flush=True)
                pending.discard(jid)
        time.sleep(2)
    print("view: http://localhost:8095/compare.html   (server: bash ~/kimodo/vector2motion/view.sh)")


if __name__ == "__main__":
    main()
