"""kimodo-motion handler + laptop/kimodo_motion.py against a real queue, with stand-ins for both GPU processes
(no torch, no kimodo, no GPU). Run: python3 tests/test_kimodo_motion.py

The stand-in encoder speaks kmd-encode-serve's binary protocol; the stand-in motion server speaks
motion_serve.py's JSON-line protocol and writes a valid 30-joint motion (identity rotations, rising root).
Covers: prompt -> encoder -> motion -> outputs; embedding.f32 upload skips the encoder; constraints are
passed through; a motion error fails the job with its message; the laptop side saves the folder, runs
~/kimodo/scripts/export_glb.py on it and gets a GLB.
"""
import json, os, struct, subprocess, sys, tempfile, textwrap, threading, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["QUEUE_QUIET"] = "1"
sys.path[:0] = [os.path.join(ROOT, "laptop"), os.path.join(ROOT, "worker")]
import queue_server
from client import Queue

TOKEN = "k" * 32
HANDLER = "kimodo-motion=handlers.kimodo_motion:KimodoMotion"

FAKE_ENCODER = textwrap.dedent("""\
    #!/usr/bin/env python3
    import struct, sys
    sys.stderr.write("ready backend=CPU\\n"); sys.stderr.flush()
    while True:
        head = sys.stdin.buffer.read(4)
        if len(head) < 4: break
        n, = struct.unpack("<I", head)
        if n == 0: break
        text = sys.stdin.buffer.read(n)
        sys.stdout.buffer.write(struct.pack("<I", 0) + struct.pack("<4096f", *([len(text) / 100.0] * 4096)))
        sys.stdout.flush()
    """)

FAKE_MOTION = textwrap.dedent("""\
    import json, os, struct, sys
    out = os.fdopen(os.dup(1), "w", buffering=1); os.dup2(2, 1)
    out.write(json.dumps({"ready": True, "device": "cpu"}) + "\\n")
    names = ["Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "Jaw", "LeftEye", "RightEye",
             "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "LeftHandThumbEnd", "LeftHandMiddleEnd",
             "RightShoulder", "RightArm", "RightForeArm", "RightHand", "RightHandThumbEnd", "RightHandMiddleEnd",
             "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase", "RightLeg", "RightShin", "RightFoot", "RightToeBase"]
    parents = [-1,0,1,2,3,4,5,6,6,6,3,10,11,12,13,13,3,16,17,18,19,19,0,22,23,24,0,26,27,28]
    for line in sys.stdin:
        r = json.loads(line)
        if r["prompt"] == "explode":
            out.write(json.dumps({"ok": False, "error": "ValueError: boom"}) + "\\n"); continue
        T, d = r["frames"], r["out_dir"]; os.makedirs(d)
        w = lambda n, vals: open(os.path.join(d, n), "wb").write(struct.pack(f"<{len(vals)}f", *vals))
        w("local_rotations_xyzw.f32", [0, 0, 0, 1] * (T * 30))
        w("root_positions.f32", sum([[0, 0.9 + t / 1000, 0] for t in range(T)], []))
        w("posed_joints.f32", [0] * (T * 90)); w("foot_contacts.f32", [1] * (T * 4))
        w("sampling_final_state.f32", [0] * (T * 369))
        emb = struct.unpack("<4096f", open(r["embedding"], "rb").read())
        cons = json.load(open(r["constraints"])) if r["constraints"] else []
        json.dump({"key": "soma30", "frames": T, "fps": 30, "names": names, "parents": parents,
                   "offsets": [[0, 0.1, 0]] * 30}, open(os.path.join(d, "skeleton.json"), "w"))
        out.write(json.dumps({"ok": True, "metrics": {"sample_s": 0.01, "constraint_sets": len(cons),
                                                       "emb0": emb[0], "seed_seen": r["seed"]}}) + "\\n")
    """)


class KimodoMotionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.httpd = queue_server.serve(self.tmp, TOKEN, 0, reap_every=0.3)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.lap = Queue(self.url, TOKEN, "laptop")
        enc = os.path.join(self.tmp, "fake-encode-serve")
        open(enc, "w").write(FAKE_ENCODER); os.chmod(enc, 0o755)
        mot = os.path.join(self.tmp, "fake_motion_serve.py")
        open(mot, "w").write(FAKE_MOTION)
        self.opts = ["--opt", f"bin={enc}", "--opt", "text_model=none", "--opt", "allow_cpu=1",
                     "--opt", f"motion_python={sys.executable}", "--opt", f"motion_serve={mot}"]

    def tearDown(self):
        self.httpd.stop_reaper.set(); self.httpd.shutdown(); self.httpd.server_close()

    def worker(self):
        env = {**os.environ, "QUEUE_URL": self.url, "QUEUE_TOKEN": TOKEN, "CUDA_VISIBLE_DEVICES": ""}
        return subprocess.run([sys.executable, os.path.join(ROOT, "worker/runtime.py"), "--device", "cpu",
                               "--heartbeat", "0.5", "--poll", "0.2", "--name", "km0", "--handler", HANDLER,
                               *self.opts, "--once"], env=env, capture_output=True, text=True, timeout=60)

    def test_prompt_and_constraints(self):
        cons = [{"type": "root2d", "frame_indices": [0], "smooth_root_2d": [[0, 0]]}]
        jid = self.lap.submit("motion", "kimodo-motion", {"prompt": "abcd", "frames": 12, "seed": 3,
                                                           "constraints": cons})
        p = self.worker()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        j = self.lap.job(jid)
        self.assertEqual(j["state"], "done", j.get("last_error"))
        self.assertEqual((j["metrics"]["constraint_sets"], j["metrics"]["seed_seen"]), (1, 3))
        self.assertAlmostEqual(j["metrics"]["emb0"], 0.04, places=5)  # the encoder saw the 4-byte prompt
        r = json.loads(self.lap.download(jid, "result.json"))
        self.assertEqual((r["frames"], r["constrained"], r["model"]), (12, True, "Kimodo-SOMA-RP-v1.1"))
        self.assertEqual(len(self.lap.download(jid, "local_rotations_xyzw.f32")), 12 * 30 * 4 * 4)
        self.assertEqual(len(self.lap.download(jid, "embedding.f32")), 4096 * 4)

        import kimodo_motion
        kimodo_motion.OUT = os.path.join(self.tmp, "out")
        os.makedirs(kimodo_motion.OUT)
        kimodo_motion.write_index = lambda: None  # the real one scans vector2motion/out
        d = kimodo_motion.save(self.lap, jid)
        self.assertTrue(d.endswith("abcd-seed3-12f-nv11"), d)
        info = json.load(open(os.path.join(d, "info.json")))
        self.assertEqual((info["engine"], info["frames"], info["constrained"]), ("nvidia-kimodo", 12, True))
        glb = open(os.path.join(d, "animation.glb"), "rb").read()
        self.assertEqual(glb[:4], b"glTF")
        self.assertTrue(os.path.exists(os.path.join(d, "constraints.json")))

    def test_uploaded_embedding_skips_encoder(self):
        emb = struct.pack("<4096f", *([0.5] * 4096))
        import kimodo_motion
        outputs = [f for f in kimodo_motion.FILES if f != "embedding.f32"]  # as the laptop script submits it
        jid = self.lap.submit("motion", "kimodo-motion", {"prompt": "x", "frames": 5},
                              files={"embedding.f32": emb}, outputs=outputs)
        p = self.worker()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        j = self.lap.job(jid)
        self.assertEqual((j["state"], j["metrics"]["emb0"], j["metrics"]["encode_s"]), ("done", 0.5, 0.0))
        self.assertEqual(self.lap.download(jid, "embedding.f32"), emb)

    def test_motion_error_fails_job(self):
        jid = self.lap.submit("motion", "kimodo-motion", {"prompt": "explode", "frames": 5})
        p = self.worker()
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("boom", self.lap.job(jid)["last_error"])


if __name__ == "__main__":
    unittest.main()
