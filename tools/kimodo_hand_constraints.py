#!/usr/bin/env python3
"""Write a kimodo constraints.json that puts hands at given points at given frames.

kimodo's hand constraints carry a whole pose (axis-angle rotations for every joint + hips position); the hand
position the model is held to comes from that pose by forward kinematics. This takes the pose of one frame of
an existing somaskel30 motion folder, bends that arm (Arm + ForeArm, small IK) until the hand joint sits on
the target, and writes the result for each frame you list.

  python3 tools/kimodo_hand_constraints.py --pose-from ~/kimodo/vector2motion/out/<clip> --pose-frame 110 \
      --right-hand 0.15,0.75,0.35@0,45 --left-hand -0.15,0.75,0.30@0 -o desk_hands.json

Coordinates are kimodo's: metres, Y up, the hips start at X/Z = (0, 0) and the body faces +Z at frame 0.
"x,y,z@f1,f2" = that hand at that point at frames f1, f2. Without "@" it applies to --frames (default 0).
The hips position (and so sitting height) comes from the pose frame; the model also holds the hips there.
Prints how close each hand got. Take poses from an NVIDIA-generated folder (…-nv11) when you can; kimodo.cpp
folders use the same convention once the parity check has passed.
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kimodo_motion_compare import quat_to_mat  # noqa: E402

CHAIN = {"left": ("LeftArm", "LeftForeArm", "LeftHand"), "right": ("RightArm", "RightForeArm", "RightHand")}


def aa_to_mat(v):
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def mat_to_aa(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = np.arccos(c)
    if a < 1e-8:
        return np.zeros(3)
    if np.pi - a < 1e-4:  # near 180 degrees: axis from the symmetric part
        w, V = np.linalg.eigh((R + R.T) / 2)
        return V[:, np.argmax(w)] * a
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(a))
    return v * a


def fk(R, root, off, par):
    G, P = [None] * len(par), np.zeros((len(par), 3))
    for j, p in enumerate(par):
        if p < 0:
            G[j], P[j] = R[j], root
        else:
            G[j] = G[p] @ R[j]
            P[j] = P[p] + G[p] @ off[j]
    return P


def solve(R, root, off, par, names, side, target, iters=200):
    """Damped Gauss-Newton on axis-angle deltas of Arm and ForeArm (6 numbers)."""
    a, f, h = (names.index(n) for n in CHAIN[side])
    base = R.copy()
    x = np.zeros(6)

    def pose(x):
        Q = base.copy()
        Q[a], Q[f] = base[a] @ aa_to_mat(x[:3]), base[f] @ aa_to_mat(x[3:])
        return Q

    def resid(x):
        return np.concatenate([fk(pose(x), root, off, par)[h] - target, 0.02 * x])  # small pull to the source

    for _ in range(iters):
        r = resid(x)
        J = np.stack([(resid(x + e) - r) / 1e-5 for e in np.eye(6) * 1e-5], 1)
        dx = np.linalg.solve(J.T @ J + 1e-4 * np.eye(6), -J.T @ r)
        x = x + dx
        if np.linalg.norm(dx) < 1e-7:
            break
    Q = pose(x)
    return Q, np.linalg.norm(fk(Q, root, off, par)[h] - target)


def parse_target(s, default_frames):
    pt, _, fr = s.partition("@")
    xyz = np.array([float(v) for v in pt.split(",")])
    if xyz.shape != (3,):
        raise SystemExit(f"bad point {pt!r}: want x,y,z")
    frames = [int(v) for v in fr.split(",")] if fr else default_frames
    return xyz, frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pose-from", required=True, help="somaskel30 motion folder")
    ap.add_argument("--pose-frame", type=int, default=0)
    ap.add_argument("--left-hand", action="append", default=[], metavar="X,Y,Z[@F,...]")
    ap.add_argument("--right-hand", action="append", default=[], metavar="X,Y,Z[@F,...]")
    ap.add_argument("--frames", default="0", help="frames for targets without @ (default 0)")
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args()

    sk = json.load(open(os.path.join(a.pose_from, "skeleton.json")))
    names, par, off = sk["names"], sk["parents"], np.array(sk["offsets"], np.float64)
    T, J = sk["frames"], len(names)
    q = np.fromfile(os.path.join(a.pose_from, "local_rotations_xyzw.f32"), "<f4").reshape(T, J, 4)
    roots = np.fromfile(os.path.join(a.pose_from, "root_positions.f32"), "<f4").reshape(T, 3).astype(np.float64)
    R0, root = quat_to_mat(q[a.pose_frame].astype(np.float64)), roots[a.pose_frame]
    defaults = [int(v) for v in a.frames.split(",")]

    # one pose per frame: start from the source pose, bend each hand that has a target at that frame
    per_frame = {}
    for side, items in (("left", a.left_hand), ("right", a.right_hand)):
        for s in items:
            xyz, frames = parse_target(s, defaults)
            for fr in frames:
                per_frame.setdefault(fr, {})[side] = xyz
    if not per_frame:
        sys.exit("give at least one --left-hand or --right-hand")

    out = []
    for side in ("left", "right"):
        frames = sorted(fr for fr, t in per_frame.items() if side in t)
        if not frames:
            continue
        rots, rps = [], []
        for fr in frames:
            R = R0.copy()
            for s2, xyz in sorted(per_frame[fr].items()):
                R, err = solve(R, root, off, par, names, s2, xyz)
                if s2 == side:
                    print(f"frame {fr:4d} {side:5s} hand -> {np.round(xyz, 3)}: off by {err * 100:.1f} cm")
            rots.append([mat_to_aa(R[j]).tolist() for j in range(J)])
            rps.append(root.tolist())
        out.append({"type": f"{side}-hand", "frame_indices": frames, "local_joints_rot": rots,
                    "root_positions": rps})
    json.dump(out, open(a.output, "w"))
    print(f"wrote {a.output}: {len(out)} constraint set(s), hips at {np.round(root, 3)} from frame {a.pose_frame}")


if __name__ == "__main__":
    main()
