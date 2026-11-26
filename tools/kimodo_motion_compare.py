#!/usr/bin/env python3
"""Compare two somaskel30 motion folders (kimodo.cpp vector2motion output or laptop/kimodo_motion.py output).

  python3 tools/kimodo_motion_compare.py ~/kimodo/vector2motion/out/<local clip> ~/kimodo/vector2motion/out/<nv clip>

Prints, for A vs B:
  - sampling_final_state.f32 difference (the normalised model state before decoding; both write it): only
    meaningful when both started from the same noise and embedding and B had no post-processing
  - joint positions from forward kinematics with each folder's own skeleton.json: mean / max distance,
    worst joint and frame
  - per clip: hand heights over time and hand speed in the first frames (the "hands start in the wrong place"
    check), so a constrained clip can be judged without opening Blender
"""
import json, os, sys
import numpy as np


def quat_to_mat(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def load(d):
    sk = json.load(open(os.path.join(d, "skeleton.json")))
    T, J = sk["frames"], len(sk["names"])
    q = np.fromfile(os.path.join(d, "local_rotations_xyzw.f32"), "<f4").reshape(T, J, 4).astype(np.float64)
    root = np.fromfile(os.path.join(d, "root_positions.f32"), "<f4").reshape(T, 3).astype(np.float64)
    off, par = np.array(sk["offsets"], np.float64), sk["parents"]
    R = quat_to_mat(q)
    G = np.zeros_like(R)
    P = np.zeros((T, J, 3))
    for j in range(J):
        if par[j] < 0:
            G[:, j], P[:, j] = R[:, j], root
        else:
            G[:, j] = G[:, par[j]] @ R[:, j]
            P[:, j] = P[:, par[j]] + np.einsum("tij,j->ti", G[:, par[j]], off[j])
    state = os.path.join(d, "sampling_final_state.f32")
    st = np.fromfile(state, "<f4").reshape(T, -1) if os.path.exists(state) else None
    return sk["names"], P, st


def describe(name, names, P):
    T = len(P)
    L, R, H = names.index("LeftHand"), names.index("RightHand"), names.index("Head")
    v = np.linalg.norm(np.diff(P[:, [L, R]], axis=0), axis=2) * 30
    print(f"  {name}: {T} frames, hips {P[:, 0, 1].mean():.2f} m, head {P[:, H, 1].mean():.2f} m")
    print(f"    hand height  L {P[:, L, 1].min():.2f}-{P[:, L, 1].max():.2f} m, "
          f"R {P[:, R, 1].min():.2f}-{P[:, R, 1].max():.2f} m (frame 0: L {P[0, L, 1]:.2f}, R {P[0, R, 1]:.2f})")
    print(f"    hand speed   first 3 frames max {v[:3].max():.2f} m/s, median after {np.median(v[3:]):.2f} m/s")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    a, b = sys.argv[1:]
    na, Pa, sa = load(a)
    nb, Pb, sb = load(b)
    print(f"A {a}\nB {b}")
    if na != nb:
        sys.exit(f"different joint lists:\n{na}\n{nb}")
    if len(Pa) != len(Pb):
        print(f"different lengths ({len(Pa)} vs {len(Pb)} frames): comparing the first {min(len(Pa), len(Pb))}")
    T = min(len(Pa), len(Pb))
    if sa is not None and sb is not None and sa.shape[1] == sb.shape[1]:
        da = sa[:T] - sb[:T]
        print(f"model state: max |A-B| {np.abs(da).max():.4g}, relative L2 {np.linalg.norm(da) / np.linalg.norm(sa[:T]):.4g}")
    d = np.linalg.norm(Pa[:T] - Pb[:T], axis=2) * 100
    t, j = np.unravel_index(d.argmax(), d.shape)
    print(f"joint positions: mean {d.mean():.2f} cm, max {d.max():.2f} cm ({na[j]}, frame {t})")
    describe("A", na, Pa)
    describe("B", nb, Pb)


if __name__ == "__main__":
    main()
