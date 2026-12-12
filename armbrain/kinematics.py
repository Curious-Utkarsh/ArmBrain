"""ArmBrain kinematics (v0.2, Day 3) — forward kinematics of a planar arm, with NumPy matrices.

A planar arm with n links: joint i turns link i by angle θᵢ RELATIVE to the previous link.
So link i points at the absolute angle φᵢ = θ₁ + … + θᵢ (a cumulative sum), and

    joint₀ = (0, 0)                          (the shoulder, fixed to the table)
    jointᵢ = jointᵢ₋₁ + R(φᵢ) @ [Lᵢ, 0]       (rotate a link of length Lᵢ, add it on)

R(φ) is the 2-D rotation matrix. `fk_planar` does this for ANY batch of joint settings at once
(shape (..., n) in, (..., n+1, 2) out), which is how a learned policy or a workspace plot uses it.
Day 27 replaces this with the real SO-101 / OpenArm 3-D chain (same idea, 4×4 matrices).
"""
from __future__ import annotations

import numpy as np


def rot2(phi):
    """2-D rotation matrix R(φ) = [[cos φ, −sin φ], [sin φ, cos φ]]. Works for one angle or an array of them.

    One angle → shape (2, 2).  Angles of shape (...) → shape (..., 2, 2): one matrix per angle.
    """
    c, s = np.cos(phi), np.sin(phi)
    return np.stack([np.stack([c, -s], axis=-1), np.stack([s, c], axis=-1)], axis=-2)


def fk_planar(thetas, lengths):
    """Positions of every joint (shoulder … tip) for joint angles `thetas` (radians).

    thetas : shape (n,) for one arm pose, or (B, n) for a batch of B poses
    lengths: shape (n,) link lengths in metres
    returns: shape (n+1, 2) or (B, n+1, 2); the last point is the tip (end effector).
    """
    thetas, lengths = np.asarray(thetas, dtype=float), np.asarray(lengths, dtype=float)
    phi = np.cumsum(thetas, axis=-1)                          # absolute angle of each link, (..., n)
    links = rot2(phi) @ np.array([1.0, 0.0])                  # unit vector along each link, (..., n, 2)
    links = links * lengths[:, None]                          # broadcasting: scale link i by Lᵢ
    joints = np.cumsum(links, axis=-2)                        # add the links up, tip to tip
    zero = np.zeros(joints.shape[:-2] + (1, 2))
    return np.concatenate([zero, joints], axis=-2)            # prepend the shoulder at (0, 0)


def tip(thetas, lengths):
    """Just the end-effector (x, y): shape (2,) or (B, 2)."""
    return fk_planar(thetas, lengths)[..., -1, :]


def workspace(lengths, limits, n: int = 20000, seed: int = 0):
    """Sample n random poses inside the joint limits and return their tips, shape (n, 2).

    limits: shape (n_joints, 2) of (low, high) in radians. One call, no Python loop over poses.
    """
    rng = np.random.default_rng(seed)
    lim = np.asarray(limits, dtype=float)
    thetas = rng.uniform(lim[:, 0], lim[:, 1], size=(n, len(lim)))   # broadcasting the limits over n rows
    return tip(thetas, lengths)


# An SO-101-sized 2-link arm seen from the side (shoulder pitch + elbow). Made-up round numbers;
# Day 27 uses the real link lengths from the robot's URDF.
LENGTHS = np.array([0.12, 0.14])                               # metres: upper arm, forearm
LIMITS = np.radians([[-90.0, 90.0], [-150.0, 150.0]])          # joint limits (radians)


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    for deg in [(0, 0), (90, 0), (90, -90), (45, 45)]:
        p = tip(np.radians(deg), LENGTHS)
        print(f"θ = {str(deg):>10} deg → tip = ({p[0]:+.4f}, {p[1]:+.4f}) m")
    pts = workspace(LENGTHS, LIMITS)
    r = np.linalg.norm(pts, axis=1)
    print(f"workspace: {len(pts)} random poses in one call; reach {r.min():.3f} … {r.max():.3f} m "
          f"(theory {abs(LENGTHS[0] - LENGTHS[1]):.2f} … {LENGTHS.sum():.2f})")
