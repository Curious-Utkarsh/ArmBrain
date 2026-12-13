"""ArmBrain fk_net (v0.6, Day 7) — an MLP learns the arm's forward kinematics from data, then runs BACKWARDS for IK.

Day 6 did this with one Python object per number (13 s for 62 knobs). Here the same MLP is written with NumPy matrices,
so a whole batch goes through each layer as one `@` (Day 3), and backprop is Day 6's rule in matrix form:

    forward  (one layer):  Z = A_in @ W + b          A_out = tanh(Z)
    backward (one layer):  dZ = dA_out * (1 − A_out²)                  local slope of tanh, elementwise
                           dW = A_in.T @ dZ / N    db = dZ.mean(0)       "activity in × blame back", averaged over the batch
                           dA_in = dZ @ W.T                             blame passed one layer further back

`check_against_grad()` proves these matrix formulas give the same numbers as Day 6's `grad.Value` engine.

Inverse kinematics (IK) = "which joint angles put the tip HERE?". Once the net is trained, we FREEZE its weights and do
gradient descent on its INPUT θ instead: loss = |net(θ) − target|², and backprop runs one step further, into θ.
The same trick (optimise the input of a trained, differentiable model) reappears in adversarial examples, style transfer
and model-predictive control.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kinematics import LENGTHS, LIMITS, tip

SCALE = 10.0                                   # targets in decimetres (≈ 1): Day 2's "keep numbers near 1"


def make_fk_data(n: int, seed: int = 0, lengths=LENGTHS, limits=LIMITS):
    """n random poses inside the joint limits → (θ (n, 2) radians, tip (n, 2) metres), from the TRUE formula (our 'robot')."""
    rng = np.random.default_rng(seed)
    th = rng.uniform(limits[:, 0], limits[:, 1], size=(n, len(limits)))
    return th, tip(th, lengths)


@dataclass
class FKNet:
    """MLP 2 → H tanh → H tanh → 2. Inputs: joint angles (radians, divided by 2 so they sit in about ±1.3)."""
    hidden: int = 64
    seed: int = 0
    params: dict = field(default_factory=dict)

    def __post_init__(self):
        rng, H = np.random.default_rng(self.seed), self.hidden
        # weights ~ N(0, 1/fan_in): keeps tanh out of its flat ends at the start (Day 10 explains why)
        self.params = {"W1": rng.normal(0, 1 / np.sqrt(2), (2, H)), "b1": np.zeros(H),
                       "W2": rng.normal(0, 1 / np.sqrt(H), (H, H)), "b2": np.zeros(H),
                       "W3": rng.normal(0, 1 / np.sqrt(H), (H, 2)), "b3": np.zeros(2)}

    def n_params(self) -> int:
        return sum(v.size for v in self.params.values())

    def forward(self, th):
        """θ (N, 2) → tip in decimetres (N, 2). Keeps every layer's output for the backward pass."""
        P = self.params
        x = np.asarray(th, dtype=float) / 2.0
        a1 = np.tanh(x @ P["W1"] + P["b1"])
        a2 = np.tanh(a1 @ P["W2"] + P["b2"])
        out = a2 @ P["W3"] + P["b3"]                          # last layer linear: a position can be any number
        self._cache = (x, a1, a2)
        return out

    def backward(self, dout):
        """dout = ∂loss/∂out (N, 2) → gradients for every weight AND for the input θ."""
        P, (x, a1, a2), N = self.params, self._cache, len(dout)
        g = {"W3": a2.T @ dout / N, "b3": dout.mean(0)}
        dz2 = (dout @ P["W3"].T) * (1 - a2 ** 2)
        g["W2"], g["b2"] = a1.T @ dz2 / N, dz2.mean(0)
        dz1 = (dz2 @ P["W2"].T) * (1 - a1 ** 2)
        g["W1"], g["b1"] = x.T @ dz1 / N, dz1.mean(0)
        dth = (dz1 @ P["W1"].T) / 2.0 / N                     # one step further: into the input (÷2 from the input scaling)
        return g, dth

    def fit(self, th, xy, steps: int = 4000, lr: float = 0.1, momentum: float = 0.9, batch: int = 256, seed: int = 0, log=None):
        """Mini-batch gradient descent with momentum on MSE (in decimetres²). Returns the loss history."""
        rng, y, hist = np.random.default_rng(seed), xy * SCALE, []
        vel = {k: np.zeros_like(v) for k, v in self.params.items()}
        for t in range(steps):
            idx = rng.integers(0, len(th), size=min(batch, len(th)))
            out = self.forward(th[idx])
            err = out - y[idx]
            loss = float((err ** 2).mean())
            grads, _ = self.backward(2 * err / err.shape[1])     # ∂mean((out−y)²)/∂out, ×N inside backward's /N
            for k in self.params:                            # momentum = a rolling average of gradients (Day 9 explains)
                vel[k] = momentum * vel[k] - lr * grads[k]
                self.params[k] += vel[k]
            hist.append(loss)
            if log and (t in log):
                print(f"    step {t:5d}   batch loss {loss:.5f}")
        return hist

    def predict(self, th):
        """Tip in metres."""
        return self.forward(np.atleast_2d(th)) / SCALE

    def ik(self, target, th0, steps: int = 300, lr: float = 0.05, limits=LIMITS):
        """Gradient descent on θ so that net(θ) hits `target` (metres). Weights stay frozen. Returns θ and the path."""
        th = np.array(th0, dtype=float).reshape(1, 2)
        y, path = np.asarray(target, dtype=float).reshape(1, 2) * SCALE, [th[0].copy()]
        for _ in range(steps):
            err = self.forward(th) - y
            _, dth = self.backward(2 * err)
            th = np.clip(th - lr * dth, limits[:, 0], limits[:, 1])   # respect the joint limits
            path.append(th[0].copy())
        return th[0], np.array(path)


def ik_analytic(target, lengths=LENGTHS, elbow: int = -1):
    """The textbook 2-link IK (law of cosines), as the reference answer. elbow = −1 or +1 picks the solution."""
    x, y = target
    L1, L2 = lengths
    c2 = (x * x + y * y - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    t2 = elbow * np.arccos(np.clip(c2, -1, 1))
    t1 = np.arctan2(y, x) - np.arctan2(L2 * np.sin(t2), L1 + L2 * np.cos(t2))
    return np.array([t1, t2])


def check_against_grad(seed: int = 0) -> float:
    """Max |difference| between fk_net's matrix backprop and Day 6's Value engine, on a 3-pose batch of a tiny net."""
    from .grad import Value
    net = FKNet(hidden=3, seed=seed)
    th = np.random.default_rng(seed).uniform(-1, 1, (3, 2))
    y = np.random.default_rng(seed + 1).uniform(-1, 1, (3, 2))
    out = net.forward(th)
    g, _ = net.backward(2 * (out - y) / 2)
    V = {k: np.vectorize(Value)(v) if v.ndim else Value(float(v)) for k, v in net.params.items()}
    loss = Value(0.0)
    for i in range(3):                                        # the same network, one Value per number
        x = [Value(float(v) / 2) for v in th[i]]
        a1 = [(sum((x[j] * V["W1"][j, h] for j in range(2)), V["b1"][h])).tanh() for h in range(3)]
        a2 = [(sum((a1[j] * V["W2"][j, h] for j in range(3)), V["b2"][h])).tanh() for h in range(3)]
        o = [sum((a2[j] * V["W3"][j, c] for j in range(3)), V["b3"][c]) for c in range(2)]
        loss = loss + sum(((o[c] - float(y[i, c])) ** 2 for c in range(2)), Value(0.0))
    loss = loss / 6
    loss.backward()
    return max(float(np.abs(np.vectorize(lambda v: v.grad)(V[k]) - g[k]).max()) for k in g)


if __name__ == "__main__":
    print(f"matrix backprop vs grad.Value: max difference {check_against_grad():.2e}")
    th, xy = make_fk_data(2000)
    net = FKNet()
    net.fit(th, xy, log={0, 1000, 3999})
    tt, txy = make_fk_data(500, seed=1)
    err = np.linalg.norm(net.predict(tt) - txy, axis=1) * 1000
    print(f"{net.n_params()} knobs · test tip error: mean {err.mean():.1f} mm, worst {err.max():.1f} mm")
