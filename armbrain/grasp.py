"""ArmBrain grasp (v0.3 Day 4 → v0.4 Day 5) — "what is the gripper holding?" from motor current and finger opening.

Classes: 0 = empty (fingers closed on nothing), 1 = small object, 2 = large object.
Features: gripper motor current (A) and finger opening (mm), both read from the servo every control tick.

Model: softmax regression (multinomial logistic regression), written in NumPy:
    scores z = X_scaled @ W + b          (one score per class)
    p = softmax(z)                        (scores → probabilities that add up to 1)
    loss = cross-entropy = −mean log p[true class]
    gradient: dz = (p − onehot) / N  →  dW = X_scaledᵀ @ dz,  db = sum of dz
Inputs are standardised with the TRAINING mean/std (Day 2), stored in the detector.
Day 5 (grasp v1): `compare_baselines` races it against scikit-learn's classical classifiers on a
proper train / validation / test split.
"""
from __future__ import annotations

import numpy as np

CLASSES = ("empty", "small", "large")


def make_grasp_log(n_per_class: int = 200, seed: int = 0):
    """A synthetic SO-101-style gripper log. Made-up but physically shaped numbers.

    An EMPTY gripper also ends in a stall (the fingers press on each other), so its current is not zero:
    that is why current alone is ambiguous and the finger opening is needed.
    Returns X (N, 2) = [current_A, opening_mm] and y (N,) in {0, 1, 2}.
    """
    rng = np.random.default_rng(seed)
    spec = {  # class: (current mean, current std, opening mean, opening std)
        0: (0.35, 0.12, 2.0, 1.5),
        1: (0.60, 0.12, 18.0, 4.0),
        2: (0.65, 0.12, 45.0, 6.0),
    }
    X, y = [], []
    for c, (cm, cs, om, os_) in spec.items():
        cur = rng.normal(cm, cs, n_per_class)
        opening = np.clip(rng.normal(om, os_, n_per_class), 0.0, None)
        X.append(np.stack([cur, opening], axis=1))
        y.append(np.full(n_per_class, c))
    X, y = np.concatenate(X), np.concatenate(y)
    order = rng.permutation(len(y))                     # shuffle so classes are mixed
    return X[order], y[order]


def softmax(z):
    """Row-wise softmax. Subtracting the row max first changes nothing mathematically but avoids overflow."""
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class GraspDetector:
    """Softmax regression with stored normalisation stats. fit → predict_proba → predict."""

    def __init__(self, n_classes: int = 3):
        self.k = n_classes

    def fit(self, X, y, lr: float = 0.5, steps: int = 300):
        X, y = np.asarray(X, float), np.asarray(y)
        self.mean, self.std = X.mean(axis=0), X.std(axis=0)          # stored with the model (Day 2 rule)
        Xs = (X - self.mean) / self.std
        n, d = Xs.shape
        self.W, self.b = np.zeros((d, self.k)), np.zeros(self.k)
        onehot = np.eye(self.k)[y]                                  # (N, K): row i has a 1 at the true class
        self.history = []
        for _ in range(steps):
            p = softmax(Xs @ self.W + self.b)                       # forward
            self.history.append(-np.mean(np.log(p[np.arange(n), y] + 1e-12)))
            dz = (p - onehot) / n                                   # backward: the famous (p − y)
            self.W -= lr * Xs.T @ dz
            self.b -= lr * dz.sum(axis=0)
        return self

    def predict_proba(self, X):
        Xs = (np.asarray(X, float) - self.mean) / self.std          # SAME stats as training
        return softmax(Xs @ self.W + self.b)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=-1)


def split(X, y, val: float = 0.2, test: float = 0.2, seed: int = 0):
    """Shuffle once, then cut into train / validation / test (60 / 20 / 20 by default)."""
    idx = np.random.default_rng(seed).permutation(len(y))
    n_te, n_va = int(len(y) * test), int(len(y) * val)
    te, va, tr = idx[:n_te], idx[n_te:n_te + n_va], idx[n_te + n_va:]
    return X[tr], y[tr], X[va], y[va], X[te], y[te]


def compare_baselines(X, y, seed: int = 0):
    """grasp v1: our softmax regression vs scikit-learn baselines. Returns {name: (val_acc, test_acc)}.

    Models are chosen on VALIDATION accuracy; the test set is looked at once, at the end.
    Scale-sensitive models (logistic regression, k-NN) get a StandardScaler in a Pipeline, which stores the
    training mean/std exactly like GraspDetector does.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    Xtr, ytr, Xva, yva, Xte, yte = split(X, y, seed=seed)
    models = {
        "ArmBrain GraspDetector": GraspDetector(),
        "sklearn LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression()),
        "k-NN (k = 5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "decision tree (depth 3)": DecisionTreeClassifier(max_depth=3, random_state=seed),
        "random forest (100 trees)": RandomForestClassifier(n_estimators=100, random_state=seed),
    }
    out = {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        out[name] = (float(np.mean(m.predict(Xva) == yva)), float(np.mean(m.predict(Xte) == yte)))
    return out


if __name__ == "__main__":
    X, y = make_grasp_log()
    det = GraspDetector().fit(X[:450], y[:450])
    acc = (det.predict(X[450:]) == y[450:]).mean()
    print(f"grasp v0: softmax regression on {450} logged grasps, loss {det.history[0]:.3f} → {det.history[-1]:.3f}")
    print(f"accuracy on {len(y) - 450} grasps it never saw: {acc:.1%}")
    for reading in ([0.30, 1.0], [0.62, 20.0], [0.70, 44.0]):
        p = det.predict_proba([reading])[0]
        print(f"  current {reading[0]:.2f} A, opening {reading[1]:4.1f} mm → " +
              "  ".join(f"{c} {q:.2f}" for c, q in zip(CLASSES, p)) + f"   → {CLASSES[p.argmax()]}")
    try:                                    # Day 5 part: needs scikit-learn
        import sklearn  # noqa: F401
    except ImportError:
        print("grasp v1: install scikit-learn (Day 5) to race the baselines")
    else:
        print("grasp v1: our detector vs the classical baselines (validation / test)")
        for name, (va, te) in compare_baselines(X, y).items():
            print(f"  {name:28s} {va:6.1%}   {te:6.1%}")
