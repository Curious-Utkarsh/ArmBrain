# ArmBrain — a robot arm's brain, built from scratch in 40 days

Kumar Utkarsh's learning project. One Python package that grows every day of a 40-day AI + robotics fast track, from a one-number gradient-descent calibrator (Day 1) to a language-commanded SO-101 arm running a learned policy (Day 36), later ported to an OpenArm.

The rule: no black boxes. Every piece is first written from scratch (pure Python, then NumPy), checked against a slower version that is obviously right, and only then swapped for a library (PyTorch from Day 8, tested to give the same numbers).

## How the pieces fit (README v0.1, Day 7)
```
sensors ──► calib.py (motor model) ──► kinematics.py (θ → tip, exact) ──► fk_net.py (θ → tip, learned; tip → θ by IK)
                                        grasp.py (current + opening → empty / small / large)
engine:  grad.py (autograd, the reference)  ──►  nn.py (MLP)  ──►  nn_torch.py (PyTorch, Day 8), tested against both
```

| Version | Day | Module | What it does | Status |
|---|---|---|---|---|
| v0.0 | 1 | `armbrain/calib.py` | learns a motor's PWM→speed gain from logged data by gradient descent | ✅ |
| v0.1 | 2 | `calib.py` v1 | `fit_gain_offset`: gain + offset → dead-band, with feature scaling (24 steps) | ✅ |
| v0.2 | 3 | `armbrain/kinematics.py` | planar n-link forward kinematics with rotation matrices, batched (`fk_planar`, `tip`, `workspace`) | ✅ |
| v0.3 | 4 | `armbrain/grasp.py` | empty / small / large object from gripper current + opening: softmax regression with stored mean/std (`make_grasp_log`, `GraspDetector`) | ✅ |
| v0.4 | 5 | `grasp.py` v1 | `split` (60/20/20 train/val/test) + `compare_baselines`: our detector vs sklearn LogisticRegression, k-NN, tree, random forest | ✅ |
| v0.5 | 6 | `armbrain/grad.py` + `armbrain/nn.py` | own autograd engine (`Value`, topological backward, `+=` rule, `numeric_grad`) + Neuron / Layer / MLP / `mse` on top of it | ✅ |
| v0.6 | 7 | `armbrain/fk_net.py` | NumPy MLP 2→64→64→2 with hand-written matrix backprop (identical to `grad.py` up to rounding, < 1e-15) learns the arm's FK from 2,000 poses (1.4 mm test error); `ik()` = gradient descent on the input θ (1.6 mm on the real arm); `ik_analytic` reference | ✅ |
| v0.7 | 8 | `armbrain/nn_torch.py` (= nn v1) + `tests/test_nn_torch.py` | PyTorch versions: `mlp`, `from_value_mlp`, `FKNetTorch`, `train_fk` (5-line loop), `ik_torch` (autograd on θ); test proves PyTorch == `grad.py`/`nn.py` and == `fk_net`'s hand backprop (< 1e-12) | ✅ |
| … | … | see the curriculum | ⏳ |

## Install and run
Python 3.11+.
```bash
git clone https://github.com/Curious-Utkarsh/armbrain && cd armbrain
uv venv -p 3.12 && source .venv/bin/activate      # or python -m venv .venv
uv pip install -e ".[all]"                        # numpy, scikit-learn, torch 2.15 (CPU works; GPU needs NVIDIA driver ≥ 580)
python -m armbrain.calib          # Day 1–2: motor gain + dead-band by gradient descent
python -m armbrain.kinematics     # Day 3: forward kinematics, batched
python -m armbrain.grasp          # Day 4–5: grasp classifier vs scikit-learn baselines
python -m armbrain.fk_net         # Day 7: a network learns the arm, then IK by gradient descent on θ
python -m pytest tests/           # Day 8: PyTorch == our own autograd engine (< 1e-12)
```
`grad.py` and `nn.py` need nothing but the standard library.

## Status
Toy-sized on purpose: a simulated 2-link planar arm and synthetic logs so far. Real SO-101 data arrives in the robot-learning weeks. Issues and suggestions welcome.

License: MIT.
