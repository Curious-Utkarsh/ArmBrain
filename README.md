# ArmBrain — a robot arm's brain, built from scratch in 40 days

Kumar Utkarsh's fast-track project. One package that grows every day, from a one-number gradient-descent calibrator (Day 1) to a language-commanded SO-101 arm running a learned policy (Day 36).
Plan and day-by-day modules: [`../CURRICULUM.md`](../CURRICULUM.md) (section "The project spine").

| Version | Day | Module | What it does | Status |
|---|---|---|---|---|
| v0.0 | 1 | `armbrain/calib.py` | learns a motor's PWM→speed gain from logged data by gradient descent | ✅ |
| v0.1 | 2 | `calib.py` v1 | `fit_gain_offset`: gain + offset → dead-band, with feature scaling (24 steps) | ✅ |
| v0.2 | 3 | `armbrain/kinematics.py` | planar n-link forward kinematics with rotation matrices, batched (`fk_planar`, `tip`, `workspace`) | ✅ |
| v0.3 | 4 | `armbrain/grasp.py` | empty / small / large object from gripper current + opening: softmax regression with stored mean/std (`make_grasp_log`, `GraspDetector`) | ✅ |
| v0.4 | 5 | `grasp.py` v1 | `split` (60/20/20 train/val/test) + `compare_baselines`: our detector vs sklearn LogisticRegression, k-NN, tree, random forest | ✅ |
| v0.5 | 6 | `armbrain/grad.py` + `armbrain/nn.py` | own autograd engine (`Value`, topological backward, `+=` rule, `numeric_grad`) + Neuron / Layer / MLP / `mse` on top of it | ✅ |
| … | … | see the curriculum | ⏳ |

Run (from the repo root, venv active):
```bash
cd fast-track/armbrain && python -m armbrain.calib
cd fast-track/armbrain && python -m armbrain.kinematics   # Day 3, needs numpy
cd fast-track/armbrain && python -m armbrain.grasp        # Day 4–5 (Day 5 part needs scikit-learn)
python fast-track/code/day06/neural_net.py all            # Day 6: grad.py + nn.py in action (pure Python)
```
