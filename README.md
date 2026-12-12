# ArmBrain — a robot arm's brain, built from scratch in 40 days

Kumar Utkarsh's fast-track project. One package that grows every day, from a one-number gradient-descent calibrator (Day 1) to a language-commanded SO-101 arm running a learned policy (Day 36).
Plan and day-by-day modules: [`../CURRICULUM.md`](../CURRICULUM.md) (section "The project spine").

| Version | Day | Module | What it does | Status |
|---|---|---|---|---|
| v0.0 | 1 | `armbrain/calib.py` | learns a motor's PWM→speed gain from logged data by gradient descent | ✅ |
| v0.1 | 2 | `calib.py` v1 | `fit_gain_offset`: gain + offset → dead-band, with feature scaling (24 steps) | ✅ |
| v0.2 | 3 | `kinematics.py` | arm forward kinematics with matrices | ⏳ |
| … | … | … | see the curriculum | ⏳ |

Run (from the repo root, venv active):
```bash
cd fast-track/armbrain && python -m armbrain.calib
```
