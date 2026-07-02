# Premature joint simulator

This directory joins the current standalone borrow and supply configurations before the later path-level supply corrections/refits.

Run audit only:

```bash
python scripts/final_model/premature_join/premature_joint_sim.py
```

Run a smoke simulation after reviewing the feature map:

```bash
python scripts/final_model/premature_join/premature_joint_sim.py --run --origins 10
```

Run full validation later:

```bash
python scripts/final_model/premature_join/premature_joint_sim.py --run --split validate
```

Outputs go to `out/`.
