# Final path-calibration comparison

This directory reproduces the three calibration stages reported by the thesis:

1. `uncalibrated`: participant-flow simulator without path-level corrections;
2. `static`: validation-selected path corrections held fixed throughout test;
3. `rolling`: the presentation-era two-week walk-forward selections, using an
   eight-week trailing calibration window.

All reported tables use the same 24-hour, non-overlapping test origins, the same
train-fitted component models, realized forward covariates, and deterministic
block-level Monte Carlo seeds. The uncalibrated validation audit separately
checks backward compatibility against the table in the earlier thesis draft.

Run:

```bash
python run_comparison.py --paths 150
```

For a quick implementation check:

```bash
python run_comparison.py --paths 20 --smoke
```

`grid_search.py` contains the reproducible validation and walk-forward grids.
It is intentionally separate from the final evaluator: running the comparison
does not silently reselect configurations.

The rolling trajectories in `rolling_selection_trajectories.csv` are copied
from the frozen-information calibration runs used by the presentation. They
are subsequently evaluated here with realized forward covariates, as specified
for the path-calibration experiment in the thesis. This provenance is recorded
explicitly in the run manifest.
