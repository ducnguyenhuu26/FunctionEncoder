# ALLOY

Code and raw results of the ALLOY paper. ALLOY predicts dynamics under several simultaneous parameter
changes after training only on the reference system and on single changes. It learns one matrix and one
force term per factor and solves for the acceleration jointly. `rdt` is the internal name of the package,
and `psd_v2` is the method ID of ALLOY.

| Path | Content |
|---|---|
| `rdt/` | Method, baselines, simulators, training, evaluation, statistics |
| `tools/` | Experiment launchers, extra evaluations, figures, artifact packing |
| `rdt_spec/` | Protocol, frozen plan, task manifest and reference checks (read by the code) |
| `tests/rdt/` | Unit and regression tests |
| `notebooks/` | Colab and Kaggle runners |
| `artifact/` | Raw per-task records, fits, logs and checksums of the reported runs |

## Install and check

```bash
pip install -r requirements-rdt.txt     # plus the PyTorch build for your GPU
python -m rdt setup-external            # public baseline code at pinned commits, into external/
python -m rdt check                     # reference checks of the protocol and the operator
python -m pytest tests/rdt -q
python tools/artifact.py verify artifact
```

## Which command produces what

| Result | Command | Records |
|---|---|---|
| Model selection on development data | `python -m rdt.launch --stage dev`, `python -m rdt gate` | `dev`, `selection.json`, `freeze.json` |
| Main comparison and number of changed factors | `python -m rdt.launch --stage tune,e1,e2` | `e1`, `e2` |
| Factor levels, training on combinations, pairwise term | `python -m rdt e3`, `e4`, `e5` | `e3`, `e4`, `e5` |
| Rollouts, control | `python -m rdt e6`, `e7`, `tools/rollouts.py` | `e6`, `e6_extra`, `e7` |
| Few-shot adaptation, imprecise descriptors | `python -m rdt e8`, `e9`, `tools/noise_rules.py` | `e8`, `e9`, `noise_rules` |
| Tuned baselines, physical features, 48,000 labels | `tools/final.py` | `final` |
| Identifiability on the exact simulators | `tools/identifiability.py` | printed |
| Figures | `tools/figures.py`, `tools/budget_figures.py`, `tools/rho.py` | |

`RDT_README.md` gives the full run order, output format, method IDs and protocol decisions.
Baseline repositories are cloned by `setup-external` and are not redistributed here.
