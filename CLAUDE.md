# RDT project (ICML 2027) in this repository

- The specification is `rdt_spec/` (read `rdt_spec/CLAUDE.md` first). Talk to the user in Vietnamese, briefly. Write paper material in English.
- **Host decision (user, 17 Dec 2026):** this repository (a FunctionEncoder 0.2.0 fork) is the host, not a FEtransfer clone. FEtransfer baselines run from the pinned clone in `external/FEtransfer` with FunctionEncoder 0.1.1 in `external/fe011` (`python -m rdt setup-external`). Code in `rdt/` never imports this repository's `FunctionEncoder` package.
- The user runs the GPU experiments. Locally, run only the CPU tests (`python -m pytest tests/rdt -q`) and `--smoke` runs. Never run long training here.
- `master` is the only branch. The FunctionEncoder 0.2.0 library files were removed from it on 22 Dec 2026. Raw results go in `artifact/` (check with `python tools/artifact.py verify artifact`); never edit them by hand.
- How to run everything: `RDT_README.md`. Notebook: `notebooks/rdt_kaggle.ipynb`.
- The rules of `rdt_spec/CLAUDE.md` apply unchanged:
  - Train on combinations only in E4 and E5.
  - Never drop seeds, systems or failed runs.
  - Test results stay closed until the freeze.
  - Keep official, adapted and proxy names distinct.
  - Stop and tell the user if same-head sum matches the joint solve.
