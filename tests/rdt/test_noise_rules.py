"""tools/noise_rules.py: composition rules under an imprecise descriptor."""
import importlib.util

import pytest

from conftest import ROOT


def test_rules_match_reported_ones_without_noise_and_e9_with_it(tiny_cfg, runs):
    from rdt.config import TrainOptions
    from rdt.evaluate import Recorder, evaluate_zero, panel_tensors
    from rdt.experiments.group_a import wrong_descriptor
    from rdt.pipeline import SystemRun
    from rdt.tasks import manifest_tasks
    spec = importlib.util.spec_from_file_location("noise_rules", ROOT / "tools" / "noise_rules.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    sr = SystemRun(tiny_cfg, root=runs, opts=TrainOptions(device="cpu", threads=2, checkpoint_every=0),
                   log=lambda *a: None)
    sr.get(tool.HEAD)
    pt = panel_tensors(sr, "dev", manifest_tasks(tiny_cfg.env, "test")[:3], n_query=16)
    lam = pt.lam.clone()
    old, new = Recorder(), Recorder()
    evaluate_zero(sr, "test", pt, [tool.HEAD], old, heads_for_rules=(tool.HEAD,), diagnostics=False)
    tool.noisy_rules(sr, pt, new, amps=(0.0, 0.1))
    assert (pt.lam == lam).all()                               # the clean panel is not modified
    ref = {(r["method"], r["seed"], r["task_id"]): r["rmse"] for r in old.rows}
    clean = [r for r in new.rows if r["mode"] == "wrong0"]
    assert len(clean) == 3 * pt.E * pt.Tn and all(r["status"] == "ok" for r in new.rows)
    for r in clean:
        assert r["rmse"] == pytest.approx(ref[r["method"], r["seed"], r["task_id"]], rel=1e-5)
    noisy = {(r["method"], r["seed"], r["task_id"]): r["rmse"] for r in new.rows if r["mode"] == "wrong0.1"}
    e9 = Recorder()
    evaluate_zero(sr, "test", pt, [tool.HEAD], e9, diagnostics=False,
                  lam=wrong_descriptor(lam, tiny_cfg.seeds, [p.tasks for p in pt.panels], 0.1))
    for r in e9.rows:                                          # ALLOY under noise is the E9 number
        assert noisy[r["method"], r["seed"], r["task_id"]] == pytest.approx(r["rmse"], rel=1e-5)
