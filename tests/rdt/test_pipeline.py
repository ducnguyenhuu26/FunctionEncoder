"""Keyed RNG, seed independence, resume, panels, scoring, tags, stale reuse, guards."""
import dataclasses
import json

import numpy as np
import pytest
import torch

from rdt.config import MASS_FACTORS, TrainOptions
from rdt.data import assert_disjoint, load_panel, load_seed_data
from rdt.evaluate import Recorder, evaluate_zero, panel_tensors
from rdt.models.common import param_order
from rdt.pipeline import SystemRun
from rdt.rng import key, stream
from rdt.tasks import manifest_tasks, pair_tags
from rdt.train import load_final, minibatch_indices

OPTS = TrainOptions(device="cpu", threads=4, checkpoint_every=0, log_every=1000)


def quiet(*a, **k):
    pass


def test_keys_depend_on_labels_only():
    assert key(41, "train", "states") == key(41, "train", "states")
    assert key(41, "train", "states") != key(42, "train", "states")
    assert key(41, "train", "states") != key(41, "train", "noise")
    a = stream(41, "panel", "query", 101).standard_normal(5)
    b = stream(41, "panel", "query", 101).standard_normal(5)
    assert np.array_equal(a, b)


def test_seed_data_independent_of_other_seeds(tiny_cfg):
    a = load_seed_data(tiny_cfg, 42, cache=False)
    b = load_seed_data(dataclasses.replace(tiny_cfg, seeds=(42,)), 42, cache=False)
    assert a.hash() == b.hash()
    mb1 = minibatch_indices((41, 42), 3, 1000, 16)
    mb2 = minibatch_indices((42, 41), 3, 1000, 16)
    assert torch.equal(mb1[0], mb2[1]) and torch.equal(mb1[1], mb2[0])


def _params_of_seed(model, e):
    return {n: p.detach()[e].clone() for n, p in model.named_parameters()}


@pytest.mark.parametrize("method", ["psd_v2", "lft", "ctx"])
def test_seed_alone_reordered_and_batched_match(tiny_cfg, runs, method):
    """Initial weights, data and minibatches are keyed by seed: a seed trained alone, in a
    batch, or in a reordered batch ends at the same weights (GEMM tolerance)."""
    out = {}
    for seeds in ((41, 42), (42, 41), (42,)):
        cfg = dataclasses.replace(tiny_cfg, seeds=seeds)
        sr = SystemRun(cfg, root=runs / str(seeds), opts=OPTS, log=quiet)
        m = sr.get(method)
        out[seeds] = _params_of_seed(m, seeds.index(42))
    for n in out[(42,)]:
        assert torch.allclose(out[(41, 42)][n], out[(42,)][n], atol=1e-5), n
        assert torch.allclose(out[(42, 41)][n], out[(42,)][n], atol=1e-5), n


def test_resume_equals_uninterrupted(tiny_cfg, runs):
    cfg = dataclasses.replace(tiny_cfg, steps=8)
    sr = SystemRun(cfg, root=runs / "a", opts=OPTS, log=quiet)
    ref = sr.get("psd_v2")
    ref_state = {k: v.clone() for k, v in ref.state_dict().items()}

    opts = dataclasses.replace(OPTS, checkpoint_every=4)
    sr2 = SystemRun(cfg, root=runs / "b", opts=opts, log=quiet)

    def crash(b, t):
        if t == 6:
            raise KeyboardInterrupt
    from rdt import train as tr
    import rdt.models as M
    m = M.build("psd_v2", sr2.dims, cfg.seeds, cfg)
    rd = sr2.run_dir("psd_v2")
    with pytest.raises(KeyboardInterrupt):
        tr.fit(m, sr2.arrays(), cfg, rd, opts, prepare=crash, log=quiet)
    assert (rd / "checkpoint.pt").exists() and not (rd / "final.pt").exists()
    m2 = M.build("psd_v2", sr2.dims, cfg.seeds, cfg)
    tr.fit(m2, sr2.arrays(), cfg, rd, opts, log=quiet)
    for k, v in m2.state_dict().items():
        assert torch.allclose(v, ref_state[k], atol=1e-6), k


def test_stale_checkpoint_rejected(tiny_cfg, runs):
    sr = SystemRun(tiny_cfg, root=runs, opts=OPTS, log=quiet)
    m = sr.get("psd_v2")
    other = dataclasses.replace(tiny_cfg, steps=7)
    assert sr.run_dir("psd_v2") != SystemRun(other, root=runs, opts=OPTS, log=quiet).run_dir("psd_v2")
    assert sr.run_dir("psd_v2") != sr.run_dir("lft")
    with pytest.raises(RuntimeError):
        load_final(m, sr.run_dir("psd_v2"), other)


def test_no_unused_modules_and_shared_numerator_init(tiny_cfg):
    import rdt.models as M
    from rdt.models.base import Dims
    dims = Dims(nx=10, nxq=10, m=4, d=6, k=4)
    psd = M.build("psd_v2", dims, (41,), tiny_cfg)
    lft = M.build("lft", dims, (41,), tiny_cfg)
    lin = M.build("add_linear", dims, (41,), tiny_cfg)
    assert {n.split(".")[0] for n, _ in psd.named_parameters()} == {"B", "A"}
    assert {n.split(".")[0] for n, _ in lin.named_parameters()} == {"B"}
    for (n1, p1), (n2, p2), (n3, p3) in zip(psd.B.named_parameters(), lft.B.named_parameters(),
                                            lin.B.named_parameters()):
        assert torch.equal(p1, p2) and torch.equal(p1, p3)
    assert param_order(psd) == param_order(M.build("psd_v2", dims, (41,), tiny_cfg))
    psd.train()
    x, u = torch.randn(1, 5, 10), torch.randn(1, 5, 4)
    z = psd.apply(psd.parts(x, x, u), 0.3 * torch.randn(1, 5, 4))
    z.sum().backward()
    assert all(p.grad is not None for p in psd.parameters())


def test_panel_disjoint_and_simulator_free_evaluation(tiny_cfg, runs, monkeypatch):
    sr = SystemRun(tiny_cfg, root=runs, opts=OPTS, log=quiet)
    sr.get("psd_v2")
    tasks = manifest_tasks("Quad3D_fixg", "dev")[:6]
    for s in tiny_cfg.seeds:
        assert_disjoint(load_panel("Quad3D_fixg", s, "dev", tasks, n_query=40))
    pt = panel_tensors(sr, "dev", tasks, n_query=40)

    def boom(*a, **k):
        raise AssertionError("simulator accessed during primary evaluation")
    from rdt.envs.mujoco_sys import MJ
    monkeypatch.setattr(MJ, "roll", boom)
    monkeypatch.setattr(MJ, "f", boom)
    rec = Recorder()
    evaluate_zero(sr, "dev", pt, ["psd_v2"], rec, heads_for_rules=("psd_v2",))
    assert len(rec.rows) > 0 and all(r["status"] == "ok" for r in rec.rows)


def test_every_query_scored_and_failures_kept(tiny_cfg, runs):
    sr = SystemRun(tiny_cfg, root=runs, opts=OPTS, log=quiet)
    tasks = manifest_tasks("Quad3D_fixg", "dev")[:3]
    pt = panel_tensors(sr, "dev", tasks, n_query=20)
    pred = pt.y.clone()
    pred[0, 0, 0, 0] += 1e6                      # one extreme query must count, no outcome filter
    pred[1, 1] = float("nan")                    # model failure is recorded, not dropped
    pt.valid[0, 2] = False                       # invalid simulation panel for every method
    rec = Recorder()
    rec.add(sr, "dev", "psd_v2", "primary", pt, pred)
    st = {(r["seed"], r["task_id"]): r for r in rec.rows}
    r00 = st[(41, tasks[0]["task_id"])]
    assert r00["status"] == "ok" and r00["rmse"] > 1e4
    assert st[(42, tasks[1]["task_id"])]["status"] == "model_failure"
    assert st[(41, tasks[2]["task_id"])]["status"] == "invalid_panel"
    assert len(rec.rows) == 6


def test_named_mass_tags_every_quad3d_support():
    from itertools import combinations
    from rdt.envs import make_env
    params = make_env("Quad3D").params
    for c in range(1, len(params) + 1):
        for js in combinations(range(len(params)), c):
            lam = np.zeros(len(params))
            lam[list(js)] = .4
            names = {params[j] for j in js}
            t = pair_tags(params, lam)
            assert t["mass"] == bool(names & set(MASS_FACTORS))
            assert t["gravity"] == ("gravity" in names)
            assert t["mxg"] == (t["mass"] and t["gravity"])
    lam = np.zeros(len(params))
    lam[params.index("inertia_only")] = .4
    lam[params.index("gravity")] = .4
    assert not pair_tags(params, lam)["mxg"]     # inertia_only is not mass


def test_combination_training_only_in_e4_e5(tiny_cfg, runs):
    with pytest.raises(ValueError):
        SystemRun(dataclasses.replace(tiny_cfg, extra_combos=4), root=runs, opts=OPTS, log=quiet)
    with pytest.raises(ValueError):
        SystemRun(dataclasses.replace(tiny_cfg, pair_tasks=1, pair=("mass_only", "gear")), root=runs, opts=OPTS,
                  log=quiet)


def test_test_split_closed_until_freeze(tmp_path):
    from rdt.experiments.common import Ctx
    ctx = Ctx(root=tmp_path, smoke=True, log=quiet)
    with pytest.raises(PermissionError):
        ctx.guard("test")
    assert ctx.guard("dev") is None


def test_nonfinite_loss_fails_and_never_checkpoints_after_it(tiny_cfg, runs):
    """The device-side check names the first bad step and no checkpoint holds a NaN state."""
    from rdt import train as tr
    import rdt.models as M
    cfg = dataclasses.replace(tiny_cfg, steps=12)
    opts = dataclasses.replace(OPTS, checkpoint_every=4, log_every=100)
    sr = SystemRun(cfg, root=runs, opts=opts, log=quiet)
    m = M.build("psd_v2", sr.dims, cfg.seeds, cfg)
    rd = sr.run_dir("psd_v2")

    def poison(b, t):
        if t == 5:
            b.y = b.y * float("nan")
    with pytest.raises(FloatingPointError, match="step 5"):
        tr.fit(m, sr.arrays(), cfg, rd, opts, prepare=poison, log=quiet)
    s = torch.load(rd / "checkpoint.pt", weights_only=False)
    assert s["step"] == 4 and not (rd / "final.pt").exists()
