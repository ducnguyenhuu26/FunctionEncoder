"""Baseline parity, simulator parity, control replay, gate/export/report integrity."""
import csv
import importlib.util
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from conftest import ROOT, has_camel, has_external


# ----------------------------------------------------------------------------- simulator

def _pilot_mj():
    p = ROOT / "rdt_spec" / "pilots"
    spec = importlib.util.spec_from_file_location("pilot_mujoco_envs", p / "mujoco_envs.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(p))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(p))
    return mod


@pytest.mark.parametrize("name", ["Quad3D_fixg", "ArmPayload_fixg", "AUV", "Arm7", "Quad3D"])
def test_rollout_labels_match_mj_step_and_archived_edits(name):
    from rdt.envs import make_env
    e = make_env(name)
    pil = _pilot_mj().MJ(name, 1)
    assert list(pil.params) == list(e.params)
    q, v, u = e.sample(np.random.default_rng(0), 64)
    lam = np.linspace(-.6, .75, e.k)
    ours = e.f(q, v, u, lam)
    ref = pil.f(q, v, u, 1 + lam)
    assert np.allclose(ours, ref, atol=1e-8, rtol=1e-8)


# ----------------------------------------------------------------------------- CAMEL

@pytest.mark.skipif(not has_camel(), reason="external/CAMEL missing (python -m rdt setup-external)")
def test_camel_d1_parity_with_release():
    from rdt.models.base import Dims
    from rdt.models.baselines import Camel
    from rdt.models.camel_official import official
    dims = Dims(nx=5, nxq=5, m=1, d=1, k=2)
    m = Camel(dims, (41,), n_tasks=5, r=3, width=16).double()
    n = 20
    x, u = torch.randn(1, 1, n, 5, dtype=torch.float64), torch.randn(1, 1, n, 1, dtype=torch.float64)
    y = torch.randn(1, 1, n, 1, dtype=torch.float64)
    w = m.adapt(x, u, y, torch.ones(1, 1, n, dtype=torch.bool))[0, 0].double()
    z = torch.cat([x, u], -1)[0, 0]
    V = lambda pts: m.V(pts[None])[0].view(n, 3).detach()
    c = lambda pts: m.c(pts[None])[0].detach()
    shadow = SimpleNamespace(V_hat=None, V=V, c=c, r=3, r_hat=None)
    w_rel = official().CAMEL.adapt_task_model(shadow, (z, y[0, 0, :, 0])).w
    assert torch.allclose(w, w_rel.double(), rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not has_camel(), reason="external/CAMEL missing")
def test_camel_calibrate_uses_official_and_intercept():
    from rdt.models.camel_official import calibrate_transform
    rng = np.random.default_rng(0)
    lam = rng.uniform(-.5, .5, (9, 2))
    Ws = np.concatenate([np.ones((9, 1)), lam], 1)
    T_true = rng.normal(size=(3, 4))
    W = torch.as_tensor(Ws @ T_true, dtype=torch.float64)
    T = calibrate_transform(W, Ws)
    assert np.allclose(T, T_true, atol=1e-8)   # exact when W is affine in lam (needs the [1, lam] input)


# ----------------------------------------------------------------------------- host

@pytest.mark.skipif(not has_external(), reason="external/FEtransfer or fe011 missing")
def test_host_dataset_draws_all_tasks():
    import subprocess
    code = (
        "import sys,numpy as np,torch; sys.path.insert(0, r'%s');"
        "from rdt.models.host import host; H=host();"
        "T=21; x=np.random.randn(T*50,7).astype('f'); y=np.random.randn(T*50,3).astype('f'); task=np.repeat(np.arange(T),50);"
        "ds=H['RDTHostDataset'](x,y,task,np.zeros((T,4)),'cpu',n_examples=5,n_queries=8,n_functions=10,seed=1,method='fe');"
        "seen=set();\n"
        "for _ in range(200):\n"
        "  ex,ey,xs,ys,info=ds.sample(); seen|=set(torch.unique((xs[:,:,0:1]==torch.as_tensor(x)[None,None,:,0]).float().argmax(-1)//50).tolist())\n"
        "print(len(seen))" % ROOT)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert int(out.stdout.strip().splitlines()[-1]) == 21


@pytest.mark.skipif(not has_external(), reason="external/ missing")
@pytest.mark.parametrize("method", ["transformer", "fe"])
def test_host_resume_is_exact_and_loads_on_cpu(method, monkeypatch):
    """RNG states must be CPU tensors: loading them on the GPU made every resumed host fit fail."""
    from rdt.models.host import build_host_model, host, host_state, load_host_state
    r = np.random.default_rng(0)
    x, y, task = r.normal(size=(300, 7)), r.normal(size=(300, 3)), np.repeat(np.arange(5), 60)

    def make():
        model, _ = build_host_model(method, 7, 3, 4, 41, 20000, "cpu", n_basis=10, n_examples=10)
        return model, host()["RDTHostDataset"](x, y, task, np.zeros((5, 4)), "cpu", n_examples=10, n_queries=10,
                                               seed=41, method=method)

    model, ds = make()
    model.train_model(ds, epochs=3, progress_bar=False)
    blob = host_state(model, ds)
    model.train_model(ds, epochs=3, progress_bar=False)
    again, ds2 = make()
    load, seen = torch.load, []
    monkeypatch.setattr(torch, "load", lambda *a, **k: seen.append(k.get("map_location")) or load(*a, **k))
    load_host_state(again, ds2, blob)
    assert seen == ["cpu"]
    again.train_model(ds2, epochs=3, progress_bar=False)
    for a, b in zip(model.state_dict().values(), again.state_dict().values()):
        assert torch.equal(a, b)


# ----------------------------------------------------------------------------- control replay

def test_control_replay_tuples_are_order_free():
    from rdt.envs import make_env
    from rdt.experiments.control import candidate, episode_hash
    e = make_env("ArmPayload_fixg")
    a = [candidate(e, 41, c) for c in range(10)]
    b = [candidate(e, 41, c) for c in reversed(range(10))][::-1]
    assert [episode_hash(x) for x in a] == [episode_hash(x) for x in b]
    assert len({episode_hash(x) for x in a}) == 10
    assert episode_hash(candidate(e, 41, 3)) != episode_hash(candidate(e, 42, 3))
    from rdt.rng import stream
    n1 = stream(41, "control", "obs", 3, 2.0).standard_normal(4)
    n2 = stream(41, "control", "obs", 3, 2.0).standard_normal(4)
    assert np.array_equal(n1, n2)


# ----------------------------------------------------------------------------- statistics, gate, export, report

def test_bootstrap_is_protocol_function():
    from rdt.stats import paired
    from rdt.tasks import _protocol
    d = [0.1, -0.2, 0.05, 0.3, 0.0]
    assert paired(d) == _protocol().paired(d)


def test_spec_protocol_check_passes():
    from rdt.tasks import _protocol
    _protocol().check()


def _fake_records(tmp_path, envs, bad=None):
    from rdt.config import plan
    from rdt.evaluate import FIELDS
    from rdt.tasks import manifest_tasks
    paths = []
    for env in envs:
        p = tmp_path / f"{env}.csv"
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for t in manifest_tasks(env, "dev"):
                for s in plan()["seeds"]:
                    for m in plan()["heads"]:
                        w.writerow(dict(run_id="x", split="dev", method=m, track="primary", env=env, seed=s,
                                        task_id=t["task_id"], lam="[]", edits=t["edits"], stratum=t["stratum"],
                                        weight=t["weight"], n_ctx=0, mode="zero", panel_hash="h", n_query=500,
                                        rmse=0.2 + (0.1 if (m == "psd_v2" and env in (bad or ())) else 0),
                                        lam_mae="nan", status="ok", ckpt_hash="c", config_hash="k"))
        paths.append(p)
    return paths


def test_export_and_gate(tmp_path):
    from rdt.config import MAIN_SYSTEMS
    from rdt.protocol import export_dev, gate
    paths = _fake_records(tmp_path, MAIN_SYSTEMS, bad=("Arm7", "AUV"))
    n = export_dev(paths, tmp_path / "DEV.csv")
    assert n == 3840
    sel = gate(tmp_path / "DEV.csv")
    assert sel["selected"] == "psd_v1"
    with pytest.raises(ValueError):
        export_dev(paths + paths[:1], tmp_path / "DEV2.csv")      # duplicate cells rejected
    export_dev(paths[:3], tmp_path / "DEV3.csv")
    with pytest.raises(ValueError):
        gate(tmp_path / "DEV3.csv")                                # missing system rejected


def test_report_rejects_duplicates_and_marks_incomplete(tmp_path):
    from rdt.report import load
    from rdt.stats import contrast
    p = _fake_records(tmp_path, ["Quad3D_fixg"])
    with pytest.raises(ValueError):
        load(p + p)
    rows = load(p)
    rows = [r for r in rows if not (r["method"] == "lft" and r["seed"] == "45")]
    c = contrast(rows, "Quad3D_fixg", "psd_v2", "lft", split="dev")
    assert not c["complete"] and c["missing"] == [45]
