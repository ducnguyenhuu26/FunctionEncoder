"""Model registry. Method IDs are canonical and never renamed in tables.

Group A (zero-shot, known descriptor): psd_v2, psd_v1, lft, same_sum, same_chain (rules on
a checkpoint, no training), add_quad, add_linear, ctx, ctx_host, ctx_spd, rte_adapt,
camel_phi. Group B adds fe, maml1, maml5, transformer, camel, split_search, span and every
descriptor model with Gauss-Newton inference.
"""
from __future__ import annotations

from functools import lru_cache

from ..config import RunConfig
from .base import BatchedModel, Dims
from .baselines import Camel, CtxAffine, CtxSpd, RteAdapted
from .common import match_width, n_params
from .heads import AddHead, LftHead, PairRepairHead, PsdHead

HEADS = ("psd_v2", "lft", "psd_v1")
OURS_FAMILY = ("psd_v2", "psd_v1", "lft", "lftx")
TRAINED_LOCAL = ("add_quad", "add_linear", "ctx", "ctx_spd", "rte_adapt", "rte_privileged")
CONTEXT = ("cadm", "tmcl")   # unknown-descriptor track only (review-4)
HOST = ("ctx_host", "fe", "maml1", "maml5", "transformer")
NAMES = {  # display names; adapted methods are called adapted
    "psd_v2": "RDT (psd_v2)", "psd_v1": "RDT psd_v1", "lft": "free A (lft)", "lftx": "free A(q,v) (lftx)",
    "same_sum": "same-head sum", "same_chain": "same-head chain", "add_quad": "additive quadratic",
    "add_linear": "additive linear", "ctx": "ctx (control-affine)", "ctx_host": "ctx (host Oracle)",
    "ctx_spd": "ctx_spd (local proxy)", "rte_adapt": "RTE (adapted)", "rte_privileged": "RTE (privileged anchors)",
    "camel_phi": "CAMEL (official, calibrated)", "camel": "CAMEL (official, multi-output adaptation)",
    "fe": "Function Encoder (host)", "maml1": "MAML-1 (host)", "maml5": "MAML-5 (host)",
    "transformer": "Transformer (host)", "split_search": "splitting search (adapted)", "span": "span (ridge proxy)",
    "cadm": "CaDM (adapted)", "tmcl": "T-MCL (adapted)",
    "exact_sum": "exact sum (privileged)", "exact_singles_op": "exact singles + learned operator (privileged)",
}


@lru_cache(maxsize=None)
def reference_params(dims: Dims, width: int, width_A: int) -> int:
    return n_params(PsdHead(dims, (0,), width, width_A, "v2"))


def build(method: str, dims: Dims, seeds, cfg: RunConfig, **kw) -> BatchedModel:
    w, wa, fl = cfg.width, cfg.width_A, cfg.relative_floor
    if method == "psd_v2":
        return PsdHead(dims, seeds, w, wa, "v2", fl)
    if method == "psd_v1":
        return PsdHead(dims, seeds, w, wa, "v1")
    if method == "lft":
        return LftHead(dims, seeds, w, wa, velocity=False)
    if method == "lftx":
        return LftHead(dims, seeds, w, wa, velocity=True)
    if method == "add_quad":
        return AddHead(dims, seeds, w, quadratic=True)      # same trunk
    if method == "add_linear":
        return AddHead(dims, seeds, w, quadratic=False)     # same numerator, A = 0
    if method == "psd_v2_pair":
        return PairRepairHead(dims, seeds, kw["pair_idx"], w, wa, fl)
    target = reference_params(dims, w, wa)
    if method == "ctx":
        width = kw.get("width") or match_width(lambda x: n_params(CtxAffine(dims, (0,), x)), target)
        return CtxAffine(dims, seeds, width)
    if method == "ctx_spd":
        width = kw.get("width") or match_width(lambda x: n_params(CtxSpd(dims, (0,), x, wa)), target)
        return CtxSpd(dims, seeds, width, wa)
    if method in ("rte_adapt", "rte_privileged"):
        width = kw.get("width") or match_width(lambda x: n_params(RteAdapted(dims, (0,), x)), target)
        return RteAdapted(dims, seeds, width, privileged=method == "rte_privileged")
    if method in CONTEXT:
        from .context_models import build_context_model
        return build_context_model(method, dims, seeds, target, cfg.steps, width=kw.get("width"))
    if method.startswith("camel"):
        r = kw["r"]
        width = kw.get("width") or match_width(lambda x: n_params(Camel(dims, (0,), kw["n_tasks"], r, x)), target)
        return Camel(dims, seeds, kw["n_tasks"], r, width)
    raise KeyError(method)
