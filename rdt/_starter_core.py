"""Reference operations, PyTorch. Prefix axes can be (seed, sample) or arbitrary.
Inputs to partition are raw network outputs, without the diagonal offset.
Call outside autocast. All descriptors must have 1 + lambda > 0.
"""
import torch

RIDGE = 0.001

def partition(raw, ridge=RIDGE):
    """[..., k+1,d,d] -> D_i blocks. Zero raw has the historical initialization."""
    if raw.dtype not in (torch.float32, torch.float64) or ridge <= 0:
        raise ValueError("use FP32 or FP64, ridge > 0")
    d = raw.shape[-1]
    eye = torch.eye(d, device=raw.device, dtype=raw.dtype)
    L = torch.cat((raw[..., :1,:,:] + eye, raw[..., 1:,:,:] + 0.3 * eye), dim=-3)
    G = L @ L.mT
    scale = (G.diagonal(dim1=-2, dim2=-1).sum((-1,-2)) / d).clamp_min(1e-12)
    C = G / scale[..., None,None,None]
    return torch.cat((C[..., :1,:,:] + ridge * eye, C[..., 1:,:,:]), dim=-3)

def penalty(blocks):
    """Returns one value per example. Average over samples, sum across seeds."""
    return blocks[...,1:,:,:].square().mean((-1,-2,-3))

def pencil(blocks, lam):
    w = (1 + lam)[..., :,None,None]
    return blocks.sum(-3), blocks[...,0,:,:] + (w * blocks[...,1:,:,:]).sum(-3)

def predict(h, blocks, lam, jacobian=False):
    """h is [...,k+1,d] after contracting with [1,u]. Returns f or (f, df/dlambda)."""
    D, M = pencil(blocks, lam)
    b = h[...,1:,:].mT
    rhs = h[...,0,:,None] + b @ lam.unsqueeze(-1)
    f = torch.linalg.solve(M, D @ rhs)
    if not jacobian:
        return f.squeeze(-1)
    acts = (blocks[...,1:,:,:] @ f.unsqueeze(-3)).squeeze(-1).mT
    return f.squeeze(-1), torch.linalg.solve(M, D @ b - acts)

def compose(f0, effects, blocks, lam):
    """effects[...,j,:] are single-task outputs minus f0, at target levels."""
    _, M = pencil(blocks, lam)
    total = effects.sum(-2)
    other = total.unsqueeze(-2) - effects
    rhs = (lam[..., :,None,None] * (blocks[...,1:,:,:] @ other.unsqueeze(-1))).sum(-3)
    return f0 + total - torch.linalg.solve(M, rhs).squeeze(-1)

def witness(h, blocks, lam, j, v, anchor, frac=0.5):
    """Local alternative fit for one configuration, FP64 recommended.
    j is zero-based, v a single nonzero vector, anchor = F_jr(w) at each w.
    Returns changed numerator, blocks, and predicted exact displacement.
    Caller checks orthogonality to the training contrasts, if claiming equality.
    This diagnostic uses the open PSD class, not the normalized network image.
    """
    if not 0 < frac < 1:
        raise ValueError("frac must be in (0,1)")
    D, M = pencil(blocks, lam)
    t = frac / (v @ torch.linalg.solve(blocks[0], v))
    delta = t * torch.outer(v, v)
    alt = blocks.clone()
    alt[0] -= delta
    alt[j+1] += delta
    h2 = h.clone()
    h2[...,j+1,:] += anchor @ torch.linalg.solve(D, delta).mT
    z = predict(h, blocks, lam)
    a = torch.linalg.solve(M, v)
    alpha = lam[j] * t
    shift = -alpha * ((z - anchor) @ v)[...,None] * a / (1 + alpha * (v @ a))
    return h2, alt, shift


def chain(h, blocks, lam, order):
    """Sequential composition of the single-edit transforms, f <- (I+lam_j A_j)^-1 (f + lam_j b_j), j in order.
    Same checkpoint as predict. Depends on the order. A comparator, never the proposed rule."""
    D = blocks.sum(-3)
    f = h[...,0,:]
    for j in order:
        rhs = (f + lam[...,j,None] * h[...,j+1,:]).unsqueeze(-1)
        f = torch.linalg.solve(D + lam[...,j,None,None] * blocks[...,j+1,:,:], D @ rhs).squeeze(-1)
    return f
