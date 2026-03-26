
"""Reference PyTorch implementation of TurboQuant from the paper
"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate".

This module is intentionally written as a *reference* implementation:
- the math follows the paper closely,
- the API is convenient for experimentation,
- the code is readable and easy to adapt,
- kernels are not fused and are not fully optimized.

Important practical note:
The paper's theoretical bit-width `b` is the number of bits *per coordinate*
for the vector code itself. In a real implementation for non-unit vectors, you
still need to store one norm per vector. For `TurboQuantProd`, you also store
one scalar `gamma` per vector for the residual QJL stage. This module stores
those in fp16 by default.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional

import torch
from torch import Tensor
import torch.nn as nn


def make_random_orthogonal(
    dim: int,
    *,
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device | str] = None,
    seed: Optional[int] = None,
) -> Tensor:
    """Sample a random orthogonal matrix using QR of a Gaussian matrix.

    The sign correction on R's diagonal gives a deterministic orientation
    for a fixed seed.
    """
    g = torch.Generator(device="cpu")
    if seed is not None:
        g.manual_seed(seed)
    a = torch.randn(dim, dim, generator=g, dtype=dtype)
    q, r = torch.linalg.qr(a, mode="reduced")
    s = torch.sign(torch.diag(r))
    s[s == 0] = 1
    q = q * s.unsqueeze(0)
    if device is not None:
        q = q.to(device=device)
    return q


def make_random_gaussian(
    dim: int,
    *,
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device | str] = None,
    seed: Optional[int] = None,
) -> Tensor:
    """Sample a dense Gaussian projection matrix."""
    g = torch.Generator(device="cpu")
    if seed is not None:
        g.manual_seed(seed)
    out = torch.randn(dim, dim, generator=g, dtype=dtype)
    if device is not None:
        out = out.to(device=device)
    return out


def _interp1d(x: Tensor, xp: Tensor, fp: Tensor) -> Tensor:
    """Linear interpolation on a monotone 1D grid."""
    x_flat = x.reshape(-1)
    idx = torch.searchsorted(xp, x_flat, right=True)
    idx = idx.clamp(1, xp.numel() - 1)

    x0 = xp[idx - 1]
    x1 = xp[idx]
    y0 = fp[idx - 1]
    y1 = fp[idx]

    w = (x_flat - x0) / (x1 - x0)
    y = y0 + w * (y1 - y0)
    return y.reshape_as(x)


def _cumulative_trapezoid(y: Tensor, x: Tensor) -> Tensor:
    area = 0.5 * (y[1:] + y[:-1]) * (x[1:] - x[:-1])
    zero = torch.zeros(1, device=x.device, dtype=x.dtype)
    return torch.cat([zero, torch.cumsum(area, dim=0)], dim=0)


def beta_coord_pdf(x: Tensor, dim: int) -> Tensor:
    """PDF of one coordinate of a random point on the unit sphere S^{d-1}.

    f(x) = Γ(d/2) / (sqrt(pi) Γ((d-1)/2)) * (1 - x^2)^((d-3)/2), x in [-1, 1]
    """
    dtype = x.dtype
    device = x.device
    log_c = (
        torch.lgamma(torch.tensor(dim / 2.0, device=device, dtype=dtype))
        - 0.5 * math.log(math.pi)
        - torch.lgamma(torch.tensor((dim - 1) / 2.0, device=device, dtype=dtype))
    )
    log_term = ((dim - 3) / 2.0) * torch.log(
        (1.0 - x.square()).clamp_min(torch.finfo(dtype).eps)
    )
    return torch.exp(log_c + log_term)


def solve_lloyd_max_beta(
    dim: int,
    bits: int,
    *,
    grid_size: int = 65536,
    max_iter: int = 200,
    tol: float = 1e-10,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Compute the 1D Lloyd-Max codebook for the sphere-coordinate Beta law.

    This solves the scalar quantizer used by TurboQuantMSE.
    The result is returned as fp32 centroids sorted in ascending order.
    """
    if bits < 1:
        raise ValueError("bits must be >= 1")
    k = 1 << bits
    eps = 1e-6

    grid = torch.linspace(-1.0 + eps, 1.0 - eps, grid_size, device=device, dtype=dtype)
    pdf = beta_coord_pdf(grid, dim)
    pdf = pdf / torch.trapz(pdf, grid)

    cdf = _cumulative_trapezoid(pdf, grid)
    m1 = _cumulative_trapezoid(grid * pdf, grid)

    std = 1.0 / math.sqrt(dim)
    normal = torch.distributions.Normal(
        torch.tensor(0.0, device=device, dtype=dtype),
        torch.tensor(std, device=device, dtype=dtype),
    )

    # Gaussian-quantile init is excellent for moderate/high dimensions.
    q = (torch.arange(k, device=device, dtype=dtype) + 0.5) / k
    centroids = normal.icdf(q).clamp(-1.0 + eps, 1.0 - eps)

    bounds = torch.empty(k + 1, device=device, dtype=dtype)
    bounds[0] = -1.0
    bounds[-1] = 1.0
    if k > 1:
        bounds[1:-1] = normal.icdf(
            torch.arange(1, k, device=device, dtype=dtype) / k
        ).clamp(-1.0 + eps, 1.0 - eps)

    for _ in range(max_iter):
        left = bounds[:-1]
        right = bounds[1:]

        mass = _interp1d(right, grid, cdf) - _interp1d(left, grid, cdf)
        moment = _interp1d(right, grid, m1) - _interp1d(left, grid, m1)
        new_centroids = torch.where(mass > 1e-18, moment / mass, centroids)

        # Enforce symmetry. The true optimum is symmetric around zero.
        new_centroids = 0.5 * (new_centroids - torch.flip(new_centroids, dims=[0]))
        new_centroids, _ = torch.sort(new_centroids)

        new_bounds = torch.empty_like(bounds)
        new_bounds[0] = -1.0
        new_bounds[-1] = 1.0
        if k > 1:
            new_bounds[1:-1] = 0.5 * (new_centroids[:-1] + new_centroids[1:])

        delta = torch.max(torch.abs(new_centroids - centroids)).item()
        centroids = new_centroids
        bounds = new_bounds
        if delta < tol:
            break

    return centroids.to(torch.float32)


def pack_lowbit(values: Tensor, bits: int) -> Tensor:
    """Pack the last dimension of integer values into uint8 bytes.

    Supported bit-widths: 1..7.
    """
    if not (1 <= bits <= 7):
        raise ValueError("bits must be in [1, 7] for this reference packer")
    v = values.to(torch.int64)
    n = v.shape[-1]
    flat = v.reshape(-1, n)

    total_bits = n * bits
    nbytes = (total_bits + 7) // 8
    out = torch.zeros(flat.shape[0], nbytes, dtype=torch.uint8, device=flat.device)

    bit_offset = 0
    for i in range(n):
        cur = flat[:, i]
        byte = bit_offset // 8
        shift = bit_offset % 8

        out[:, byte] |= ((cur << shift) & 0xFF).to(torch.uint8)
        spill = shift + bits - 8
        if spill > 0:
            out[:, byte + 1] |= (cur >> (8 - shift)).to(torch.uint8)
        bit_offset += bits

    return out.reshape(*v.shape[:-1], nbytes)


def unpack_lowbit(packed: Tensor, bits: int, length: int) -> Tensor:
    """Unpack uint8 bytes produced by `pack_lowbit`."""
    if not (1 <= bits <= 7):
        raise ValueError("bits must be in [1, 7] for this reference unpacker")
    p = packed.to(torch.int64)
    flat = p.reshape(-1, p.shape[-1])

    out = torch.zeros(flat.shape[0], length, dtype=torch.int64, device=flat.device)
    mask = (1 << bits) - 1

    bit_offset = 0
    for i in range(length):
        byte = bit_offset // 8
        shift = bit_offset % 8

        cur = flat[:, byte] >> shift
        spill = shift + bits - 8
        if spill > 0:
            cur |= flat[:, byte + 1] << (8 - shift)

        out[:, i] = cur & mask
        bit_offset += bits

    return out.reshape(*p.shape[:-1], length)


def pack_signs(signs_pm1: Tensor) -> Tensor:
    """Pack a {-1, +1} sign tensor as 1-bit values."""
    bits01 = (signs_pm1 > 0).to(torch.int64)
    return pack_lowbit(bits01, 1)


def unpack_signs(packed: Tensor, length: int, *, dtype: torch.dtype) -> Tensor:
    """Unpack 1-bit signs to a {-1, +1} tensor."""
    bits01 = unpack_lowbit(packed, 1, length)
    signs = bits01.to(dtype)
    signs = signs.mul_(2.0).sub_(1.0)
    return signs


def _align_query(q: Tensor, target: Tensor) -> Tensor:
    """Unsqueeze q on the vector axis so it broadcasts against target[..., T, d]."""
    while q.ndim < target.ndim:
        q = q.unsqueeze(-2)
    return q


@dataclass
class MSECode:
    idx: Tensor
    norms: Tensor
    packed: bool


@dataclass
class ProdCode:
    idx: Tensor
    signs: Tensor
    norms: Tensor
    gamma: Tensor
    packed: bool


class TurboQuantMSE(nn.Module):
    """TurboQuantMSE from the paper.

    Uses:
    1) a random orthogonal rotation,
    2) a scalar Lloyd-Max codebook for the coordinate law after rotation.

    For arbitrary vectors, we store a unit-vector code plus one norm per vector.
    """

    def __init__(
        self,
        dim: int,
        bits: int,
        *,
        rotation: Optional[Tensor] = None,
        codebook: Optional[Tensor] = None,
        seed: Optional[int] = None,
        matrix_dtype: torch.dtype = torch.float32,
        stats_dtype: torch.dtype = torch.float16,
        codebook_grid_size: int = 65536,
    ) -> None:
        super().__init__()
        if bits < 1:
            raise ValueError("bits must be >= 1")
        self.dim = dim
        self.bits = bits
        self.stats_dtype = stats_dtype
        self.eps = 1e-12

        if rotation is None:
            rotation = make_random_orthogonal(dim, dtype=matrix_dtype, seed=seed)
        if codebook is None:
            codebook = solve_lloyd_max_beta(
                dim, bits, grid_size=codebook_grid_size
            ).to(dtype=matrix_dtype)

        self.register_buffer("rotation", rotation)
        self.register_buffer("codebook", codebook)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, bits={self.bits}"

    def _nearest_centroid_idx(self, rotated_unit: Tensor) -> Tensor:
        # In 1D, nearest in L1 equals nearest in L2.
        return (rotated_unit.unsqueeze(-1) - self.codebook).abs().argmin(dim=-1)

    def _decode_idx(self, code: MSECode) -> Tensor:
        if code.packed:
            return unpack_lowbit(code.idx, self.bits, self.dim)
        return code.idx.to(torch.int64)

    @torch.no_grad()
    def quantize(self, x: Tensor, *, pack: bool = True) -> MSECode:
        if x.shape[-1] != self.dim:
            raise ValueError(f"expected last dim {self.dim}, got {x.shape[-1]}")

        x = x.to(self.rotation.dtype)
        norms = torch.linalg.norm(x, dim=-1)
        unit = x / norms.clamp_min(self.eps).unsqueeze(-1)

        rotated = unit @ self.rotation.T
        idx = self._nearest_centroid_idx(rotated).to(torch.int64)

        idx_out = pack_lowbit(idx, self.bits) if pack else idx
        return MSECode(
            idx=idx_out,
            norms=norms.to(self.stats_dtype),
            packed=pack,
        )

    def dequantize(self, code: MSECode) -> Tensor:
        idx = self._decode_idx(code)
        norms = code.norms.to(self.rotation.dtype)

        rotated_hat = self.codebook[idx]
        x_hat = rotated_hat @ self.rotation
        return norms.unsqueeze(-1) * x_hat

    def score(self, q: Tensor, code: MSECode) -> Tensor:
        """Approximate dot-product q · x_hat without explicitly reconstructing every vector.

        Expected shapes:
        - q:      [..., d]
        - code:   idx shape [..., T, packed_bytes] or [..., T, d] or [..., d]
                  norms shape [..., T] or [...]
        Returns:
        - scores: [..., T] or [...]
        """
        idx = self._decode_idx(code)
        norms = code.norms.to(self.rotation.dtype)
        rotated_hat = self.codebook[idx]  # [..., T, d] or [..., d]

        q_rot = q.to(self.rotation.dtype) @ self.rotation.T
        q_rot = _align_query(q_rot, rotated_hat)

        score = (rotated_hat * q_rot).sum(dim=-1)
        return norms * score

    def weighted_sum(self, weights: Tensor, code: MSECode) -> Tensor:
        """Compute sum_t weights_t * dequantized_value_t efficiently.

        This is useful for attention with MSE-quantized values:
            sum_t a_t * (norm_t * Π^T c[idx_t])
          = Π^T (sum_t a_t * norm_t * c[idx_t])

        Expected shapes:
        - weights: [..., T]
        - code idx / norms: [..., T, ...] / [..., T]
        Returns:
        - output: [..., d]
        """
        idx = self._decode_idx(code)
        if idx.ndim < 2:
            raise ValueError("weighted_sum expects a vector axis before the last dim")

        norms = code.norms.to(self.rotation.dtype)
        rotated_hat = self.codebook[idx]  # [..., T, d]
        acc = (weights.to(self.rotation.dtype).unsqueeze(-1) * norms.unsqueeze(-1) * rotated_hat).sum(dim=-2)
        return acc @ self.rotation


class TurboQuantProd(nn.Module):
    """TurboQuantProd from the paper.

    This is the two-stage inner-product-optimized variant:
    - stage 1: TurboQuantMSE with (bits - 1),
    - stage 2: 1-bit QJL on the residual.

    In practice for KV caches, a natural implementation choice is:
    - keys   -> TurboQuantProd
    - values -> TurboQuantMSE

    That mapping follows from the paper's objectives:
    keys are used through inner products (attention logits), while values are
    aggregated after softmax and care more directly about reconstruction error.
    """

    def __init__(
        self,
        dim: int,
        bits: int,
        *,
        rotation: Optional[Tensor] = None,
        projection: Optional[Tensor] = None,
        codebook: Optional[Tensor] = None,
        seed: Optional[int] = None,
        matrix_dtype: torch.dtype = torch.float32,
        stats_dtype: torch.dtype = torch.float16,
        codebook_grid_size: int = 65536,
    ) -> None:
        super().__init__()
        if bits < 1:
            raise ValueError("bits must be >= 1")
        self.dim = dim
        self.bits = bits
        self.mse_bits = max(bits - 1, 0)
        self.stats_dtype = stats_dtype
        self.eps = 1e-12
        self.qjl_scale = math.sqrt(math.pi / 2.0) / dim

        if rotation is None:
            rotation = make_random_orthogonal(dim, dtype=matrix_dtype, seed=seed)
        if projection is None:
            projection = make_random_gaussian(dim, dtype=matrix_dtype, seed=None if seed is None else seed + 1)
        if bits == 1:
            # Degenerate case: no MSE stage, only 1-bit QJL on the whole unit vector.
            if codebook is None:
                codebook = torch.empty(0, dtype=matrix_dtype)
        else:
            if codebook is None:
                codebook = solve_lloyd_max_beta(
                    dim, bits - 1, grid_size=codebook_grid_size
                ).to(dtype=matrix_dtype)

        self.register_buffer("rotation", rotation)
        self.register_buffer("projection", projection)
        self.register_buffer("codebook", codebook)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, bits={self.bits}, mse_bits={self.mse_bits}"

    def _decode_idx(self, code: ProdCode) -> Tensor:
        if self.bits == 1:
            shape = (*code.signs.shape[:-1], self.dim)
            return torch.zeros(shape, dtype=torch.int64, device=code.signs.device)
        if code.packed:
            return unpack_lowbit(code.idx, self.mse_bits, self.dim)
        return code.idx.to(torch.int64)

    def _decode_signs(self, code: ProdCode) -> Tensor:
        if code.packed:
            return unpack_signs(code.signs, self.dim, dtype=self.rotation.dtype)
        return code.signs.to(self.rotation.dtype)

    def _nearest_centroid_idx(self, rotated_unit: Tensor) -> Tensor:
        return (rotated_unit.unsqueeze(-1) - self.codebook).abs().argmin(dim=-1)

    @torch.no_grad()
    def quantize(self, x: Tensor, *, pack: bool = True) -> ProdCode:
        if x.shape[-1] != self.dim:
            raise ValueError(f"expected last dim {self.dim}, got {x.shape[-1]}")

        x = x.to(self.rotation.dtype)
        norms = torch.linalg.norm(x, dim=-1)
        unit = x / norms.clamp_min(self.eps).unsqueeze(-1)

        if self.bits == 1:
            idx = torch.zeros(*x.shape[:-1], self.dim, dtype=torch.int64, device=x.device)
            unit_mse_hat = torch.zeros_like(unit)
        else:
            rotated = unit @ self.rotation.T
            idx = self._nearest_centroid_idx(rotated).to(torch.int64)
            rotated_hat = self.codebook[idx]
            unit_mse_hat = rotated_hat @ self.rotation

        residual_unit = unit - unit_mse_hat
        signs = torch.sign(residual_unit @ self.projection.T)
        signs[signs == 0] = 1.0

        # Store gamma for the actual residual, not just the unit-vector residual.
        gamma = norms * torch.linalg.norm(residual_unit, dim=-1)

        idx_out = pack_lowbit(idx, self.mse_bits) if (pack and self.bits > 1) else idx
        signs_out = pack_signs(signs) if pack else signs

        return ProdCode(
            idx=idx_out,
            signs=signs_out,
            norms=norms.to(self.stats_dtype),
            gamma=gamma.to(self.stats_dtype),
            packed=pack,
        )

    def dequantize(self, code: ProdCode) -> Tensor:
        idx = self._decode_idx(code)
        signs = self._decode_signs(code)
        norms = code.norms.to(self.rotation.dtype)
        gamma = code.gamma.to(self.rotation.dtype)

        if self.bits == 1:
            mse = torch.zeros(*signs.shape[:-1], self.dim, dtype=self.rotation.dtype, device=signs.device)
        else:
            rotated_hat = self.codebook[idx]
            mse = norms.unsqueeze(-1) * (rotated_hat @ self.rotation)

        qjl = self.qjl_scale * gamma.unsqueeze(-1) * (signs @ self.projection)
        return mse + qjl

    def score(self, q: Tensor, code: ProdCode) -> Tensor:
        """Approximate q · x_hat directly from the compressed key.

        Using the paper's dequantization formulas and orthogonality of Π:
            x_hat = ||x|| * Π^T c[idx] + (sqrt(pi/2)/d) * gamma * S^T sign(...)
        so
            q · x_hat
              = ||x|| * <Π q, c[idx]> + (sqrt(pi/2)/d) * gamma * <S q, sign(...)>

        Expected shapes:
        - q:      [..., d]
        - code:   idx/signs shape [..., T, ...] or [..., ...]
        Returns:
        - scores: [..., T] or [...]
        """
        idx = self._decode_idx(code)
        signs = self._decode_signs(code)
        norms = code.norms.to(self.rotation.dtype)
        gamma = code.gamma.to(self.rotation.dtype)

        q = q.to(self.rotation.dtype)
        q_rot = q @ self.rotation.T
        q_proj = q @ self.projection.T

        q_rot = _align_query(q_rot, signs)
        q_proj = _align_query(q_proj, signs)

        if self.bits == 1:
            mse_score = torch.zeros_like(gamma)
        else:
            rotated_hat = self.codebook[idx]
            mse_score = norms * (rotated_hat * q_rot).sum(dim=-1)

        qjl_score = self.qjl_scale * gamma * (signs * q_proj).sum(dim=-1)
        return mse_score + qjl_score


def choose_outlier_channels(x_calib: Tensor, num_outliers: int) -> Tensor:
    """Simple calibration heuristic for mixed-precision channel splitting.

    The paper reports mixed-precision setups such as 32 of 128 channels at a
    higher bit-width and the rest at a lower bit-width. It does not specify the
    exact selection procedure in the extracted lines, so this helper is a
    practical engineering choice: pick channels with the largest mean absolute
    magnitude on a calibration set.
    """
    if x_calib.ndim != 2:
        raise ValueError("x_calib must have shape [N, d]")
    score = x_calib.abs().mean(dim=0)
    out = torch.topk(score, k=num_outliers, largest=True).indices
    out, _ = torch.sort(out)
    return out


def scatter_back(
    regular: Tensor,
    outlier: Tensor,
    outlier_idx: Tensor,
    dim: int,
) -> Tensor:
    """Merge regular/outlier channel tensors back into the full channel order."""
    out = torch.empty(*regular.shape[:-1], dim, dtype=regular.dtype, device=regular.device)
    mask = torch.ones(dim, dtype=torch.bool, device=regular.device)
    mask[outlier_idx] = False
    out[..., mask] = regular
    out[..., outlier_idx] = outlier
    return out


def self_test() -> Dict[str, float]:
    torch.manual_seed(0)
    device = "cpu"
    dim = 128

    # MSE sanity on unit vectors (the setting analyzed in the paper)
    tq_mse = TurboQuantMSE(dim, 3).to(device)
    x = torch.randn(2048, dim, device=device)
    x = x / x.norm(dim=-1, keepdim=True)
    code_mse = tq_mse.quantize(x, pack=True)
    x_hat = tq_mse.dequantize(code_mse)
    mse = (x - x_hat).square().sum(dim=-1).mean().item()

    # Weighted sum identity
    x_values = torch.randn(8, 17, dim, device=device)
    code_values = tq_mse.quantize(x_values, pack=True)
    w = torch.randn(8, 17, device=device)
    out_fast = tq_mse.weighted_sum(w, code_values)
    out_slow = (w.unsqueeze(-1) * tq_mse.dequantize(code_values)).sum(dim=-2)
    value_diff = (out_fast - out_slow).abs().max().item()

    # Prod direct score identity
    tq_prod = TurboQuantProd(dim, 3).to(device)
    keys = torch.randn(8, 23, dim, device=device)
    q = torch.randn(8, dim, device=device)
    code_keys = tq_prod.quantize(keys, pack=True)
    score_fast = tq_prod.score(q, code_keys)
    score_slow = (q.unsqueeze(-2) * tq_prod.dequantize(code_keys)).sum(dim=-1)
    score_diff = (score_fast - score_slow).abs().max().item()

    return {
        "mse_example": mse,
        "value_fast_minus_slow_max_abs": value_diff,
        "key_score_fast_minus_slow_max_abs": score_diff,
    }


if __name__ == "__main__":
    print(self_test())
