"""TQ-MSE-fast: GPU-native TurboQuant MSE implementation in PyTorch.

Reimplements the TurboQuant PolarQuant algorithm (Algorithm 1 from the paper)
entirely in PyTorch on GPU, with no NumPy or CPU round-trips.

This provides a fair speed comparison with GTQ-fast (gtq_fast.py), KIVI, and RTN,
which are all PyTorch GPU implementations.

Algorithm:
  1. Extract L2 norms, normalize to unit sphere
  2. Rotate via dense Haar-distributed rotation matrix (QR decomposition)
  3. Scalar quantize each coordinate to nearest MSE-optimal centroid
  4. Norm-correct the quantized rotated vector
  5. Inverse rotate
  6. Rescale by original norms
"""

import math
import torch
import numpy as np
from dataclasses import dataclass
from typing import Optional


def _optimal_centroids_torch(bit_width: int, d: int, device: torch.device) -> torch.Tensor:
    """Compute optimal MSE centroids as a torch tensor on device.

    Mirrors turboquant.codebook.optimal_centroids but returns GPU tensor.
    Uses Lloyd's algorithm on N(0, 1/d) for b >= 3.
    """
    from scipy import stats as sp_stats

    n_centroids = 1 << bit_width

    if bit_width == 1:
        c = math.sqrt(2.0 / (math.pi * d))
        return torch.tensor([-c, c], dtype=torch.float32, device=device)

    if bit_width == 2:
        vals = np.array([-1.51, -0.453, 0.453, 1.51]) / math.sqrt(d)
        return torch.tensor(vals, dtype=torch.float32, device=device)

    # For b >= 3, use Lloyd's algorithm on N(0, 1/d)
    sigma = 1.0 / math.sqrt(d)
    boundaries = sp_stats.norm.ppf(
        np.linspace(0, 1, n_centroids + 1)[1:-1], scale=sigma
    )
    centroids = np.zeros(n_centroids)

    def _cond_exp(sig, a, b):
        a_std = a / sig if np.isfinite(a) else a
        b_std = b / sig if np.isfinite(b) else b
        if not np.isfinite(a_std):
            prob = sp_stats.norm.cdf(b_std)
        elif not np.isfinite(b_std):
            prob = sp_stats.norm.sf(a_std)
        else:
            prob = sp_stats.norm.cdf(b_std) - sp_stats.norm.cdf(a_std)
        if prob < 1e-15:
            if np.isfinite(a) and not np.isfinite(b):
                return a + sig
            elif not np.isfinite(a) and np.isfinite(b):
                return b - sig
            elif np.isfinite(a) and np.isfinite(b):
                return (a + b) / 2.0
            else:
                return 0.0
        pdf_diff = sp_stats.norm.pdf(a_std) - sp_stats.norm.pdf(b_std)
        return sig * pdf_diff / prob

    centroids[0] = _cond_exp(sigma, -np.inf, boundaries[0])
    for i in range(1, n_centroids - 1):
        centroids[i] = _cond_exp(sigma, boundaries[i - 1], boundaries[i])
    centroids[-1] = _cond_exp(sigma, boundaries[-1], np.inf)

    for _ in range(100):
        boundaries = (centroids[:-1] + centroids[1:]) / 2.0
        centroids[0] = _cond_exp(sigma, -np.inf, boundaries[0])
        for i in range(1, n_centroids - 1):
            centroids[i] = _cond_exp(sigma, boundaries[i - 1], boundaries[i])
        centroids[-1] = _cond_exp(sigma, boundaries[-1], np.inf)

    centroids.sort()
    return torch.tensor(centroids, dtype=torch.float32, device=device)


def _random_rotation_dense_torch(d: int, seed: int, device: torch.device) -> torch.Tensor:
    """Generate Haar-distributed rotation matrix directly as a GPU tensor.

    Uses QR decomposition of a random Gaussian matrix, with sign correction
    to ensure det(Q) = +1 (proper rotation).
    """
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((d, d))
    Q, R = np.linalg.qr(G)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    Q = Q * signs[np.newaxis, :]
    sign, _ = np.linalg.slogdet(Q)
    if sign < 0:
        Q[:, 0] = -Q[:, 0]
    return torch.tensor(Q, dtype=torch.float32, device=device)


class TurboQuantMSE:
    """GPU-native TurboQuant MSE: dense rotation + optimal scalar quantization.

    All operations (norm extraction, rotation, quantization, dequantization)
    run entirely in PyTorch on the specified device. No NumPy, no CPU transfers
    in the hot path.

    Usage:
        tq = TurboQuantMSE(d=128, bit_width=3, device=torch.device('cuda:0'))

        # Round-trip (most common for KV cache compression benchmarks)
        x_hat = tq.quantize_dequantize(x)   # x: (batch, d) -> (batch, d)

        # Or separately
        indices, norms = tq.quantize(x)
        x_hat = tq.dequantize(indices, norms)
    """

    def __init__(self, d: int, bit_width: int, seed: int = 42,
                 norm_correction: bool = True,
                 device: Optional[torch.device] = None):
        self.d = d
        self.bit_width = bit_width
        self.n_centroids = 1 << bit_width
        self.norm_correction = norm_correction
        self.device = device or torch.device('cpu')

        # Precompute rotation matrix on device (done once at init, not in hot path)
        self.rotation = _random_rotation_dense_torch(d, seed, self.device)
        self.rotation_T = self.rotation.T.contiguous()

        # Precompute centroids and boundaries on device
        self.centroids = _optimal_centroids_torch(bit_width, d, self.device)
        self.boundaries = (self.centroids[:-1] + self.centroids[1:]) / 2.0

    def quantize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize a batch of vectors.

        Args:
            x: Input vectors, shape (batch, d) or (d,). Must be on self.device.

        Returns:
            (indices, norms) where:
                indices: integer centroid indices, shape same as input
                norms: L2 norms, shape (batch,) or scalar
        """
        single = x.ndim == 1
        if single:
            x = x.unsqueeze(0)

        # Extract norms
        norms = torch.norm(x, dim=1)  # (batch,)
        safe_norms = torch.where(norms > 0, norms, torch.ones_like(norms))
        x_normalized = x / safe_norms.unsqueeze(1)

        # Rotate: (batch, d) @ (d, d) -> (batch, d)
        y = x_normalized @ self.rotation_T

        # Nearest centroid via searchsorted on boundaries
        indices = torch.searchsorted(self.boundaries, y.contiguous())

        if single:
            return indices.squeeze(0), norms.squeeze(0)
        return indices, norms

    def dequantize(self, indices: torch.Tensor, norms: torch.Tensor) -> torch.Tensor:
        """Dequantize indices back to vectors.

        Args:
            indices: Integer centroid indices, shape (batch, d) or (d,).
            norms: Original L2 norms, shape (batch,) or scalar.

        Returns:
            Reconstructed vectors, same shape as original input.
        """
        single = indices.ndim == 1
        if single:
            indices = indices.unsqueeze(0)
            norms = norms.unsqueeze(0)

        # Look up centroids
        y_hat = self.centroids[indices]  # (batch, d)

        # Norm correction: re-normalize y_hat to unit norm
        if self.norm_correction:
            y_hat_norms = torch.norm(y_hat, dim=1, keepdim=True)
            y_hat_norms = torch.where(y_hat_norms > 1e-10, y_hat_norms,
                                       torch.ones_like(y_hat_norms))
            y_hat = y_hat / y_hat_norms

        # Inverse rotate: (batch, d) @ (d, d) -> (batch, d)
        x_hat_unit = y_hat @ self.rotation  # rotation_T.T = rotation

        # Rescale by original norms
        x_hat = x_hat_unit * norms.unsqueeze(1)

        if single:
            return x_hat.squeeze(0)
        return x_hat

    @torch.no_grad()
    def quantize_dequantize(self, x: torch.Tensor) -> torch.Tensor:
        """Full round-trip on device. x: (batch, d). Returns: (batch, d).

        This is the main entry point for benchmarking, equivalent to
        compress_decompress in baselines and GTQ.
        """
        single = x.ndim == 1
        if single:
            x = x.unsqueeze(0)

        # Extract norms
        norms = torch.norm(x, dim=1, keepdim=True)  # (batch, 1)
        safe_norms = torch.where(norms > 0, norms, torch.ones_like(norms))
        x_normalized = x / safe_norms

        # Rotate
        y = x_normalized @ self.rotation_T

        # Quantize: nearest centroid via searchsorted
        indices = torch.searchsorted(self.boundaries, y.contiguous())
        y_hat = self.centroids[indices]

        # Norm correction
        if self.norm_correction:
            y_hat_norms = torch.norm(y_hat, dim=1, keepdim=True)
            y_hat_norms = torch.where(y_hat_norms > 1e-10, y_hat_norms,
                                       torch.ones_like(y_hat_norms))
            y_hat = y_hat / y_hat_norms

        # Inverse rotate
        x_hat_unit = y_hat @ self.rotation

        # Rescale
        result = x_hat_unit * norms

        if single:
            return result.squeeze(0)
        return result

    def compress_decompress(self, x: torch.Tensor) -> torch.Tensor:
        """Alias for quantize_dequantize, matching baselines API."""
        return self.quantize_dequantize(x)


# ============================================================================
# TurboQuant FULL: Algorithm 2 = PolarQuant (b-1 bits) + QJL (1 bit residual)
# ============================================================================
#
# The paper's Algorithm 2 for inner-product preservation: spend (b-1) bits on
# MSE-optimal scalar quant of the rotated unit vector, then add a 1-bit QJL
# (Quantized Johnson–Lindenstrauss) sign code on the residual to remove the
# 2/π bias. Total b bits per coordinate.
#
# This class verifies the empirical claim that the QJL variant actually HURTS
# V-cache quality despite its theoretical superiority on inner products.

QJL_CONST_TORCH = math.sqrt(math.pi / 2.0)


def _qjl_projection_torch(d: int, seed: int, device: torch.device) -> torch.Tensor:
    """Random Gaussian projection matrix S ∈ R^{d×d} for QJL."""
    rng = np.random.default_rng(seed)
    S = rng.standard_normal((d, d))
    return torch.tensor(S, dtype=torch.float32, device=device)


@dataclass(frozen=True)
class TurboQuantProdState:
    mse_indices: torch.Tensor
    qjl_signs: torch.Tensor
    norms: torch.Tensor
    residual_norms: torch.Tensor
    original_shape: tuple[int, ...]
    metadata: dict


class TurboQuantFull:
    """GPU-native TurboQuant FULL: PolarQuant at (b-1) bits + QJL at 1 bit.

    Two stages:
      1. Rotate x to y = R · (x / ||x||) ∈ unit sphere.
      2. Quantize y at (b-1) bits MSE-optimal scalar -> ŷ_mse, residual r = y - ŷ_mse.
      3. QJL on r: signs = sign(S · r), reconstruct r̂ = (√(π/2) / d) · S^T signs · ||r||.
      4. ŷ = ŷ_mse + r̂; x̂ = ŷ · R^{-1} · ||x||.

    For bit_width = b, the encoded record per vector contains:
      - mse indices: d × (b-1) bits
      - qjl signs:   d × 1 bit
      - vector norm: 1 fp16
      - residual norm: 1 fp16
    matching the bit budget b per coordinate (excluding norm overhead).

    This unaccelerated implementation reconstructs fp tensors for quality
    validation. It is not a packed KV cache and does not provide speedups.
    """

    def __init__(self, d: int, bit_width: int, seed: int = 42,
                 qjl_seed: Optional[int] = None,
                 norm_correction: bool = True,
                 device: Optional[torch.device] = None):
        assert bit_width >= 2, f"bit_width must be >=2, got {bit_width}"
        self.d = d
        self.bit_width = bit_width
        self.total_nominal_bits = bit_width
        self.mse_bits = bit_width - 1
        self.qjl_bits = 1
        assert self.mse_bits == bit_width - 1
        self.norm_correction = norm_correction
        self.device = device or torch.device('cpu')
        self.seed = seed
        self.qjl_seed = seed + 1000 if qjl_seed is None else qjl_seed

        # Stage-1 rotation R (same as TurboQuantMSE)
        self.rotation = _random_rotation_dense_torch(d, seed, self.device)
        self.rotation_T = self.rotation.T.contiguous()

        # Stage-1 centroids at (b-1) bits.
        self.n_centroids = 1 << self.mse_bits
        self.centroids = _optimal_centroids_torch(self.mse_bits, d, self.device)
        self.boundaries = (self.centroids[:-1] + self.centroids[1:]) / 2.0

        # Stage-2 QJL projection (separate seed so it's uncorrelated with R)
        self.qjl_S = _qjl_projection_torch(d, self.qjl_seed, self.device)
        self.qjl_S_T = self.qjl_S.T.contiguous()
        self.qjl_const = QJL_CONST_TORCH / d

    def _flatten(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
        original_shape = tuple(x.shape)
        if not original_shape or original_shape[-1] != self.d:
            raise ValueError(f"last dimension {original_shape[-1] if original_shape else None} != d={self.d}")
        return x.reshape(-1, self.d), original_shape

    def _metadata(self, original_shape: tuple[int, ...]) -> dict:
        return {
            "quantizer": "TurboQuant-Prod",
            "total_nominal_bits": self.total_nominal_bits,
            "mse_bits": self.mse_bits,
            "qjl_bits": self.qjl_bits,
            "rotation_dim": self.d,
            "qjl_projection_dim": self.qjl_S.shape[1],
            "original_shape": original_shape,
            "padding": 0,
            "seed": self.seed,
            "qjl_seed": self.qjl_seed,
            "simulation_mode": "fp_reconstruct_not_packed_cache",
            "qjl_sign_values": "-1,+1",
        }

    @torch.no_grad()
    def prod_quantize(self, x: torch.Tensor) -> TurboQuantProdState:
        flat, original_shape = self._flatten(x.float())

        norms = torch.norm(flat, dim=1, keepdim=True)
        safe_norms = torch.where(norms > 0, norms, torch.ones_like(norms))
        x_normalized = flat / safe_norms

        y = x_normalized @ self.rotation_T
        mse_indices = torch.searchsorted(self.boundaries, y.contiguous())
        y_hat_mse = self.centroids[mse_indices]
        if self.norm_correction:
            yh_norms = torch.norm(y_hat_mse, dim=1, keepdim=True)
            yh_norms = torch.where(yh_norms > 1e-10, yh_norms,
                                   torch.ones_like(yh_norms))
            y_hat_mse = y_hat_mse / yh_norms

        residual = y - y_hat_mse
        residual_proj = residual @ self.qjl_S_T
        qjl_signs = torch.sign(residual_proj)
        qjl_signs = torch.where(qjl_signs == 0, torch.ones_like(qjl_signs),
                                qjl_signs)
        residual_norms = torch.norm(residual, dim=1, keepdim=True)

        return TurboQuantProdState(
            mse_indices=mse_indices,
            qjl_signs=qjl_signs.to(torch.int8),
            norms=norms,
            residual_norms=residual_norms,
            original_shape=original_shape,
            metadata=self._metadata(original_shape),
        )

    @torch.no_grad()
    def _mse_reconstruct_rotated(self, state: TurboQuantProdState) -> torch.Tensor:
        y_hat_mse = self.centroids[state.mse_indices]
        if self.norm_correction:
            yh_norms = torch.norm(y_hat_mse, dim=1, keepdim=True)
            yh_norms = torch.where(yh_norms > 1e-10, yh_norms,
                                   torch.ones_like(yh_norms))
            y_hat_mse = y_hat_mse / yh_norms
        return y_hat_mse

    @torch.no_grad()
    def prod_reconstruct(self, state: TurboQuantProdState) -> torch.Tensor:
        y_hat_mse = self._mse_reconstruct_rotated(state)
        signs = state.qjl_signs.to(torch.float32)
        r_hat_unit = signs @ self.qjl_S * self.qjl_const
        r_hat = r_hat_unit * state.residual_norms.float()
        y_hat = y_hat_mse + r_hat
        result = (y_hat @ self.rotation) * state.norms.float()
        return result.reshape(state.original_shape)

    @torch.no_grad()
    def prod_inner_product_estimate(self, query: torch.Tensor,
                                    state: TurboQuantProdState) -> torch.Tensor:
        q_flat, query_shape = self._flatten(query.float())
        if query_shape != state.original_shape:
            raise ValueError(f"query shape {query_shape} != key shape {state.original_shape}")
        y_hat_mse = self._mse_reconstruct_rotated(state)
        key_mse_hat = (y_hat_mse @ self.rotation) * state.norms.float()
        signs = state.qjl_signs.to(torch.float32)
        r_hat_unit = signs @ self.qjl_S * self.qjl_const
        residual_hat = (r_hat_unit @ self.rotation) * (
            state.residual_norms.float() * state.norms.float())
        return (q_flat * key_mse_hat).sum(dim=1) + (
            q_flat * residual_hat).sum(dim=1)

    @torch.no_grad()
    def quantize_dequantize(self, x: torch.Tensor) -> torch.Tensor:
        """Full Alg-2 round-trip. x: (..., d). Returns (..., d)."""
        return self.prod_reconstruct(self.prod_quantize(x))

    def compress_decompress(self, x: torch.Tensor) -> torch.Tensor:
        return self.quantize_dequantize(x)


def prod_quantize(quantizer: TurboQuantFull, x: torch.Tensor) -> TurboQuantProdState:
    return quantizer.prod_quantize(x)


def prod_reconstruct(quantizer: TurboQuantFull,
                     state: TurboQuantProdState) -> torch.Tensor:
    return quantizer.prod_reconstruct(state)


def prod_inner_product_estimate(quantizer: TurboQuantFull, query: torch.Tensor,
                                compressed_key: TurboQuantProdState) -> torch.Tensor:
    return quantizer.prod_inner_product_estimate(query, compressed_key)


class OutlierAwareTurboQuantMSE:
    """Artifact-recovered OA TurboQuant-MSE K3.5 simulation for one layer.

    This is a floating-point reconstruction simulation. It splits original
    pre-RoPE K channels per KV head, applies independent TurboQuantMSE
    instances to the 32 outlier and 96 normal channels, then scatters the
    reconstructed subvectors back to the original channel order.
    """

    method_name = "Artifact-recovered Outlier-Aware TurboQuant-MSE K3.5 / V2"
    provenance = "based on recovered/reported artifact specification"

    def __init__(self, layer_idx: int, num_kv_heads: int, head_dim: int,
                 outlier_indices, outlier_bits: int = 4, normal_bits: int = 3,
                 base_seed: int = 42, device: Optional[torch.device] = None,
                 quantizer_cls=None):
        self.layer_idx = int(layer_idx)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.outlier_bits = int(outlier_bits)
        self.normal_bits = int(normal_bits)
        self.base_seed = int(base_seed)
        self.device = torch.device("cpu") if device is None else torch.device(device)
        self.quantizer_cls = TurboQuantMSE if quantizer_cls is None else quantizer_cls

        layer_indices = self._extract_layer_indices(outlier_indices)
        self.outlier_indices = []
        self.normal_indices = []
        self.outlier_quantizers = []
        self.normal_quantizers = []
        for head_idx in range(self.num_kv_heads):
            top = self._validate_head_indices(layer_indices[head_idx], head_idx)
            top_set = set(top)
            remaining = [i for i in range(self.head_dim) if i not in top_set]
            if len(remaining) != self.head_dim - len(top):
                raise ValueError(
                    f"layer {self.layer_idx} head {head_idx}: bad remaining split")
            outlier_seed = self.base_seed + self.layer_idx * 10000 + head_idx * 10 + 1
            normal_seed = self.base_seed + self.layer_idx * 10000 + head_idx * 10 + 2
            self.outlier_indices.append(torch.tensor(top, dtype=torch.long,
                                                     device=self.device))
            self.normal_indices.append(torch.tensor(remaining, dtype=torch.long,
                                                    device=self.device))
            self.outlier_quantizers.append(self.quantizer_cls(
                d=len(top), bit_width=self.outlier_bits, seed=outlier_seed,
                device=self.device))
            self.normal_quantizers.append(self.quantizer_cls(
                d=len(remaining), bit_width=self.normal_bits, seed=normal_seed,
                device=self.device))

    def _extract_layer_indices(self, outlier_indices):
        if isinstance(outlier_indices, dict) and "per_layer_head" in outlier_indices:
            layer_entries = {
                int(e["kv_head"]): list(e["top_indices"])
                for e in outlier_indices["per_layer_head"]
                if int(e["layer"]) == self.layer_idx
            }
        elif isinstance(outlier_indices, dict):
            layer = outlier_indices.get(str(self.layer_idx), outlier_indices.get(self.layer_idx))
            if layer is None:
                raise ValueError(f"missing outlier indices for layer {self.layer_idx}")
            layer_entries = {
                int(k): list(v.get("top_indices", v) if isinstance(v, dict) else v)
                for k, v in layer.items()
            }
        else:
            layer = outlier_indices[self.layer_idx]
            layer_entries = {
                head_idx: list(values)
                for head_idx, values in enumerate(layer)
            }
        missing = [h for h in range(self.num_kv_heads) if h not in layer_entries]
        if missing:
            raise ValueError(f"missing outlier indices for layer {self.layer_idx} heads {missing}")
        return layer_entries

    def _validate_head_indices(self, values, head_idx: int) -> list[int]:
        top = [int(v) for v in values]
        if len(top) != 32:
            raise ValueError(
                f"layer {self.layer_idx} head {head_idx}: expected 32 outlier indices, got {len(top)}")
        if len(set(top)) != len(top):
            raise ValueError(f"layer {self.layer_idx} head {head_idx}: duplicate outlier indices")
        bad = [v for v in top if v < 0 or v >= self.head_dim]
        if bad:
            raise ValueError(
                f"layer {self.layer_idx} head {head_idx}: outlier indices out of range {bad[:5]}")
        if self.head_dim != 128:
            raise ValueError(f"expected head_dim=128 for recovered artifact, got {self.head_dim}")
        return top

    def _reshape_to_kv(self, x: torch.Tensor):
        original_shape = tuple(x.shape)
        if x.ndim >= 2 and x.shape[-2:] == (self.num_kv_heads, self.head_dim):
            return x.float().reshape(-1, self.num_kv_heads, self.head_dim), original_shape, "kv_last"
        if x.ndim >= 1 and x.shape[-1] == self.num_kv_heads * self.head_dim:
            kv = x.float().reshape(*x.shape[:-1], self.num_kv_heads, self.head_dim)
            return kv.reshape(-1, self.num_kv_heads, self.head_dim), original_shape, "projection"
        if x.ndim >= 3 and x.shape[-3] == self.num_kv_heads and x.shape[-1] == self.head_dim:
            moved = x.float().movedim(-3, -2).contiguous()
            return moved.reshape(-1, self.num_kv_heads, self.head_dim), original_shape, "kv_head_major"
        raise ValueError(
            f"cannot interpret shape {original_shape} as K with "
            f"num_kv_heads={self.num_kv_heads}, head_dim={self.head_dim}")

    def _restore_shape(self, rec: torch.Tensor, original_shape: tuple[int, ...],
                       layout: str) -> torch.Tensor:
        if layout == "kv_last":
            return rec.reshape(original_shape)
        if layout == "projection":
            return rec.reshape(*original_shape[:-1],
                               self.num_kv_heads * self.head_dim)
        if layout == "kv_head_major":
            kv_last = rec.reshape(*original_shape[:-3], original_shape[-2],
                                  self.num_kv_heads, self.head_dim)
            return kv_last.movedim(-2, -3).contiguous()
        raise AssertionError(f"unknown layout {layout}")

    @torch.no_grad()
    def quantize_dequantize(self, x: torch.Tensor) -> torch.Tensor:
        flat, original_shape, layout = self._reshape_to_kv(x)
        rec = torch.empty_like(flat)
        for head_idx in range(self.num_kv_heads):
            head = flat[:, head_idx, :]
            out_idx = self.outlier_indices[head_idx]
            norm_idx = self.normal_indices[head_idx]
            outlier_sub = head.index_select(-1, out_idx)
            normal_sub = head.index_select(-1, norm_idx)
            rec_head = torch.empty_like(head)
            rec_head.index_copy_(
                -1, out_idx,
                self.outlier_quantizers[head_idx].compress_decompress(outlier_sub))
            rec_head.index_copy_(
                -1, norm_idx,
                self.normal_quantizers[head_idx].compress_decompress(normal_sub))
            rec[:, head_idx, :] = rec_head
        return self._restore_shape(rec, original_shape, layout).to(x.dtype)

    def compress_decompress(self, x: torch.Tensor) -> torch.Tensor:
        return self.quantize_dequantize(x)

    def metadata(self) -> dict:
        return {
            "method_name": self.method_name,
            "specification_provenance": self.provenance,
            "official_reproduction": False,
            "simulation_mode": "pre-RoPE FP reconstruction simulation",
            "packed_kv_cache": False,
            "fused_kernel": False,
            "speedup_or_real_memory_reduction_claim": False,
            "layer_idx": self.layer_idx,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "indices_scope": "per-layer/per-KV-head static",
            "calibration_position": "pre-RoPE",
            "evaluation_position": "pre-RoPE",
            "outlier_bits": self.outlier_bits,
            "normal_bits": self.normal_bits,
            "outlier_channels": 32,
            "normal_channels": self.head_dim - 32,
            "key_nominal_bits_per_channel": 3.5,
            "key_simulated_bits_including_norms": 3.5,
            "base_seed": self.base_seed,
        }
