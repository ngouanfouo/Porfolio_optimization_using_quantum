"""
qubo_builder.py
===============
QUBO formulation for portfolio optimization following:

    Palmer et al., "Quantum Portfolio Optimization with Investment Bands
    and Target Volatility", arXiv:2106.06735v4 (2021).

Equation references in comments correspond to the paper's numbering.

Public API
----------
QUBOBuilder(mu, sigma, K, omega_min, omega_max, num_bits)
    .build(gamma, rho, mu_vol, sigma_target, k) -> (Q, offset, meta)

decode_solution(binary_vec, meta) -> omega          # fractional weights
portfolio_stats(omega, mu, sigma) -> (ret, vol)     # annualised by caller
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class AssetEncoding:
    """
    Stores the bit-encoding parameters for a single asset n.

    Attributes
    ----------
    n : int
        Asset index.
    omega_min : float
        Minimum fractional allocation (Eq. 4).
    omega_max : float
        Maximum fractional allocation (Eq. 4).
    num_bits : int
        Number of bits N_{n,q} used for this asset (user-supplied or
        auto-computed to satisfy Eq. 7).
    M : float
        Remainder coefficient for the final bit (Eq. 6).
    bit_offset : int
        Starting column index of this asset's bits inside the global
        binary decision-variable vector x.
    """
    n: int
    omega_min: float
    omega_max: float
    num_bits: int
    M: float
    bit_offset: int


@dataclass
class QUBOMetadata:
    """
    Everything needed to decode a solver's binary solution back into
    portfolio weights, plus diagnostics.
    """
    num_assets: int
    K: float
    encodings: list[AssetEncoding]
    total_bits: int
    # Lagrange multipliers actually used in this build
    gamma: float
    rho: float
    mu_vol: float
    sigma_target: float
    k: np.ndarray  # linear weights for volatility linearisation (Eq. 10)


# ---------------------------------------------------------------------------
# Core class
# ---------------------------------------------------------------------------

class QUBOBuilder:
    """
    Constructs the QUBO matrix Q for portfolio optimisation.

    The cost function assembled here is (paper Eq. 3 + Eq. 9):

        H = -μᵀω  +  (γ/2) ωᵀΣω  +  ρ(Σ_n ω_n - 1)²
                   +  μ_vol (kᵀΣω - σ²_target)²          [Eq. 9]

    where ω is expressed in terms of binary variables via the shift
    (Eq. 5) and bit-encoding (Eq. 6) transforms, making H a degree-2
    polynomial in x ∈ {0,1}^d.

    Parameters
    ----------
    mu : array-like, shape (N,)
        Expected log-returns for each asset.
    sigma : array-like, shape (N, N)
        Covariance matrix.
    K : float
        Total capital invested (integer units, e.g. 100).
    omega_min : float or array-like, shape (N,)
        Per-asset minimum fractional allocation.  A scalar broadcasts.
    omega_max : float or array-like, shape (N,)
        Per-asset maximum fractional allocation.  A scalar broadcasts.
    num_bits : int or array-like of int, shape (N,)
        Bit depth N_{n,q} per asset.  Default 4 (16 allocation levels).
        Pass an int to use the same depth for all assets.  The builder
        will raise if Eq. 7 is violated for any asset.
    """

    def __init__(
        self,
        mu: np.ndarray,
        sigma: np.ndarray,
        K: float,
        omega_min: float | np.ndarray = 0.0,
        omega_max: float | np.ndarray = 1.0,
        num_bits: int | np.ndarray = 4,
    ) -> None:
        self.mu = np.asarray(mu, dtype=float)
        self.sigma = np.asarray(sigma, dtype=float)
        self.N = len(self.mu)
        self.K = float(K)

        # Broadcast scalar bounds to per-asset arrays
        self.omega_min = np.broadcast_to(np.asarray(omega_min, dtype=float), (self.N,)).copy()
        self.omega_max = np.broadcast_to(np.asarray(omega_max, dtype=float), (self.N,)).copy()
        self._num_bits_input = np.broadcast_to(np.asarray(num_bits, dtype=int), (self.N,)).copy()

        self._validate_inputs()
        self._encodings = self._build_encodings()

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    @property
    def total_bits(self) -> int:
        """Total length of the binary decision-variable vector x."""
        return sum(e.num_bits for e in self._encodings)

    def default_linear_weights(self) -> np.ndarray:
        """
        Returns the uniform linear-weight vector k (paper Eq. 10):

            k_n = 1/N  for all n.

        This is the recommended starting point for the target-volatility
        linearisation.  Tune if the constraint is not tight enough.
        """
        return np.full(self.N, 1.0 / self.N)

    # ------------------------------------------------------------------
    # Main build method
    # ------------------------------------------------------------------

    def build(
        self,
        gamma: float = 1.0,
        rho: float = 1.0,
        mu_vol: float = 0.0,
        sigma_target: float = 0.0,
        k: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, float, QUBOMetadata]:
        """
        Assemble and return the QUBO matrix.

        Parameters
        ----------
        gamma : float
            Risk-aversion coefficient (Eq. 2).  Higher → risk penalised more.
        rho : float
            Lagrange multiplier for the budget-normalisation constraint
            Σ_n ω_n = 1 (Eq. 3).
        mu_vol : float
            Lagrange multiplier for the target-volatility constraint (Eq. 9).
            Set to 0 to disable.
        sigma_target : float
            Target portfolio volatility σ_target (Eq. 9).  Only used when
            mu_vol > 0.
        k : array-like of shape (N,), optional
            Linear weights for volatility linearisation (Eq. 9 / Eq. 10).
            Defaults to uniform 1/N if not supplied.

        Returns
        -------
        Q : ndarray, shape (d, d)
            Upper-triangular QUBO matrix (diagonal + above).  The solver
            minimises xᵀQx.
        offset : float
            Constant term in H that does not affect optimisation but is
            needed for energy reconstruction.
        meta : QUBOMetadata
            Encoding parameters for decoding solver output.
        """
        if k is None:
            k = self.default_linear_weights()
        k = np.asarray(k, dtype=float)

        d = self.total_bits
        Q = np.zeros((d, d))
        offset = 0.0

        # Precompute the linear map  ω = A x + b
        # where A is (N, d) and b is (N,) — the shift from investment bands.
        A, b = self._build_linear_map()

        # ------------------------------------------------------------------
        # Term 1: Return  H_ret = -μᵀω = -μᵀ(Ax + b)
        #   Linear in x  →  contributes to Q diagonal only
        # ------------------------------------------------------------------
        linear_ret = -self.mu @ A          # shape (d,)
        offset += float(-self.mu @ b)
        for i in range(d):
            Q[i, i] += linear_ret[i]

        # ------------------------------------------------------------------
        # Term 2: Risk  H_risk = (γ/2) ωᵀΣω = (γ/2)(Ax+b)ᵀΣ(Ax+b)
        #
        #   = (γ/2)[ xᵀ(AᵀΣA)x  +  2bᵀΣAx  +  bᵀΣb ]
        # ------------------------------------------------------------------
        sigma_A = self.sigma @ A           # (N, d)
        ATSA = A.T @ sigma_A               # (d, d)  symmetric
        bTSA = b @ sigma_A                 # (d,)

        # Quadratic part — fold upper triangle (x_i x_j = x_j x_i for QUBO)
        risk_quad = (gamma / 2.0) * ATSA
        _add_symmetric_to_upper(Q, risk_quad)

        # Linear part
        linear_risk = gamma * bTSA
        for i in range(d):
            Q[i, i] += linear_risk[i]

        # Constant part
        offset += float((gamma / 2.0) * (b @ self.sigma @ b))

        # ------------------------------------------------------------------
        # Term 3: Budget constraint  H_budget = ρ(Σ_n ω_n - 1)²
        #
        #   Let s = Σ_n ω_n = 1ᵀ(Ax + b) = (1ᵀA)x + 1ᵀb
        #   Define  c = 1ᵀA  (shape d,),  d_const = 1ᵀb - 1
        #
        #   H_budget = ρ(cx + d_const)² = ρ[cᵀc·xx + 2d_const·cx + d_const²]
        # ------------------------------------------------------------------
        ones = np.ones(self.N)
        c = ones @ A                       # (d,)   linear coefficients
        d_const = float(ones @ b) - 1.0   # scalar

        budget_quad = rho * np.outer(c, c)
        _add_symmetric_to_upper(Q, budget_quad)

        linear_budget = 2.0 * rho * d_const * c
        for i in range(d):
            Q[i, i] += linear_budget[i]

        offset += rho * d_const ** 2

        # ------------------------------------------------------------------
        # Term 4: Target volatility  H_vol = μ_vol(kᵀΣω - σ²_target)²  [Eq. 9]
        #
        #   kᵀΣω = kᵀΣ(Ax + b) = (kᵀΣA)x + kᵀΣb
        #   Let  v = kᵀΣA  (shape d,),  v0 = kᵀΣb - σ²_target
        #
        #   H_vol = μ_vol(vx + v0)² = μ_vol[vvᵀ·xx + 2v0·vx + v0²]
        # ------------------------------------------------------------------
        if mu_vol != 0.0:
            kS = k @ self.sigma             # (N,)   kᵀΣ
            v = kS @ A                      # (d,)
            v0 = float(kS @ b) - sigma_target ** 2

            vol_quad = mu_vol * np.outer(v, v)
            _add_symmetric_to_upper(Q, vol_quad)

            linear_vol = 2.0 * mu_vol * v0 * v
            for i in range(d):
                Q[i, i] += linear_vol[i]

            offset += mu_vol * v0 ** 2

        # QUBO convention: keep upper triangle only, fold diagonal in place
        Q = _to_upper_triangular(Q)

        meta = QUBOMetadata(
            num_assets=self.N,
            K=self.K,
            encodings=self._encodings,
            total_bits=d,
            gamma=gamma,
            rho=rho,
            mu_vol=mu_vol,
            sigma_target=sigma_target,
            k=k,
        )
        return Q, offset, meta

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _validate_inputs(self) -> None:
        if self.mu.shape != (self.N,):
            raise ValueError("mu must be 1-D with length N.")
        if self.sigma.shape != (self.N, self.N):
            raise ValueError("sigma must be square with shape (N, N).")
        if not np.allclose(self.sigma, self.sigma.T, atol=1e-8):
            warnings.warn("sigma is not symmetric — symmetrising.", stacklevel=3)
            self.sigma = (self.sigma + self.sigma.T) / 2.0
        if np.any(self.omega_min < 0) or np.any(self.omega_max > 1):
            raise ValueError("omega_min/max must be in [0, 1].")
        if np.any(self.omega_min >= self.omega_max):
            raise ValueError("omega_min must be strictly less than omega_max for every asset.")
        if self.K <= 0:
            raise ValueError("K (total capital) must be positive.")

    def _build_encodings(self) -> list[AssetEncoding]:
        """
        Constructs per-asset encoding parameters (Eqs. 6 & 7).

        For each asset n:
            M_n = K(ω_max_n - ω_min_n) - (2^(N_{n,q}-1) - 1)

        Raises if the user-supplied num_bits violates Eq. 7.
        """
        encodings = []
        bit_offset = 0

        for n in range(self.N):
            w_min = self.omega_min[n]
            w_max = self.omega_max[n]
            Nnq = int(self._num_bits_input[n])

            # Eq. 7: 2^(N-1) - 1 ≤ K(ω_max - ω_min)
            band = self.K * (w_max - w_min)
            min_bits = math.ceil(math.log2(band + 1)) + 1  # smallest N s.t. Eq.7 holds
            if Nnq < min_bits:
                raise ValueError(
                    f"Asset {n}: num_bits={Nnq} violates Eq. 7.  "
                    f"Need at least {min_bits} bits for K={self.K}, "
                    f"omega_min={w_min}, omega_max={w_max}."
                )

            # M from Eq. 6
            M = band - (2 ** (Nnq - 1) - 1)

            encodings.append(AssetEncoding(
                n=n,
                omega_min=w_min,
                omega_max=w_max,
                num_bits=Nnq,
                M=M,
                bit_offset=bit_offset,
            ))
            bit_offset += Nnq

        return encodings

    def _build_linear_map(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns (A, b) such that  ω = A x + b,  where:

            b_n = ω_min_n                           (shift, Eq. 5)

            A[n, bit_offset_n + q] = 2^q / K       for q = 0 … N_{n,q}-2
            A[n, bit_offset_n + N_{n,q}-1] = M_n/K (last bit, Eq. 6)

        All other entries of A are zero.
        """
        d = self.total_bits
        A = np.zeros((self.N, d))
        b = self.omega_min.copy()

        for enc in self._encodings:
            n = enc.n
            off = enc.bit_offset
            Nnq = enc.num_bits

            # Regular power-of-two bits  q = 0 … N-2
            for q in range(Nnq - 1):
                A[n, off + q] = (2 ** q) / self.K

            # Final bit uses M  (Eq. 6)
            A[n, off + Nnq - 1] = enc.M / self.K

        return A, b


# ---------------------------------------------------------------------------
# Decoding utilities
# ---------------------------------------------------------------------------

def decode_solution(
    binary_vec: np.ndarray,
    meta: QUBOMetadata,
) -> np.ndarray:
    """
    Convert a binary solution vector x ∈ {0,1}^d back into fractional
    portfolio weights ω ∈ ℝ^N using the encoding stored in meta.

    Parameters
    ----------
    binary_vec : array-like of int, shape (d,)
        Binary decision variables returned by the solver.
    meta : QUBOMetadata
        Metadata object returned by QUBOBuilder.build().

    Returns
    -------
    omega : ndarray, shape (N,)
        Fractional portfolio weights.  These sum to approximately 1 when
        the budget constraint is satisfied.
    """
    x = np.asarray(binary_vec, dtype=float)
    if x.shape != (meta.total_bits,):
        raise ValueError(
            f"binary_vec has length {len(x)}, expected {meta.total_bits}."
        )

    omega = np.zeros(meta.num_assets)
    for enc in meta.encodings:
        n = enc.n
        off = enc.bit_offset
        Nnq = enc.num_bits

        # ω̃_n = (1/K)(Σ_{q=0}^{N-2} 2^q x_{n,q}  +  M x_{n,N-1})  [Eq. 6]
        omega_tilde = 0.0
        for q in range(Nnq - 1):
            omega_tilde += (2 ** q) * x[off + q]
        omega_tilde += enc.M * x[off + Nnq - 1]
        omega_tilde /= meta.K

        # ω_n = ω_min_n + ω̃_n  [Eq. 5]
        omega[n] = enc.omega_min + omega_tilde

    return omega


def portfolio_stats(
    omega: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
) -> tuple[float, float]:
    """
    Compute portfolio expected return and volatility.

    Parameters
    ----------
    omega : array-like, shape (N,)
        Fractional weights (should sum to ~1).
    mu : array-like, shape (N,)
        Per-asset expected returns (same frequency as sigma).
    sigma : array-like, shape (N, N)
        Covariance matrix (same frequency as mu).

    Returns
    -------
    expected_return : float
    volatility : float
        Both in the same units as mu and sigma (e.g. daily or annual).
        Multiply by sqrt(252) / 252 externally to annualise.
    """
    omega = np.asarray(omega, dtype=float)
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)

    expected_return = float(mu @ omega)
    variance = float(omega @ sigma @ omega)
    volatility = math.sqrt(max(variance, 0.0))   # guard against tiny negatives
    return expected_return, volatility


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _add_symmetric_to_upper(Q: np.ndarray, M: np.ndarray) -> None:
    """
    Add a symmetric matrix M into the upper-triangular part of Q.
    Off-diagonal entries are doubled (both (i,j) and (j,i) → Q[i,j]).
    Diagonal entries are added as-is.
    """
    d = Q.shape[0]
    for i in range(d):
        Q[i, i] += M[i, i]
        for j in range(i + 1, d):
            Q[i, j] += M[i, j] + M[j, i]


def _to_upper_triangular(Q: np.ndarray) -> np.ndarray:
    """
    Collapse a full symmetric Q into strict upper-triangular form:
    off-diagonal lower entries are folded into the upper triangle.
    Diagonal is preserved.
    """
    d = Q.shape[0]
    U = np.zeros_like(Q)
    for i in range(d):
        U[i, i] = Q[i, i]
        for j in range(i + 1, d):
            U[i, j] = Q[i, j] + Q[j, i]
    return U
