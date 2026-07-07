"""
solvers.py
==========
Three solver backends for the QUBO matrix produced by QUBOBuilder.

Each solver accepts the same arguments and returns the same structure
(SolverResult), so the main notebook can swap backends with one line.

Backends
--------
ClassicalSolver   — exact brute-force (≤20 bits) or scipy minimize
QAOASolver        — Qiskit QAOA via qiskit-algorithms
DWaveSolver       — D-Wave Leap via dwave-ocean-sdk

Usage
-----
    from src.solvers import ClassicalSolver, QAOASolver, DWaveSolver
    from src.qubo_builder import decode_solution, portfolio_stats

    result = ClassicalSolver().solve(Q, offset, meta)
    omega  = decode_solution(result.best_sample, meta)
    ret, vol = portfolio_stats(omega, mu, sigma)
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from src.qubo_builder import QUBOMetadata, decode_solution, portfolio_stats


# ---------------------------------------------------------------------------
# Shared result dataclass
# ---------------------------------------------------------------------------

@dataclass
class SolverResult:
    """
    Uniform return type for every backend.

    Attributes
    ----------
    best_sample : ndarray of int, shape (d,)
        Best binary solution vector found.
    best_energy : float
        QUBO energy  xᵀQx + offset  for the best sample.
    solve_time_s : float
        Wall-clock solver time in seconds.
    backend : str
        Human-readable backend name.
    num_reads : int
        Number of samples evaluated (1 for classical exact, ≥1 for others).
    all_samples : list[ndarray], optional
        All samples returned by the solver (D-Wave / QAOA).
    all_energies : list[float], optional
        Energies for all samples.
    extra : dict
        Backend-specific metadata (e.g. QAOA circuit depth, D-Wave timing).
    """
    best_sample: np.ndarray
    best_energy: float
    solve_time_s: float
    backend: str
    num_reads: int = 1
    all_samples: list[np.ndarray] = field(default_factory=list)
    all_energies: list[float] = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def summary(self, mu: np.ndarray, sigma: np.ndarray) -> str:
        """Pretty-print result with decoded portfolio stats."""
        omega = decode_solution(self.best_sample, self._meta)
        ret, vol = portfolio_stats(omega, mu, sigma)
        lines = [
            f"Backend      : {self.backend}",
            f"Best energy  : {self.best_energy:.6f}",
            f"Solve time   : {self.solve_time_s:.2f}s",
            f"Budget sum   : {omega.sum():.4f}  (target 1.0)",
            f"Daily return : {ret:.6f}",
            f"Daily vol    : {vol:.6f}",
            f"Num reads    : {self.num_reads}",
        ]
        return "\n".join(lines)

    # Injected by each solver so summary() can call decode_solution
    _meta: Optional[QUBOMetadata] = field(default=None, repr=False)


# ---------------------------------------------------------------------------
# Helper: evaluate QUBO energy for a given binary vector
# ---------------------------------------------------------------------------

def _qubo_energy(Q: np.ndarray, x: np.ndarray, offset: float = 0.0) -> float:
    """Compute xᵀQx + offset."""
    return float(x @ Q @ x) + offset


# ---------------------------------------------------------------------------
# 1. Classical solver
# ---------------------------------------------------------------------------

class ClassicalSolver:
    """
    Classical QUBO solver.

    Strategy
    --------
    - d ≤ 20 bits : exact brute-force over all 2^d candidates.
    - d  > 20 bits: scipy L-BFGS-B on the continuous relaxation, then
                    round-and-flip local search to recover a binary solution.

    Parameters
    ----------
    max_exact_bits : int
        Maximum number of bits for the brute-force path.  Default 20.
    n_restarts : int
        Number of random restarts for the continuous-relaxation path.
    """

    def __init__(self, max_exact_bits: int = 20, n_restarts: int = 50) -> None:
        self.max_exact_bits = max_exact_bits
        self.n_restarts = n_restarts

    def solve(
        self,
        Q: np.ndarray,
        offset: float,
        meta: QUBOMetadata,
    ) -> SolverResult:
        d = Q.shape[0]
        t0 = time.perf_counter()

        if d <= self.max_exact_bits:
            best_x, best_e = self._exact(Q, offset, d)
            backend_name = f"Classical exact (2^{d} = {2**d} candidates)"
        else:
            best_x, best_e = self._heuristic(Q, offset, d)
            backend_name = f"Classical heuristic (continuous relax + local search)"

        elapsed = time.perf_counter() - t0
        result = SolverResult(
            best_sample=best_x,
            best_energy=best_e,
            solve_time_s=elapsed,
            backend=backend_name,
        )
        result._meta = meta
        return result

    def _exact(
        self, Q: np.ndarray, offset: float, d: int
    ) -> tuple[np.ndarray, float]:
        best_e = np.inf
        best_x = np.zeros(d, dtype=int)
        for i in range(2 ** d):
            x = np.array([(i >> b) & 1 for b in range(d)], dtype=float)
            e = _qubo_energy(Q, x, offset)
            if e < best_e:
                best_e = e
                best_x = x.astype(int)
        return best_x, best_e

    def _heuristic(
        self, Q: np.ndarray, offset: float, d: int
    ) -> tuple[np.ndarray, float]:
        from scipy.optimize import minimize

        def obj(x):
            return float(x @ Q @ x)

        best_e = np.inf
        best_x = np.zeros(d, dtype=int)
        rng = np.random.default_rng(42)

        for _ in range(self.n_restarts):
            x0 = rng.uniform(0, 1, d)
            res = minimize(obj, x0, method="L-BFGS-B",
                           bounds=[(0.0, 1.0)] * d)
            # Round and local-search
            x_bin = (res.x >= 0.5).astype(int)
            x_bin, e = self._local_search(Q, offset, x_bin)
            if e < best_e:
                best_e = e
                best_x = x_bin

        return best_x, best_e

    @staticmethod
    def _local_search(
        Q: np.ndarray, offset: float, x: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Single-bit flip local search until no improvement."""
        d = len(x)
        x = x.copy().astype(float)
        e = _qubo_energy(Q, x, offset)
        improved = True
        while improved:
            improved = False
            for i in range(d):
                x[i] = 1 - x[i]
                e_new = _qubo_energy(Q, x, offset)
                if e_new < e:
                    e = e_new
                    improved = True
                else:
                    x[i] = 1 - x[i]
        return x.astype(int), e


# ---------------------------------------------------------------------------
# 2. Qiskit QAOA solver
# ---------------------------------------------------------------------------

class QAOASolver:
    """
    Quantum Approximate Optimisation Algorithm (QAOA) via Qiskit.

    Converts the upper-triangular QUBO matrix into a Qiskit
    QuadraticProgram, then solves with QAOA through the
    MinimumEigenOptimizer interface.

    Requirements
    ------------
    pip install qiskit qiskit-algorithms qiskit-optimization

    Parameters
    ----------
    reps : int
        QAOA circuit depth p (number of QAOA layers).  Higher → better
        quality but slower.  Start with p=1 or p=2 for prototyping.
    optimizer : str
        Classical outer-loop optimiser: "COBYLA" (default, gradient-free)
        or "SLSQP".
    shots : int
        Number of circuit shots per objective evaluation.
    seed : int
        Random seed for reproducibility.
    """

    def __init__(
        self,
        reps: int = 1,
        optimizer: str = "COBYLA",
        shots: int = 1024,
        seed: int = 42,
    ) -> None:
        self.reps = reps
        self.optimizer = optimizer
        self.shots = shots
        self.seed = seed

    def solve(
        self,
        Q: np.ndarray,
        offset: float,
        meta: QUBOMetadata,
    ) -> SolverResult:
        self._check_imports()
        d = Q.shape[0]
        if d > 25:
            warnings.warn(
                f"QAOA with {d} qubits may be very slow on a local simulator. "
                "Consider reducing num_bits or asset count, or use DWaveSolver.",
                stacklevel=2,
            )

        t0 = time.perf_counter()

        from qiskit_algorithms import QAOA
        from qiskit_algorithms.optimizers import COBYLA, SLSQP
        from qiskit_algorithms.utils import algorithm_globals
        from qiskit.primitives import Sampler
        from qiskit_optimization import QuadraticProgram
        from qiskit_optimization.algorithms import MinimumEigenOptimizer
        from qiskit_optimization.converters import QuadraticProgramToQubo

        algorithm_globals.random_seed = self.seed

        # Build QuadraticProgram from Q matrix
        qp = self._build_quadratic_program(Q, d)

        # Convert to Qiskit's internal QUBO form
        converter = QuadraticProgramToQubo()
        qubo_qp = converter.convert(qp)

        # Set up QAOA
        opt = COBYLA(maxiter=300) if self.optimizer == "COBYLA" else SLSQP(maxiter=300)
        sampler = Sampler()
        qaoa = QAOA(sampler=sampler, optimizer=opt, reps=self.reps)
        solver = MinimumEigenOptimizer(qaoa)

        qaoa_result = solver.solve(qubo_qp)

        elapsed = time.perf_counter() - t0

        best_x = np.array(qaoa_result.x, dtype=int)
        best_e = _qubo_energy(Q, best_x, offset)

        result = SolverResult(
            best_sample=best_x,
            best_energy=best_e,
            solve_time_s=elapsed,
            backend=f"QAOA (p={self.reps}, {self.optimizer}, {self.shots} shots)",
            num_reads=self.shots,
            extra={
                "fval": qaoa_result.fval,
                "status": str(qaoa_result.status),
            },
        )
        result._meta = meta
        return result

    @staticmethod
    def _build_quadratic_program(Q: np.ndarray, d: int):
        from qiskit_optimization import QuadraticProgram

        qp = QuadraticProgram(name="portfolio_qubo")
        for i in range(d):
            qp.binary_var(name=f"x{i}")

        # Linear terms (diagonal of Q)
        linear = {f"x{i}": float(Q[i, i]) for i in range(d)}

        # Quadratic terms (upper triangle, i < j)
        quadratic = {}
        for i in range(d):
            for j in range(i + 1, d):
                if Q[i, j] != 0.0:
                    quadratic[(f"x{i}", f"x{j}")] = float(Q[i, j])

        qp.minimize(linear=linear, quadratic=quadratic)
        return qp

    @staticmethod
    def _check_imports() -> None:
        missing = []
        for pkg in ("qiskit", "qiskit_algorithms", "qiskit_optimization"):
            try:
                __import__(pkg)
            except ImportError:
                missing.append(pkg)
        if missing:
            raise ImportError(
                f"QAOASolver requires: {', '.join(missing)}\n"
                "Install with: pip install qiskit qiskit-algorithms qiskit-optimization"
            )


# ---------------------------------------------------------------------------
# 3. D-Wave solver
# ---------------------------------------------------------------------------

class DWaveSolver:
    """
    D-Wave Leap cloud solver via the Ocean SDK.

    Supports three sub-solvers selectable via the `solver_type` argument:

    "simulated_annealing"
        Pure classical simulated annealing — runs locally, no account needed.
        Good for testing the pipeline end-to-end before submitting to the cloud.

    "hybrid"  (default)
        D-Wave's LeapHybridSampler — sends the problem to the Leap cloud
        and uses a hybrid classical/quantum solver.  Requires a free
        D-Wave Leap account and DWAVE_API_TOKEN env variable set.

    "advantage"
        Direct QPU submission via DWaveSampler with EmbeddingComposite.
        Uses the Advantage processor.  Requires Leap account and enough
        QPU time quota.

    Parameters
    ----------
    solver_type : {"simulated_annealing", "hybrid", "advantage"}
    num_reads : int
        Number of samples to request.  Ignored for "hybrid".
    annealing_time : int
        QPU annealing time in microseconds (only for "advantage").
    time_limit : float
        Maximum solver time in seconds (only for "hybrid").
    """

    def __init__(
        self,
        solver_type: str = "hybrid",
        num_reads: int = 1000,
        annealing_time: int = 20,
        time_limit: float = 3.0,
    ) -> None:
        if solver_type not in ("simulated_annealing", "hybrid", "advantage"):
            raise ValueError(
                "solver_type must be 'simulated_annealing', 'hybrid', or 'advantage'."
            )
        self.solver_type = solver_type
        self.num_reads = num_reads
        self.annealing_time = annealing_time
        self.time_limit = time_limit

    def solve(
        self,
        Q: np.ndarray,
        offset: float,
        meta: QUBOMetadata,
    ) -> SolverResult:
        self._check_imports()
        t0 = time.perf_counter()

        bqm = self._build_bqm(Q)

        if self.solver_type == "simulated_annealing":
            sampleset = self._solve_sa(bqm)
        elif self.solver_type == "hybrid":
            sampleset = self._solve_hybrid(bqm)
        else:
            sampleset = self._solve_advantage(bqm)

        elapsed = time.perf_counter() - t0
        return self._pack_result(sampleset, Q, offset, meta, elapsed)

    # ------------------------------------------------------------------
    # BQM construction
    # ------------------------------------------------------------------

    @staticmethod
    def _build_bqm(Q: np.ndarray):
        """Convert upper-triangular Q matrix to a dimod BinaryQuadraticModel."""
        import dimod
        d = Q.shape[0]
        linear = {i: float(Q[i, i]) for i in range(d)}
        quadratic = {}
        for i in range(d):
            for j in range(i + 1, d):
                if Q[i, j] != 0.0:
                    quadratic[(i, j)] = float(Q[i, j])
        return dimod.BinaryQuadraticModel(linear, quadratic, 0.0, dimod.BINARY)

    # ------------------------------------------------------------------
    # Sub-solver dispatch
    # ------------------------------------------------------------------

    def _solve_sa(self, bqm):
        from neal import SimulatedAnnealingSampler
        sampler = SimulatedAnnealingSampler()
        return sampler.sample(bqm, num_reads=self.num_reads, seed=42)

    def _solve_hybrid(self, bqm):
        from dwave.system import LeapHybridSampler
        sampler = LeapHybridSampler()
        return sampler.sample(bqm, time_limit=self.time_limit)

    def _solve_advantage(self, bqm):
        from dwave.system import DWaveSampler, EmbeddingComposite
        qpu = DWaveSampler()
        sampler = EmbeddingComposite(qpu)
        return sampler.sample(
            bqm,
            num_reads=self.num_reads,
            annealing_time=self.annealing_time,
        )

    # ------------------------------------------------------------------
    # Pack into SolverResult
    # ------------------------------------------------------------------

    def _pack_result(
        self,
        sampleset,
        Q: np.ndarray,
        offset: float,
        meta: QUBOMetadata,
        elapsed: float,
    ) -> SolverResult:
        d = Q.shape[0]
        all_samples, all_energies = [], []

        for sample, energy, *_ in sampleset.data(fields=["sample", "energy"]):
            x = np.array([sample[i] for i in range(d)], dtype=int)
            e = _qubo_energy(Q, x, offset)
            all_samples.append(x)
            all_energies.append(e)

        best_idx = int(np.argmin(all_energies))

        timing = {}
        if hasattr(sampleset, "info") and "timing" in sampleset.info:
            timing = sampleset.info["timing"]

        result = SolverResult(
            best_sample=all_samples[best_idx],
            best_energy=all_energies[best_idx],
            solve_time_s=elapsed,
            backend=f"D-Wave {self.solver_type}",
            num_reads=len(all_samples),
            all_samples=all_samples,
            all_energies=all_energies,
            extra={"timing": timing},
        )
        result._meta = meta
        return result

    # ------------------------------------------------------------------
    @staticmethod
    def _check_imports() -> None:
        try:
            import dimod  # noqa: F401
        except ImportError:
            raise ImportError(
                "DWaveSolver requires the D-Wave Ocean SDK.\n"
                "Install with: pip install dwave-ocean-sdk"
            )


# ---------------------------------------------------------------------------
# Benchmark runner — compare all three backends
# ---------------------------------------------------------------------------

def run_benchmark(
    Q: np.ndarray,
    offset: float,
    meta: QUBOMetadata,
    mu: np.ndarray,
    sigma: np.ndarray,
    run_qaoa: bool = False,
    run_dwave: bool = False,
    dwave_solver_type: str = "simulated_annealing",
) -> dict[str, SolverResult]:
    """
    Run every requested backend on the same QUBO and return results keyed
    by backend name.

    Parameters
    ----------
    run_qaoa : bool
        Include QAOASolver.  Requires qiskit packages.
    run_dwave : bool
        Include DWaveSolver.  Requires dwave-ocean-sdk.
    dwave_solver_type : str
        Passed to DWaveSolver(solver_type=...).

    Returns
    -------
    dict mapping backend label → SolverResult
    """
    results: dict[str, SolverResult] = {}

    print("Running ClassicalSolver …")
    results["classical"] = ClassicalSolver().solve(Q, offset, meta)
    print(f"  done in {results['classical'].solve_time_s:.2f}s  "
          f"energy={results['classical'].best_energy:.4f}")

    if run_qaoa:
        print("Running QAOASolver …")
        results["qaoa"] = QAOASolver(reps=1).solve(Q, offset, meta)
        print(f"  done in {results['qaoa'].solve_time_s:.2f}s  "
              f"energy={results['qaoa'].best_energy:.4f}")

    if run_dwave:
        print(f"Running DWaveSolver ({dwave_solver_type}) …")
        results["dwave"] = DWaveSolver(
            solver_type=dwave_solver_type
        ).solve(Q, offset, meta)
        print(f"  done in {results['dwave'].solve_time_s:.2f}s  "
              f"energy={results['dwave'].best_energy:.4f}")

    print("\n── Benchmark summary ──────────────────────────────────────")
    for key, res in results.items():
        omega = decode_solution(res.best_sample, meta)
        ret, vol = portfolio_stats(omega, mu, sigma)
        print(f"[{key:12s}]  energy={res.best_energy:+.4f}  "
              f"ret={ret:.5f}  vol={vol:.5f}  "
              f"budget={omega.sum():.4f}  "
              f"time={res.solve_time_s:.2f}s")

    return results
