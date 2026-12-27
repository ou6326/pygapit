"""
EMMA - Efficient Mixed Model Association
Direct Python translation of GAPIT's GAPIT.emma.R and GAPIT.EMMAxP3D.R

Mathematical model:
    y = X*beta + u + e
    u ~ N(0, K * sigma2_g)
    e ~ N(0, I * sigma2_e)
    delta = sigma2_e / sigma2_g

Core trick (P3D): Estimate delta ONCE from null model, then fix it
for all SNP tests using spectral decomposition for speed.
"""

from __future__ import annotations

import typing as t
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh as scipy_eigh
from scipy.linalg import solve_triangular
from scipy.optimize import brentq
from scipy.special import stdtr
from scipy.stats import t as t_dist

from .._resources import (
    DEFAULT_MARKER_WORKSPACE_MIB,
    marker_batch_size,
    validate_marker_workspace_mib,
)
from .._typing import (
    BoolVector,
    FloatMatrix,
    FloatVector,
    IntVector,
    as_float_matrix,
    as_float_vector,
    readonly_copy,
    require_row_count,
    require_square,
)
from ..io.formats import impute_missing
from ..io.storage import GenotypeStore, as_genotype_store

_EMMAX_MARKER_BATCH_SIZE = 4096


def _emmax_marker_batch_size(
    n_individuals: int,
    marker_workspace_mib: float = DEFAULT_MARKER_WORKSPACE_MIB,
) -> int:
    """Bound transformed marker work arrays to roughly 32 MiB."""
    return marker_batch_size(
        n_individuals,
        marker_workspace_mib,
        max_markers=_EMMAX_MARKER_BATCH_SIZE,
    )


@dataclass(frozen=True, slots=True)
class EMMAResult:
    """Output from variance component estimation."""

    reml: float
    delta: float  # sigma2_e / sigma2_g
    ve: float  # residual variance
    vg: float  # genetic variance
    h2: float  # narrow-sense heritability


@dataclass(frozen=True, slots=True)
class GWASResult:
    """Per-SNP GWAS output."""

    p_values: FloatVector
    effects: FloatVector
    se: FloatVector
    stats: FloatVector
    vg: float
    ve: float
    h2: float

    def __post_init__(self) -> None:
        for field in ("p_values", "effects", "se", "stats"):
            object.__setattr__(self, field, readonly_copy(getattr(self, field)))


@dataclass(frozen=True, slots=True)
class EMMASpectrum:
    """Phenotype-independent residual spectrum for an ordinary EMMA model."""

    values: FloatVector
    basis: FloatMatrix

    def __post_init__(self) -> None:
        if self.basis.shape[1] != len(self.values):
            raise ValueError("EMMA spectrum values and basis must have equal rank")
        object.__setattr__(self, "values", readonly_copy(self.values))
        object.__setattr__(self, "basis", readonly_copy(self.basis))


def _all_finite_array(
    array: FloatVector | FloatMatrix, chunk_elements: int = 262_144
) -> bool:
    """Check finiteness by slicing along contiguous axes without copying."""
    if len(array.shape) == 1:
        for start in range(0, array.shape[0], chunk_elements):
            if not bool(np.isfinite(array[start : start + chunk_elements]).all()):
                return False
        return True
    rows, cols = array.shape
    if rows == 0 or cols == 0:
        return True
    # Slice columns so F-ordered and column-reversed ([:, ::-1]) views avoid copies.
    chunk_cols = max(1, chunk_elements // rows)
    for start in range(0, cols, chunk_cols):
        if not bool(np.isfinite(array[:, start : start + chunk_cols]).all()):
            return False
    return True


def _owned_emma_spectrum(values: FloatVector, basis: FloatMatrix) -> EMMASpectrum:
    """Wrap freshly allocated, unaliased float64 arrays without copying."""
    if values.ndim != 1 or basis.ndim != 2:
        raise ValueError("EMMA spectrum values must be 1D and basis must be 2D")
    if basis.shape[1] != values.shape[0]:
        raise ValueError("EMMA spectrum values and basis must have equal rank")
    if values.dtype != np.float64 or basis.dtype != np.float64:
        raise ValueError("EMMA spectrum arrays must have float64 dtype")
    if not _all_finite_array(values) or not _all_finite_array(basis):
        raise ValueError("EMMA spectrum arrays must contain only finite values")
    values.flags.writeable = False
    basis.flags.writeable = False
    spectrum = object.__new__(EMMASpectrum)
    object.__setattr__(spectrum, "values", values)
    object.__setattr__(spectrum, "basis", basis)
    return spectrum


@dataclass(frozen=True, slots=True)
class EMMACompactSpectrum:
    """Low-rank residual spectrum with an implicit zero-eigenvalue complement."""

    values: FloatVector
    random_basis: FloatMatrix
    fixed_basis: FloatMatrix
    residual_rank: int

    def __post_init__(self) -> None:
        if self.random_basis.shape[1] != len(self.values):
            raise ValueError(
                "EMMA compact spectrum values and basis must have equal rank"
            )
        if self.random_basis.shape[0] != self.fixed_basis.shape[0]:
            raise ValueError("EMMA compact spectrum bases must have equal row counts")
        if self.residual_rank < 0:
            raise ValueError("EMMA compact spectrum residual rank must be non-negative")
        for field in ("values", "random_basis", "fixed_basis"):
            object.__setattr__(self, field, readonly_copy(getattr(self, field)))


@dataclass(frozen=True, slots=True)
class EMMAFixedBasis:
    """Validated orthonormal basis for repeated fits with one fixed design."""

    basis: FloatMatrix

    def __post_init__(self) -> None:
        object.__setattr__(self, "basis", readonly_copy(self.basis))


def prepare_emma_fixed_basis(X: FloatMatrix) -> EMMAFixedBasis:
    """Validate a fixed-effect design once and prepare its reusable basis."""
    X = as_float_matrix(X, name="design matrix")
    n, q = X.shape
    if q == 0 or n <= q:
        raise ValueError("EMMA requires more observations than fixed effects")
    if np.linalg.matrix_rank(X) < q:
        raise ValueError("design matrix must have linearly independent columns")
    basis, _ = np.linalg.qr(X, mode="reduced")
    return EMMAFixedBasis(basis=basis)


def _symmetrize_inplace(matrix: FloatMatrix, block_size: int = 512) -> None:
    """Symmetrize a square matrix in place using bounded temporary blocks."""
    n = matrix.shape[0]
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        diag = matrix[start:stop, start:stop]
        diag[:] = 0.5 * (diag + diag.T)
        if stop < n:
            upper = matrix[start:stop, stop:]
            lower = matrix[stop:, start:stop].T
            upper[:] = 0.5 * (upper + lower)
            lower[:] = upper


def _eigen_R_wo_Z(K: FloatMatrix, X: FloatMatrix) -> tuple[FloatVector, FloatMatrix]:
    """Spectral decomposition of the residual projection matrix (no Z).

    Equivalent to ``emma.eigen.R.wo.Z`` in R.
    Precondition: ``X`` has full column rank ``q`` with ``0 < q < n`` (enforced
    by public callers such as ``prepare_emma_spectrum`` and ``emma_remle``).
    Projects ``K`` onto the null space of ``X`` in ``O(n^2 q)`` time using a
    single Fortran-contiguous ``n x n`` buffer so ``scipy_eigh(overwrite_a=True)``
    avoids an extra C-to-F transpose copy.
    """
    n, q = X.shape
    # Allocate one F-contiguous buffer for S (K + I) S to avoid a C-to-F copy
    # inside scipy_eigh(overwrite_a=True); the default evr driver still returns
    # a separate eigenvector array.
    projected: FloatMatrix = np.array(K, dtype=np.float64, copy=True, order="F")
    projected.flat[:: n + 1] += 1.0
    _symmetrize_inplace(projected)

    if q == 1 and X[0, 0] != 0.0 and bool(np.all(X[:, 0] == X[0, 0])):
        # Intercept-only fast path: double-center in O(n^2) with O(n) scratch.
        row_means = projected.mean(axis=1)
        projected -= row_means[:, np.newaxis]
        col_means = projected.mean(axis=0)
        projected -= col_means[np.newaxis, :]
    else:
        # Full-rank multi-column path: orthonormal basis Q via reduced QR.
        q_basis, _ = np.linalg.qr(X, mode="reduced")
        mq: FloatMatrix = projected @ q_basis
        qtmq: FloatMatrix = q_basis.T @ mq
        qtmq = 0.5 * (qtmq + qtmq.T)
        w: FloatMatrix = mq - 0.5 * (q_basis @ qtmq)
        # Apply M -= Q W^T + W Q^T in contiguous column blocks (F-order).
        block_size = max(1, min(n, (16 * 1024**2) // max(1, n * 8)))
        for start in range(0, n, block_size):
            stop = min(start + block_size, n)
            block = projected[:, start:stop]
            block -= q_basis @ w[start:stop].T
            block -= w @ q_basis[start:stop].T

    eigvals, eigvecs = scipy_eigh(projected, overwrite_a=True, check_finite=False)
    # Keep n-q non-trivial components (remove q near-zero eigenvalues)
    eigvals = eigvals[q:][::-1]
    eigvecs = eigvecs[:, q:][:, ::-1]
    return eigvals - 1.0, eigvecs  # subtract 1 added by I


def prepare_emma_spectrum(K: FloatMatrix, X: FloatMatrix) -> EMMASpectrum:
    """Prepare the reusable residual spectrum determined only by ``K`` and ``X``."""
    K = as_float_matrix(K, name="kinship matrix")
    X = as_float_matrix(X, name="design matrix")
    n, q = X.shape
    require_square(K, name="kinship matrix", size=n)
    if q == 0 or n <= q:
        raise ValueError("EMMA spectrum requires more observations than fixed effects")
    if np.linalg.matrix_rank(X) < q:
        raise ValueError("design matrix must have linearly independent columns")
    values, basis = _eigen_R_wo_Z(K, X)
    return _owned_emma_spectrum(values, basis)


def prepare_emma_factor_spectrum(
    factor: FloatMatrix,
    X: FloatMatrix,
    fixed_basis: EMMAFixedBasis | None = None,
) -> EMMASpectrum | EMMACompactSpectrum:
    """Prepare an EMMA spectrum from a low-rank factor ``K = factor @ factor.T``."""
    factor = as_float_matrix(factor, name="kinship factor")
    X = as_float_matrix(X, name="design matrix")
    n, q = X.shape
    require_row_count(factor, n, name="kinship factor")
    if q == 0 or n <= q:
        raise ValueError("EMMA spectrum requires more observations than fixed effects")
    if fixed_basis is None:
        fixed_basis = prepare_emma_fixed_basis(X)
    elif fixed_basis.basis.shape != (n, q):
        raise ValueError("EMMA fixed basis shape does not match X")
    if factor.shape[1] >= n - q:
        return prepare_emma_spectrum(factor @ factor.T, X)

    fixed_vectors = fixed_basis.basis
    residualized = factor - fixed_vectors @ (fixed_vectors.T @ factor)
    factor_covariance = residualized.T @ residualized
    factor_covariance = (factor_covariance + factor_covariance.T) / 2.0
    factor_values, factor_vectors = np.linalg.eigh(factor_covariance)
    value_scale = (
        np.max([np.max(np.abs(factor_values)), 1.0])
        if len(factor_values) > 0
        else np.float64(1.0)
    )
    tolerance = np.finfo(np.float64).eps * max(factor.shape) * value_scale
    positive = factor_values > tolerance
    values = factor_values[positive][::-1]
    vectors = factor_vectors[:, positive][:, ::-1]
    random_basis: FloatMatrix = residualized @ vectors
    random_basis /= np.sqrt(values)[np.newaxis, :]

    zero_rank = n - q - len(values)
    return EMMACompactSpectrum(
        values=values,
        random_basis=random_basis,
        fixed_basis=fixed_vectors,
        residual_rank=zero_rank,
    )


def _eigen_L_wo_Z(K: FloatMatrix) -> tuple[FloatVector, FloatMatrix]:
    """
    Eigendecomposition of K for the full log-likelihood.
    Equivalent to emma.eigen.L.wo.Z in R.
    """
    eigvals, eigvecs = np.linalg.eigh(K)
    return eigvals[::-1], eigvecs[:, ::-1]


def _real_eigendecomposition(
    matrix: FloatMatrix,
) -> tuple[FloatVector, FloatMatrix]:
    """Match R's general ``eigen`` ordering for the native-incidence path."""
    values, vectors = np.linalg.eig(matrix)
    if (
        np.max(np.abs(values.imag), initial=0.0) > 1e-8
        or np.max(np.abs(vectors.imag), initial=0.0) > 1e-8
    ):
        raise np.linalg.LinAlgError("incidence eigendecomposition is not real")
    real_values = values.real
    real_vectors = vectors.real
    order = np.argsort(np.abs(real_values))[::-1]
    return real_values[order], real_vectors[:, order]


def _eigen_L_w_Z(Z: FloatMatrix, K: FloatMatrix) -> tuple[FloatVector, FloatMatrix]:
    """Translate GAPIT's ``emma.eigen.L.w.Z`` decomposition."""
    values, vectors = _real_eigendecomposition(K @ (Z.T @ Z))
    basis, _ = np.linalg.qr(Z @ vectors, mode="complete")
    return values, basis


def _eigen_R_w_Z(
    Z: FloatMatrix,
    K: FloatMatrix,
    X: FloatMatrix,
    fixed_basis: FloatMatrix | None = None,
) -> tuple[FloatVector, FloatMatrix]:
    """Translate GAPIT's ``emma.eigen.R.w.Z`` decomposition.

    The centered-kinship contrast path requires the compression contract
    ``K @ (Z.T @ 1) == 0``.  It is used only after verifying that relationship,
    so general, fractional, or weighted incidence matrices retain the spectral
    fallback when they do not satisfy the contract.
    """
    n, t_random = Z.shape
    q_fixed = X.shape[1]
    random_rank = t_random - q_fixed
    if random_rank <= 0:
        raise ValueError(
            "incidence matrix must have more columns than the fixed-effect design"
        )

    if fixed_basis is None:
        fixed_basis, _ = np.linalg.qr(X, mode="reduced")
    residualized_Z = Z - fixed_basis @ (fixed_basis.T @ Z)
    values: FloatVector | None = None
    random_basis: FloatMatrix | None = None
    # High compression permits an equivalent factorization in group space:
    # RKR' = (R K^1/2)(R K^1/2)'.  Use it only when the smaller problem is
    # materially cheaper and has enough well-resolved positive eigenvalues.
    # With the centered-kinship contrast factorization, multi-scale crossover
    # benchmarks show a stable group-space advantage through four-fifths-size
    # incidence problems.  At nine-tenths the paths are effectively tied, so
    # retain observation space beyond the conservative 0.8 boundary.
    if t_random * 5 <= n * 4:
        symmetric_kinship = (K + K.T) / 2.0
        kinship_factor: FloatMatrix | None = None
        try:
            kinship_factor = np.linalg.cholesky(symmetric_kinship)
        except np.linalg.LinAlgError:
            # VanRaden kinships have a known null direction because every
            # centered marker sums to zero.  Compression maps that direction
            # to the group-size vector.  Removing it leaves a positive-definite
            # contrast block that can use Cholesky instead of a full eigh.
            group_sizes = Z.sum(axis=0)
            null_residual = symmetric_kinship @ group_sizes
            null_residual_norm: np.float64 = np.linalg.norm(null_residual)
            null_scale: np.float64 = np.linalg.norm(symmetric_kinship) * np.linalg.norm(
                group_sizes
            )
            null_tolerance = (
                np.finfo(np.float64).eps * t_random * np.max([null_scale, 1.0])
            )
            if null_residual_norm <= null_tolerance:
                group_basis, _ = np.linalg.qr(
                    group_sizes[:, np.newaxis], mode="complete"
                )
                contrast_basis = group_basis[:, 1:]
                reduced_kinship = contrast_basis.T @ symmetric_kinship @ contrast_basis
                reduced_kinship = (reduced_kinship + reduced_kinship.T) / 2.0
                try:
                    kinship_factor = contrast_basis @ np.linalg.cholesky(
                        reduced_kinship
                    )
                except np.linalg.LinAlgError:
                    pass
        if kinship_factor is None:
            kinship_values, kinship_vectors = np.linalg.eigh(symmetric_kinship)
            kinship_scale = np.max([np.max(np.abs(kinship_values)), 1.0])
            kinship_tolerance = np.finfo(np.float64).eps * t_random * kinship_scale
            positive = kinship_values > kinship_tolerance
            if np.count_nonzero(positive) >= random_rank:
                kinship_factor = kinship_vectors[:, positive] * np.sqrt(
                    kinship_values[positive]
                )
        if kinship_factor is not None:
            observation_factor = residualized_Z @ kinship_factor
            group_covariance = observation_factor.T @ observation_factor
            group_covariance = (group_covariance + group_covariance.T) / 2.0
            group_values, group_vectors = np.linalg.eigh(group_covariance)
            group_values = group_values[::-1][:random_rank]
            group_scale = np.max([np.max(np.abs(group_values)), 1.0])
            group_tolerance = np.finfo(np.float64).eps * n * group_scale
            if np.min(group_values) > group_tolerance:
                values = group_values
                group_vectors = group_vectors[:, ::-1][:, :random_rank]
                random_basis = observation_factor @ group_vectors
                random_basis /= np.sqrt(values)[np.newaxis, :]
    if values is None or random_basis is None:
        # Rank-deficient and weakly compressed cases retain the established
        # observation-space path.
        # AB and BA share their nonzero eigenvalues; use the symmetric
        # observation-space form to avoid platform-dependent complex eigenvectors.
        residual_covariance = residualized_Z @ K @ residualized_Z.T
        residual_covariance = (residual_covariance + residual_covariance.T) / 2.0
        if random_rank * 2 < n:
            values, random_basis = scipy_eigh(
                residual_covariance,
                subset_by_index=(n - random_rank, n - 1),
            )
        else:
            values, random_basis = np.linalg.eigh(residual_covariance)
        values = values[::-1]
        random_basis = random_basis[:, ::-1]
        values = values[:random_rank]
        random_basis = random_basis[:, :random_rank]
    # random_basis comes from the eigendecomposition of the covariance after
    # projecting Z out of X, so it is already orthonormal and orthogonal to
    # fixed_basis.  Re-factorizing their concatenation repeats an O(n t^2) QR
    # for every compression candidate.  Numerical zero eigenvalues are the
    # exception: their arbitrary eigenvectors can leave the residualized range,
    # so retain the established QR fallback for rank-deficient spectra.
    model_basis: FloatMatrix = np.column_stack([random_basis, fixed_basis])
    value_scale = np.max([np.max(np.abs(values)), 1.0])
    value_tolerance = np.finfo(np.float64).eps * n * value_scale
    if np.min(np.abs(values)) <= value_tolerance:
        model_basis, _ = np.linalg.qr(model_basis, mode="reduced")
    return values, model_basis


def _reml_ll(log_delta: float, lambda_R: FloatVector, etas: FloatVector) -> np.float64:
    """
    REML log-likelihood as a function of log(delta).
    Equation from Kang et al. (2008) Genetics.
    """
    nq = len(etas)
    delta = t.cast(np.float64, np.exp(log_delta))
    denom = lambda_R + delta
    sse = np.sum(etas**2 / denom)
    log_scale = t.cast(np.float64, np.log(nq / (2 * np.pi)) - 1.0 - np.log(sse))
    log_denom = t.cast(np.float64, np.sum(np.log(denom)))
    return np.float64(0.5) * (nq * log_scale - log_denom)


def _reml_dll(log_delta: float, lambda_R: FloatVector, etas: FloatVector) -> np.float64:
    """Derivative of REML log-likelihood w.r.t. log(delta)."""
    nq = len(etas)
    delta = t.cast(np.float64, np.exp(log_delta))
    etasq = etas**2
    denom = lambda_R + delta
    weighted_sq = np.sum(etasq / denom**2)
    weighted = np.sum(etasq / denom)
    inv_sum = np.sum(1.0 / denom)
    return np.float64(0.5) * delta * (nq * weighted_sq / weighted - inv_sum)


def _reml_ll_w_Z(
    log_delta: float,
    lambda_R: FloatVector,
    etas: FloatVector,
    residual_rank: int,
) -> np.float64:
    """REML log-likelihood for GAPIT's native incidence-matrix path."""
    delta = t.cast(np.float64, np.exp(log_delta))
    etas1 = etas[: len(lambda_R)]
    etas2_sq = np.sum(etas[len(lambda_R) :] ** 2)
    nq = len(etas)
    denom = lambda_R + delta
    sse = np.sum(etas1**2 / denom) + etas2_sq / delta
    log_scale = t.cast(np.float64, np.log(nq / (2 * np.pi)) - 1.0 - np.log(sse))
    log_denom = t.cast(
        np.float64,
        np.sum(np.log(denom)) + residual_rank * np.log(delta),
    )
    return np.float64(0.5) * (nq * log_scale - log_denom)


def _reml_dll_w_Z(
    log_delta: float,
    lambda_R: FloatVector,
    etas: FloatVector,
    residual_rank: int,
) -> np.float64:
    """Derivative of native-incidence REML with respect to log(delta)."""
    delta = t.cast(np.float64, np.exp(log_delta))
    etas1_sq = etas[: len(lambda_R)] ** 2
    etas2_sq = np.sum(etas[len(lambda_R) :] ** 2)
    nq = len(etas)
    denom = lambda_R + delta
    weighted_sq = np.sum(etas1_sq / denom**2) + etas2_sq / delta**2
    weighted = np.sum(etas1_sq / denom) + etas2_sq / delta
    inverse_sum = np.sum(1.0 / denom) + residual_rank / delta
    return np.float64(0.5) * delta * (nq * weighted_sq / weighted - inverse_sum)


def emma_remle(
    y: FloatVector,
    X: FloatMatrix,
    K: FloatMatrix,
    ngrids: int = 100,
    llim: float = -10.0,
    ulim: float = 10.0,
    esp: float = 1e-10,
    Z: FloatMatrix | None = None,
    spectrum: EMMASpectrum | EMMACompactSpectrum | None = None,
    fixed_basis: EMMAFixedBasis | None = None,
) -> EMMAResult:
    """
    REML variance component estimation via EMMA algorithm.
    Translates emma.REMLE() from GAPIT's emma.R.

    Parameters
    ----------
    y : (n,) observed phenotype
    X : (n, q) fixed-effects design matrix (intercept + covariates)
    K : genomic kinship matrix; (n, n) without Z or (t, t) with Z
    ngrids : number of grid points for initial search
    llim, ulim : log-delta search bounds
    esp : convergence tolerance
    Z : optional (n, t) incidence matrix for random effects
    spectrum : optional phenotype-independent decomposition from
        :func:`prepare_emma_spectrum` or :func:`prepare_emma_factor_spectrum`;
        valid only without ``Z``
    fixed_basis : optional validated fixed-effect basis from
        :func:`prepare_emma_fixed_basis`; valid only with ``Z``

    Returns
    -------
    EMMAResult with delta, ve, vg, h2, reml
    """
    y = as_float_vector(y, name="phenotype")
    X = as_float_matrix(X, name="design matrix")
    K = as_float_matrix(K, name="kinship matrix")
    n = len(y)
    require_row_count(X, n, name="design matrix")
    q = X.shape[1]
    if q == 0:
        raise ValueError("design matrix must contain at least one column")
    if n <= q:
        raise ValueError("REML requires more observations than fixed effects")

    incidence: FloatMatrix | None = None
    if Z is None:
        require_square(K, name="kinship matrix", size=n)
    else:
        incidence = as_float_matrix(Z, name="incidence matrix")
        require_row_count(incidence, n, name="incidence matrix")
        require_square(K, name="kinship matrix", size=incidence.shape[1])
        if incidence.shape[1] <= q:
            raise ValueError(
                "incidence matrix must have more columns than the fixed-effect design"
            )
    if incidence is not None and spectrum is not None:
        raise ValueError("a reusable EMMA spectrum is valid only without incidence")
    if incidence is None and fixed_basis is not None:
        raise ValueError("a reusable fixed basis is valid only with incidence")
    if fixed_basis is not None and fixed_basis.basis.shape != (n, q):
        raise ValueError("EMMA fixed basis shape does not match X")

    if fixed_basis is None and np.linalg.matrix_rank(X) < q:
        raise ValueError("design matrix must have linearly independent columns")

    # Spectral decomposition
    etas: FloatVector
    compact_spectrum = isinstance(spectrum, EMMACompactSpectrum)
    if incidence is None:
        if spectrum is None:
            lambda_R, U_R = _eigen_R_wo_Z(K, X)
            residual_rank = 0
            etas = U_R.T @ y
        elif isinstance(spectrum, EMMASpectrum):
            lambda_R, U_R = spectrum.values, spectrum.basis
            if lambda_R.shape != (n - q,) or U_R.shape != (n, n - q):
                raise ValueError("EMMA spectrum shape does not match K and X")
            residual_rank = 0
            etas = U_R.T @ y
        else:
            lambda_R = spectrum.values
            if spectrum.fixed_basis.shape != (n, q):
                raise ValueError("EMMA compact fixed basis shape does not match X")
            if spectrum.random_basis.shape != (n, len(lambda_R)):
                raise ValueError(
                    "EMMA compact random basis shape does not match values"
                )
            if len(lambda_R) + spectrum.residual_rank != n - q:
                raise ValueError("EMMA compact spectrum rank does not match K and X")
            fixed_coordinates = spectrum.fixed_basis.T @ y
            random_coordinates = spectrum.random_basis.T @ y
            residual_sum_squares = np.maximum(
                y @ y
                - fixed_coordinates @ fixed_coordinates
                - random_coordinates @ random_coordinates,
                0.0,
            )
            residual_rank = spectrum.residual_rank
            if residual_rank == 0:
                etas = random_coordinates
            else:
                residual_coordinates = np.zeros(residual_rank, dtype=np.float64)
                residual_coordinates[0] = np.sqrt(residual_sum_squares)
                etas = np.concatenate([random_coordinates, residual_coordinates])
    else:
        reusable_basis = None if fixed_basis is None else fixed_basis.basis
        lambda_R, model_basis = _eigen_R_w_Z(
            incidence,
            K,
            X,
            fixed_basis=reusable_basis,
        )
        residual_rank = n - incidence.shape[1]
        model_coordinates = model_basis.T @ y
        random_coordinates = model_coordinates[: len(lambda_R)]
        if residual_rank == 0:
            etas = random_coordinates
        else:
            residual_sum_squares = max(
                y @ y - model_coordinates @ model_coordinates,
                0.0,
            )
            residual_coordinates = np.zeros(residual_rank, dtype=np.float64)
            residual_coordinates[0] = np.sqrt(residual_sum_squares)
            etas = np.concatenate([random_coordinates, residual_coordinates])

    def ll_at(log_delta: float) -> np.float64:
        if incidence is None and not compact_spectrum:
            return _reml_ll(log_delta, lambda_R, etas)
        return _reml_ll_w_Z(log_delta, lambda_R, etas, residual_rank)

    def dll_at(log_delta: float) -> np.float64:
        if incidence is None and not compact_spectrum:
            return _reml_dll(log_delta, lambda_R, etas)
        return _reml_dll_w_Z(log_delta, lambda_R, etas, residual_rank)

    # Grid search over log(delta)
    log_deltas = np.linspace(llim, ulim, ngrids + 1)
    dlls = np.array([dll_at(ld) for ld in log_deltas])

    opt_log_deltas: list[float] = []
    opt_lls: list[float] = []

    # Boundary cases
    if dlls[0] < esp:
        opt_log_deltas.append(llim)
        opt_lls.append(ll_at(llim))
    if dlls[-2] > -esp:
        opt_log_deltas.append(ulim)
        opt_lls.append(ll_at(ulim))

    # Find sign changes (local maxima of LL)
    for i in range(len(log_deltas) - 1):
        if dlls[i] * dlls[i + 1] < 0 and dlls[i] > 0 and dlls[i + 1] < 0:
            try:
                root = brentq(
                    dll_at,
                    log_deltas[i],
                    log_deltas[i + 1],
                    xtol=esp,
                    full_output=False,
                )
                opt_log_deltas.append(root)
                opt_lls.append(ll_at(root))
            except (ValueError, RuntimeError, FloatingPointError):
                root = None

    if not opt_log_deltas:
        # Fallback: take grid maximum
        best_idx = np.argmax([ll_at(ld) for ld in log_deltas])
        opt_log_deltas = [log_deltas[best_idx]]
        opt_lls = [ll_at(log_deltas[best_idx])]

    best_idx = int(np.argmax(opt_lls))
    best_delta = t.cast(np.float64, np.exp(opt_log_deltas[best_idx]))
    best_ll = opt_lls[best_idx]

    # Recover variance components
    nq = n - q
    denom = lambda_R + best_delta
    if incidence is None and not compact_spectrum:
        sse = np.sum(etas**2 / denom)
    else:
        etas1 = etas[: len(lambda_R)]
        etas2_sq = np.sum(etas[len(lambda_R) :] ** 2)
        sse = np.sum(etas1**2 / denom) + etas2_sq / best_delta
    vg = sse / nq
    ve = vg * best_delta
    h2 = vg / (vg + ve) if (vg + ve) > 0 else 0.0

    return EMMAResult(reml=best_ll, delta=best_delta, ve=ve, vg=vg, h2=h2)


def emmax_p3d(
    y: FloatVector,
    X0: FloatMatrix,
    GD: FloatMatrix | GenotypeStore,
    K: FloatMatrix,
    ngrids: int = 100,
    llim: float = -10.0,
    ulim: float = 10.0,
    snp_impute: str = "middle",
    Z: FloatMatrix | None = None,
    spectrum: EMMASpectrum | None = None,
    marker_workspace_mib: float = DEFAULT_MARKER_WORKSPACE_MIB,
) -> GWASResult:
    """
    EMMAxP3D: genome-wide association using EMMA with P3D approximation.
    Translates GAPIT.EMMAxP3D.R.

    P3D (Population Parameters Previously Determined):
    1. Estimate delta from the null model (no SNP) ONCE
    2. Fix delta for all m SNP tests → fast O(m*n) instead of O(m*n^3)

    Parameters
    ----------
    y  : (n,) phenotype
    X0 : (n, q) covariate matrix (intercept + PCs)
    GD : (n, m) genotype matrix or chunk-readable store, 0/1/2 coded
    K  : kinship matrix; (n, n) without Z or (t, t) with Z
    snp_impute : missing-genotype policy; GAPIT defaults to ``"middle"``
    Z  : optional (n, t) incidence matrix for random effects
    spectrum : optional phenotype-independent residual spectrum to reuse
    marker_workspace_mib : target size of one temporary marker-work matrix

    Returns
    -------
    GWASResult with p_values, effects, se, stats, vg, ve, h2
    """
    marker_workspace_mib = validate_marker_workspace_mib(marker_workspace_mib)
    y = as_float_vector(y, name="phenotype")
    X0 = as_float_matrix(X0, name="covariate matrix")
    genotype = as_genotype_store(GD)
    K = as_float_matrix(K, name="kinship matrix")
    n = len(y)
    require_row_count(X0, n, name="covariate matrix")
    if genotype.shape[0] != n:
        raise ValueError(f"genotype matrix must have {n} rows; got {genotype.shape[0]}")
    incidence: FloatMatrix | None = None
    if Z is None:
        require_square(K, name="kinship matrix", size=n)
    else:
        incidence = as_float_matrix(Z, name="incidence matrix")
        require_row_count(incidence, n, name="incidence matrix")
        require_square(K, name="kinship matrix", size=incidence.shape[1])
    m = genotype.shape[1]
    q0 = X0.shape[1]

    # ── Step 1: Estimate delta from null model (P3D) ──────────────────────
    remle = emma_remle(
        y,
        X0,
        K,
        ngrids=ngrids,
        llim=llim,
        ulim=ulim,
        Z=incidence,
        spectrum=spectrum,
    )
    delta = remle.delta
    vg = remle.vg
    ve = remle.ve
    h2 = remle.h2

    # ── Step 2: Build transformed system ─────────────────────────────────
    # Any whitening T with T V T' = I gives the same GLS marker statistics.
    # For the ordinary MLM path, a Cholesky solve avoids a second full
    # eigendecomposition after REML.  Retain the spectral construction as a
    # fallback for covariance matrices that are not numerically positive definite.
    covariance_factor: FloatMatrix | None = None
    transformed_basis: FloatMatrix | None = None
    if incidence is None:
        null_covariance: FloatMatrix = (K + K.T) / 2.0
        null_covariance = null_covariance.copy()
        null_covariance.flat[:: n + 1] += delta
        try:
            covariance_factor = np.linalg.cholesky(null_covariance)
        except np.linalg.LinAlgError:
            lambda_L, U_L = _eigen_L_wo_Z(K)
            lambda_L = np.maximum(lambda_L, 0)
            spectral_basis: FloatMatrix = U_L * (1.0 / np.sqrt(lambda_L + delta))
            transformed_basis = spectral_basis
            Uty: FloatVector = spectral_basis.T @ y
            UtX0: FloatMatrix = spectral_basis.T @ X0
        else:
            Uty = solve_triangular(
                covariance_factor,
                y,
                lower=True,
                check_finite=False,
            )
            UtX0 = solve_triangular(
                covariance_factor,
                X0,
                lower=True,
                check_finite=False,
            )
    else:
        lambda_L, U_L = _eigen_L_w_Z(incidence, K)
        lambda_L = np.maximum(lambda_L, 0)  # numerical stability
        scale = np.concatenate([
            1.0 / np.sqrt(lambda_L + delta),
            np.full(n - incidence.shape[1], 1.0 / np.sqrt(delta)),
        ])
        spectral_basis = U_L * scale
        transformed_basis = spectral_basis
        Uty = spectral_basis.T @ y
        UtX0 = spectral_basis.T @ X0

    # ── Step 3: Test each SNP ─────────────────────────────────────────────
    q1 = q0 + 1
    p_values = np.ones(m)
    effects = np.full(m, np.nan)
    se_arr = np.full(m, np.nan)
    stats_arr = np.full(m, np.nan)
    df = n - q1

    se: np.float64
    t_stat: np.float64
    null_solver: FloatMatrix | None = None
    transformed_y_residual: FloatVector | None = None
    batch_size = _emmax_marker_batch_size(n, marker_workspace_mib)
    for batch_start in range(0, m, batch_size):
        batch_stop = min(batch_start + batch_size, m)
        marker_indices = np.arange(batch_start, batch_stop, dtype=np.int_)
        markers = impute_missing(
            genotype.read_markers(slice(batch_start, batch_stop)),
            method=snp_impute,
        )
        complete: BoolVector = np.all(np.isfinite(markers), axis=0)
        variable: BoolVector = np.std(markers, axis=0) >= 1e-8
        complete_variable = complete & variable
        p_values[marker_indices[complete & ~variable]] = 1.0

        if complete_variable.any():
            if null_solver is None or transformed_y_residual is None:
                null_solver = np.linalg.pinv(UtX0)
                transformed_y_residual = Uty - UtX0 @ (null_solver @ Uty)
            raw_markers: FloatMatrix = markers[:, complete_variable]
            transformed_markers: FloatMatrix
            if covariance_factor is not None:
                transformed_markers = solve_triangular(
                    covariance_factor,
                    raw_markers,
                    lower=True,
                    check_finite=False,
                )
            else:
                if transformed_basis is None:
                    raise RuntimeError("P3D whitening basis was not initialized")
                transformed_markers = transformed_basis.T @ raw_markers
            residualized = transformed_markers - UtX0 @ (
                null_solver @ transformed_markers
            )
            residualized_ss: FloatVector = np.einsum(
                "ij,ij->j", residualized, residualized
            )
            stable = residualized_ss > 1e-12
            complete_indices = marker_indices[complete_variable]
            p_values[complete_indices[~stable]] = 1.0
            if stable.any():
                residualized_y: FloatVector = residualized.T @ transformed_y_residual
                stable_ss = residualized_ss[stable]
                marker_effects: FloatVector = residualized_y[stable] / stable_ss
                marker_se: FloatVector = np.sqrt(vg / stable_ss)
                stable_se = marker_se >= 1e-12
                p_values[complete_indices[stable][~stable_se]] = 1.0
                if stable_se.any():
                    marker_rows = complete_indices[stable][stable_se]
                    marker_effects = marker_effects[stable_se]
                    marker_se = marker_se[stable_se]
                    marker_stats: FloatVector = marker_effects / marker_se
                    marker_p_values: FloatVector = np.asarray(
                        2.0 * stdtr(df, -np.abs(marker_stats)),
                        dtype=np.float64,
                    )
                    np.clip(marker_p_values, 0.0, 1.0, out=marker_p_values)
                    p_values[marker_rows] = marker_p_values
                    effects[marker_rows] = marker_effects
                    se_arr[marker_rows] = marker_se
                    stats_arr[marker_rows] = marker_stats

        incomplete_marker_indices: IntVector = marker_indices[~complete]
        for marker_index in incomplete_marker_indices:
            raw_snp = markers[:, marker_index - batch_start]
            observed = np.isfinite(raw_snp)
            if np.count_nonzero(observed) <= q1 or np.nanstd(raw_snp) < 1e-8:
                p_values[marker_index] = 1.0
                continue
            observed_count = int(np.count_nonzero(observed))
            random_covariance: FloatMatrix
            if incidence is None:
                random_covariance = K[np.ix_(observed, observed)]
            else:
                observed_incidence: FloatMatrix = incidence[observed]
                random_covariance = observed_incidence @ K @ observed_incidence.T
            covariance: FloatMatrix = random_covariance + delta * np.eye(observed_count)
            precision: FloatMatrix = np.linalg.pinv(covariance)
            marker_design: FloatMatrix = np.column_stack([
                X0[observed],
                raw_snp[observed],
            ])
            information: FloatMatrix = marker_design.T @ precision @ marker_design
            information_inverse: FloatMatrix = np.linalg.pinv(information)
            beta: FloatVector = (
                information_inverse @ marker_design.T @ precision @ y[observed]
            )
            se = np.sqrt(information_inverse[q0, q0] * vg)
            if se < 1e-12:
                p_values[marker_index] = 1.0
                continue
            t_stat = beta[q0] / se
            p_values[marker_index] = 2.0 * t_dist.sf(abs(t_stat), observed_count - q1)
            effects[marker_index] = beta[q0]
            se_arr[marker_index] = se
            stats_arr[marker_index] = t_stat

    return GWASResult(
        p_values=p_values,
        effects=effects,
        se=se_arr,
        stats=stats_arr,
        vg=vg,
        ve=ve,
        h2=h2,
    )
