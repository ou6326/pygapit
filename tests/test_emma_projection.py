"""Unit tests for EMMA residual projection and spectrum memory efficiency."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from pygapit._typing import FloatMatrix, FloatVector
from pygapit.stats import emma


def _dense_eigen_R_wo_Z_ref(
    K: FloatMatrix,
    X: FloatMatrix,
) -> tuple[FloatVector, FloatMatrix]:
    """Reference dense S(K + I)S eigendecomposition."""
    n, q = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    projector = np.eye(n) - X @ xtx_inv @ X.T
    projected = projector @ (K + np.eye(n)) @ projector
    eigvals, eigvecs = np.linalg.eigh(projected)
    return eigvals[q:][::-1] - 1.0, eigvecs[:, q:][:, ::-1]


def _make_kinship(
    rng: np.random.Generator, n: int, rank: int | None = None
) -> FloatMatrix:
    cols = n if rank is None else rank
    markers = rng.normal(size=(n, cols))
    markers -= markers.mean(axis=0, keepdims=True)
    kinship = (markers @ markers.T) / cols
    return kinship


@pytest.mark.parametrize("q", [1, 5, 20])
def test_eigen_R_wo_Z_matches_dense_reference(q: int) -> None:
    rng = np.random.default_rng(20261227 + q)
    n = 80
    kinship = _make_kinship(rng, n)
    if q == 1:
        design = np.ones((n, 1), dtype=np.float64)
    else:
        design = np.column_stack([np.ones(n), rng.normal(size=(n, q - 1))])

    kinship_orig = kinship.copy()
    design_orig = design.copy()

    actual_vals, actual_vecs = emma._eigen_R_wo_Z(kinship, design)
    expected_vals, expected_vecs = _dense_eigen_R_wo_Z_ref(kinship, design)

    np.testing.assert_allclose(actual_vals, expected_vals, rtol=1e-12, atol=1e-12)
    assert actual_vecs.shape == (n, n - q)
    np.testing.assert_allclose(
        actual_vecs.T @ actual_vecs,
        np.eye(n - q),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        design.T @ actual_vecs,
        np.zeros((q, n - q)),
        rtol=1e-12,
        atol=1e-12,
    )
    # Reconstructed residual operator must match exactly (sign-invariant check).
    actual_op = (actual_vecs * actual_vals) @ actual_vecs.T
    expected_op = (expected_vecs * expected_vals) @ expected_vecs.T
    np.testing.assert_allclose(actual_op, expected_op, rtol=1e-12, atol=1e-12)
    # Inputs must not be mutated.
    np.testing.assert_array_equal(kinship, kinship_orig)
    np.testing.assert_array_equal(design, design_orig)


def test_eigen_R_wo_Z_scaled_constant_and_non_constant_single_column() -> None:
    rng = np.random.default_rng(12345)
    n = 60
    kinship = _make_kinship(rng, n, rank=25)

    for design in (
        np.full((n, 1), -3.5, dtype=np.float64),
        rng.normal(size=(n, 1)),
    ):
        actual_vals, actual_vecs = emma._eigen_R_wo_Z(kinship, design)
        expected_vals, expected_vecs = _dense_eigen_R_wo_Z_ref(kinship, design)
        np.testing.assert_allclose(actual_vals, expected_vals, rtol=1e-12, atol=1e-12)
        actual_op = (actual_vecs * actual_vals) @ actual_vecs.T
        expected_op = (expected_vecs * expected_vals) @ expected_vecs.T
        np.testing.assert_allclose(actual_op, expected_op, rtol=1e-12, atol=1e-12)


def test_prepare_emma_spectrum_rejects_rank_deficient_and_zero_design() -> None:
    rng = np.random.default_rng(98765)
    n = 30
    kinship = _make_kinship(rng, n)
    cov = rng.normal(size=n)
    rank_deficient = np.column_stack([np.ones(n), cov, 2.0 - 0.5 * cov])
    zero_design = np.zeros((n, 1), dtype=np.float64)

    with pytest.raises(ValueError, match="linearly independent"):
        emma.prepare_emma_spectrum(kinship, rank_deficient)
    with pytest.raises(ValueError, match="linearly independent"):
        emma.prepare_emma_spectrum(kinship, zero_design)


@pytest.mark.parametrize("q", [1, 5, 20])
def test_emma_remle_matches_dense_reference(q: int) -> None:
    rng = np.random.default_rng(777 + q)
    n = 100
    kinship = _make_kinship(rng, n)
    design = (
        np.ones((n, 1), dtype=np.float64)
        if q == 1
        else np.column_stack([np.ones(n), rng.normal(size=(n, q - 1))])
    )
    y = rng.normal(size=n)

    ref_vals, ref_vecs = _dense_eigen_R_wo_Z_ref(kinship, design)
    ref_spectrum = emma.EMMASpectrum(values=ref_vals, basis=ref_vecs)

    expected = emma.emma_remle(y, design, kinship, spectrum=ref_spectrum)
    actual = emma.emma_remle(y, design, kinship)

    assert abs(actual.reml - expected.reml) < 1e-12
    assert abs(actual.delta - expected.delta) < 1e-12
    assert abs(actual.vg - expected.vg) < 1e-12
    assert abs(actual.ve - expected.ve) < 1e-12
    assert abs(actual.h2 - expected.h2) < 1e-12


def test_emma_spectrum_copies_writeable_inputs_for_isolation() -> None:
    values = np.array([2.0, 1.0], dtype=np.float64)
    basis = np.eye(3, 2, dtype=np.float64)

    spectrum = emma.EMMASpectrum(values=values, basis=basis)

    assert spectrum.values is not values
    assert spectrum.basis is not basis
    assert not spectrum.values.flags.writeable
    assert not spectrum.basis.flags.writeable

    values[0] = -99.0
    basis[0, 0] = -99.0
    assert spectrum.values[0] == 2.0
    assert spectrum.basis[0, 0] == 1.0


def test_emma_spectrum_copies_readonly_view_to_prevent_aliasing() -> None:
    x = np.array([3.0, 2.0])
    v = x.view()
    v.flags.writeable = False
    basis = np.eye(2)
    basis_view = basis.view()
    basis_view.flags.writeable = False

    spectrum = emma.EMMASpectrum(v, basis_view)
    x[0] = 99.0
    basis[0, 0] = 99.0

    assert spectrum.values[0] == 3.0
    assert spectrum.basis[0, 0] == 1.0
    assert not spectrum.values.flags.writeable
    assert not spectrum.basis.flags.writeable


def test_prepare_emma_spectrum_avoids_redundant_copy() -> None:
    rng = np.random.default_rng(42)
    n = 40
    kinship = _make_kinship(rng, n)
    design = np.ones((n, 1), dtype=np.float64)

    with patch.object(
        emma,
        "readonly_copy",
        side_effect=AssertionError("prepare_emma_spectrum should not copy basis"),
    ):
        spectrum = emma.prepare_emma_spectrum(kinship, design)

    assert spectrum.values.dtype == np.float64
    assert spectrum.basis.dtype == np.float64
    assert not spectrum.values.flags.writeable
    assert not spectrum.basis.flags.writeable
    assert spectrum.basis.shape == (n, n - 1)
