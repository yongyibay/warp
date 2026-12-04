# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np

import warp as wp
import warp.sparse as sp
from warp.optim.linear import Chebyshev, cg, cr, preconditioner
from warp.sparse import bsr_from_triplets
from warp.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


def _poisson_2d(n: int, eps: float = 1.0):
    """Return the dense five-point Dirichlet Laplacian ``eps * Dxx + Dyy`` on an ``n x n`` grid."""
    t = 2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    eye = np.eye(n)
    return eps * np.kron(eye, t) + np.kron(t, eye)


def _bsr(dense, dtype, device, block_size=1):
    rows, cols = np.nonzero(dense)
    if block_size == 1:
        return bsr_from_triplets(
            dense.shape[0],
            dense.shape[1],
            wp.array(rows, dtype=int, device=device),
            wp.array(cols, dtype=int, device=device),
            wp.array(dense[rows, cols], dtype=dtype, device=device),
        )
    nb = dense.shape[0] // block_size
    blocks = dense.reshape(nb, block_size, nb, block_size).transpose(0, 2, 1, 3)
    block_rows, block_cols = np.nonzero(np.abs(blocks).sum(axis=(2, 3)))
    block_type = wp.types.matrix(shape=(block_size, block_size), dtype=dtype)
    return bsr_from_triplets(
        nb,
        nb,
        wp.array(block_rows, dtype=int, device=device),
        wp.array(block_cols, dtype=int, device=device),
        wp.array(blocks[block_rows, block_cols], dtype=block_type, device=device),
    )


def _reference(dense, x, degree, lower_fraction, max_eigenvalue):
    """Independent dense reference: ``degree`` Chebyshev iterations for ``A u = x`` from ``u = 0``.

    Uses the residual polynomial directly, ``u = (I - T_k(S) / T_k(sigma)) A^-1 x`` with
    ``S = (theta I - D^-1 A) / delta``, rather than the recurrence used by the implementation.
    """
    d_inv = 1.0 / np.diag(dense)
    lower = lower_fraction * max_eigenvalue
    theta = 0.5 * (max_eigenvalue + lower)
    delta = 0.5 * (max_eigenvalue - lower)
    s = (theta * np.eye(dense.shape[0]) - d_inv[:, None] * dense) / delta
    t_prev, t_cur = np.eye(dense.shape[0]), s
    for _ in range(degree - 1):
        t_prev, t_cur = t_cur, 2.0 * s @ t_cur - t_prev
    t_sigma = np.cosh(degree * np.arccosh(theta / delta))
    return (np.eye(dense.shape[0]) - t_cur / t_sigma) @ np.linalg.solve(dense, x)


def test_chebyshev_matches_reference(test, device):
    """Application matches an independent dense evaluation of the residual polynomial."""
    dense = _poisson_2d(6, eps=0.3)
    rng = np.random.default_rng(0)
    x_np = rng.uniform(-1.0, 1.0, dense.shape[0])
    A = _bsr(dense, wp.float64, device)
    x = wp.array(x_np, dtype=wp.float64, device=device)
    for degree in (1, 2, 5):
        M = Chebyshev(A, degree=degree, lower_fraction=0.05)
        z = wp.zeros_like(x)
        M.matvec(x, z, z, 1.0, 0.0)
        expected = _reference(dense, x_np, degree, 0.05, M.max_eigenvalue)
        np.testing.assert_allclose(z.numpy(), expected, rtol=1.0e-10, atol=1.0e-12)


def _gershgorin_bounds(dense):
    d = np.diag(dense)
    row = np.max(np.abs(dense).sum(axis=1) / d)
    scaled = np.max((np.abs(dense) / np.sqrt(np.outer(d, d))).sum(axis=1))
    return row, scaled


def test_chebyshev_gershgorin_bound(test, device):
    """The default upper bound is the smaller Gershgorin bound and covers the spectrum of ``D^-1 A``."""
    # A path-graph Laplacian with couplings that jump by orders of magnitude makes the row bound
    # the smaller one. A 9-point stencil with positive off-diagonal entries, under a nonuniform
    # diagonal scaling, makes the symmetrically scaled bound (which is scaling-invariant) the smaller one.
    coupling = np.random.default_rng(0).choice([0.05, 1.0, 20.0], 24)
    row_case = 0.01 * np.eye(25)
    for i, c in enumerate(coupling):
        row_case[i : i + 2, i : i + 2] += c * np.array([[1.0, -1.0], [-1.0, 1.0]])
    scaling = np.diag(np.random.default_rng(3).uniform(0.5, 4.0, 25))
    n = 5
    t = 2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    s = np.eye(n, k=1) - np.eye(n, k=-1)
    sym_case = np.kron(np.eye(n), t) + np.kron(t, np.eye(n)) + 0.4 * np.kron(s, s.T) + 0.4 * np.kron(s.T, s)
    sym_case = scaling @ sym_case @ scaling
    picked = []
    for dense in (row_case, sym_case):
        test.assertGreater(np.linalg.eigvalsh(dense).min(), 0.0)
        for block_size in (1, 5):
            M = Chebyshev(_bsr(dense, wp.float64, device, block_size=block_size))
            row, scaled = _gershgorin_bounds(dense)
            test.assertAlmostEqual(M.max_eigenvalue, min(row, scaled), places=12)
            d = np.diag(dense)
            test.assertGreaterEqual(M.max_eigenvalue, np.max(np.linalg.eigvals(dense / d[:, None]).real))
        picked.append(row < scaled)
    # Each case exercises a different one of the two bounds.
    test.assertEqual(picked, [True, False])


def test_chebyshev_spd(test, device):
    """The applied operator is symmetric positive definite."""
    dense = _poisson_2d(4)
    n = dense.shape[0]
    A = _bsr(dense, wp.float64, device)
    M = Chebyshev(A, degree=4)
    columns = []
    for i in range(n):
        e = wp.array(np.eye(n)[i], dtype=wp.float64, device=device)
        z = wp.zeros_like(e)
        M.matvec(e, z, z, 1.0, 0.0)
        columns.append(z.numpy())
    m = np.stack(columns, axis=1)
    np.testing.assert_allclose(m, m.T, atol=1.0e-12)
    test.assertGreater(np.linalg.eigvalsh(0.5 * (m + m.T)).min(), 0.0)


def test_chebyshev_alpha_beta_aliasing(test, device):
    """``z = alpha * M x + beta * y`` holds, including when ``x``, ``y`` and ``z`` alias."""
    dense = _poisson_2d(5)
    A = _bsr(dense, wp.float32, device)
    M = Chebyshev(A, degree=3)
    rng = np.random.default_rng(1)
    x_np = rng.uniform(-1.0, 1.0, dense.shape[0]).astype(np.float32)
    y_np = rng.uniform(-1.0, 1.0, dense.shape[0]).astype(np.float32)
    x = wp.array(x_np, dtype=wp.float32, device=device)
    mx = wp.zeros_like(x)
    M.matvec(x, mx, mx, 1.0, 0.0)

    z = wp.array(y_np, dtype=wp.float32, device=device)
    M.matvec(x, z, z, 2.0, -0.5)
    np.testing.assert_allclose(z.numpy(), 2.0 * mx.numpy() - 0.5 * y_np, rtol=1.0e-5, atol=1.0e-6)

    v = wp.array(x_np, dtype=wp.float32, device=device)
    M.matvec(v, v, v, 1.0, 1.0)
    np.testing.assert_allclose(v.numpy(), mx.numpy() + x_np, rtol=1.0e-5, atol=1.0e-6)


def test_chebyshev_block_matches_scalar(test, device):
    """A matrix stored with 2x2 blocks gives the same result as its scalar storage."""
    dense = _poisson_2d(4, eps=0.5)
    rng = np.random.default_rng(2)
    x_np = rng.uniform(-1.0, 1.0, dense.shape[0])
    z_scalar = wp.zeros(dense.shape[0], dtype=wp.float64, device=device)
    Chebyshev(_bsr(dense, wp.float64, device), degree=4).matvec(
        wp.array(x_np, dtype=wp.float64, device=device), z_scalar, z_scalar, 1.0, 0.0
    )
    A_block = _bsr(dense, wp.float64, device, block_size=2)
    x_block = wp.array(x_np.reshape(-1, 2), dtype=wp.vec2d, device=device)
    z_block = wp.zeros_like(x_block)
    Chebyshev(A_block, degree=4).matvec(x_block, z_block, z_block, 1.0, 0.0)
    np.testing.assert_allclose(z_block.numpy().ravel(), z_scalar.numpy(), rtol=1.0e-12, atol=1.0e-14)


def test_chebyshev_cg_cr(test, device):
    """CG and CR converge with the preconditioner and need fewer iterations than with Jacobi."""
    dense = _poisson_2d(16, eps=0.1)
    A = _bsr(dense, wp.float64, device)
    rng = np.random.default_rng(3)
    b_np = rng.uniform(-1.0, 1.0, dense.shape[0])
    b = wp.array(b_np, dtype=wp.float64, device=device)
    for solver in (cg, cr):
        x = wp.zeros_like(b)
        niter_diag, _, _ = solver(A, b, x, tol=1.0e-10, M=preconditioner(A, "diag"), check_every=1, use_graph=False)
        x.zero_()
        niter, _, _ = solver(A, b, x, tol=1.0e-10, M=preconditioner(A, "chebyshev"), check_every=1, use_graph=False)
        test.assertLess(niter, niter_diag)
        residual = dense @ x.numpy() - b_np
        test.assertLess(np.linalg.norm(residual), 1.0e-8 * np.linalg.norm(b_np))


def test_chebyshev_biharmonic(test, device):
    """CG converges on a biharmonic system ``L^T L`` with fewer iterations than with Jacobi."""
    laplacian = _poisson_2d(16)
    dense = laplacian.T @ laplacian
    A = _bsr(dense, wp.float64, device)
    b_np = np.random.default_rng(4).uniform(-1.0, 1.0, dense.shape[0])
    b = wp.array(b_np, dtype=wp.float64, device=device)
    x = wp.zeros_like(b)
    niter_diag, _, _ = cg(A, b, x, tol=1.0e-10, M=preconditioner(A, "diag"), maxiter=5000, use_graph=False)
    x.zero_()
    M = Chebyshev(A, degree=4)
    niter, _, _ = cg(A, b, x, tol=1.0e-10, M=M, maxiter=5000, use_graph=False)
    test.assertLess(niter, niter_diag)
    residual = dense @ x.numpy() - b_np
    test.assertLess(np.linalg.norm(residual), 1.0e-8 * np.linalg.norm(b_np))


def test_chebyshev_graph_capture(test, device):
    """Application can be captured in a CUDA graph and replayed."""
    dense = _poisson_2d(8)
    A = _bsr(dense, wp.float32, device)
    M = Chebyshev(A, degree=4)
    x = wp.array(np.linspace(-1.0, 1.0, dense.shape[0]), dtype=wp.float32, device=device)
    expected = wp.zeros_like(x)
    M.matvec(x, expected, expected, 1.0, 0.0)
    z = wp.zeros_like(x)
    with wp.ScopedCapture(device) as capture:
        M.matvec(x, z, z, 1.0, 0.0)
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(z.numpy(), expected.numpy(), rtol=1.0e-6)


def test_chebyshev_dtypes(test, device):
    """``float16``, ``float32`` and ``float64`` matrices are supported."""
    dense = _poisson_2d(4)
    x_np = np.linspace(-1.0, 1.0, dense.shape[0])
    reference = _reference(dense, x_np, 3, 0.01, 2.0)
    for dtype, rtol in ((wp.float16, 2.0e-2), (wp.float32, 1.0e-5), (wp.float64, 1.0e-12)):
        M = Chebyshev(_bsr(dense, dtype, device), degree=3, max_eigenvalue=2.0)
        x = wp.array(x_np, dtype=dtype, device=device)
        z = wp.zeros_like(x)
        M.matvec(x, z, z, 1.0, 0.0)
        np.testing.assert_allclose(z.numpy().astype(np.float64), reference, rtol=rtol, atol=rtol)


def test_chebyshev_errors(test, device):
    """Invalid matrices and options are rejected."""
    dense = _poisson_2d(3)
    A = _bsr(dense, wp.float32, device)
    with test.assertRaises(ValueError):
        Chebyshev(wp.array(dense, dtype=wp.float32, device=device))
    with test.assertRaises(ValueError):
        Chebyshev(A, degree=0)
    with test.assertRaises(ValueError):
        Chebyshev(A, lower_fraction=1.0)
    with test.assertRaises(ValueError):
        Chebyshev(A, max_eigenvalue=0.0)
    with test.assertRaises(ValueError):
        Chebyshev(A, max_eigenvalue=float("inf"))
    bad = dense.copy()
    bad[2, 2] = -1.0
    with test.assertRaisesRegex(ValueError, "1 invalid rows"):
        Chebyshev(_bsr(bad, wp.float32, device))
    # A positive float16 diagonal whose inverse overflows.
    tiny = np.diag(np.full(4, 2.0))
    tiny[1, 1] = 1.0e-6
    with test.assertRaisesRegex(ValueError, "1 invalid rows"):
        Chebyshev(_bsr(tiny, wp.float16, device))


def test_chebyshev_empty(test, device):
    """Construction and application work on an empty matrix."""
    for dtype in (wp.float16, wp.float32, wp.float64):
        A = sp.bsr_zeros(0, 0, dtype, device=device)
        for degree in (1, 3):
            M = Chebyshev(A, degree=degree)
            test.assertEqual(M.shape, (0, 0))
            x = wp.empty(0, dtype=dtype, device=device)
            M.matvec(x, x, x, 1.0, 0.0)
    wp.synchronize_device(device)


def test_chebyshev_padded_input(test, device):
    """Padded BSR storage gives the same result as compact storage."""
    dense = _poisson_2d(4, eps=0.5)
    x_np = np.linspace(-1.0, 1.0, dense.shape[0])
    for block_size in (1, 2):
        A = _bsr(dense, wp.float64, device, block_size=block_size)
        padded = sp.bsr_zeros(A.nrow, A.ncol, A.dtype, device=device, row_capacity=A.ncol + 2)
        sp.bsr_assign(padded, A, topology="padded")
        test.assertIsNotNone(padded.row_counts)
        results = []
        for matrix in (A, padded):
            M = Chebyshev(matrix, degree=4)
            vector = wp.float64 if block_size == 1 else wp.vec2d
            x = wp.array(x_np.reshape(-1, block_size) if block_size > 1 else x_np, dtype=vector, device=device)
            z = wp.zeros_like(x)
            M.matvec(x, z, z, 1.0, 0.0)
            results.append((M.max_eigenvalue, z.numpy().ravel()))
        test.assertEqual(results[0][0], results[1][0])
        np.testing.assert_allclose(results[1][1], results[0][1], rtol=1.0e-14, atol=1.0e-14)


def test_chebyshev_cached_views(test, device):
    """Cached flat views of vector-valued arrays never serve stale data across new and recycled arrays."""
    dense = _poisson_2d(4, eps=0.5)
    M = Chebyshev(_bsr(dense, wp.float64, device, block_size=2), degree=3)
    reference = Chebyshev(_bsr(dense, wp.float64, device), degree=3)
    rng = np.random.default_rng(5)
    # More arrays than the cache holds, then freed and recreated ones.
    for _ in range(3):
        for _ in range(12):
            values = rng.normal(size=dense.shape[0])
            x = wp.array(values.reshape(-1, 2), dtype=wp.vec2d, device=device)
            z = wp.zeros_like(x)
            M.matvec(x, z, z, 1.0, 0.0)
            x_scalar = wp.array(values, dtype=wp.float64, device=device)
            z_scalar = wp.zeros_like(x_scalar)
            reference.matvec(x_scalar, z_scalar, z_scalar, 1.0, 0.0)
            np.testing.assert_allclose(z.numpy().ravel(), z_scalar.numpy(), rtol=1.0e-12, atol=1.0e-14)
            del x, z


def test_chebyshev_conditional_graph_solve(test, device):
    """CG and CR converge with the preconditioner inside one graph with a conditional solver loop."""
    if not wp.is_conditional_graph_supported():
        test.skipTest("conditional CUDA graphs are not supported")
    dense = _poisson_2d(12, eps=0.2)
    A = _bsr(dense, wp.float64, device)
    M = Chebyshev(A, degree=4)
    b_np = np.random.default_rng(6).uniform(-1.0, 1.0, dense.shape[0])
    b = wp.array(b_np, dtype=wp.float64, device=device)
    x = wp.zeros_like(b)
    for solver in (cg, cr):
        with wp.ScopedDevice(device):
            # Eager warm-up loads every kernel module before capture.
            solver(A, b, x, M=M, tol=1.0e-10, maxiter=500)
            with wp.ScopedCapture(force_module_load=False) as capture:
                solver(A, b, x, M=M, tol=1.0e-10, maxiter=500, check_every=0, use_graph=True)
            x.zero_()
            wp.capture_launch(capture.graph)
        residual = dense @ x.numpy() - b_np
        test.assertLess(np.linalg.norm(residual), 1.0e-8 * np.linalg.norm(b_np))


def test_chebyshev_concurrent_streams(test, device):
    """One instance applied on concurrent streams never corrupts an output."""
    count = 2_000_000
    A = sp.bsr_diag(wp.full(count, 2.0, dtype=wp.float32, device=device))
    M = Chebyshev(A, degree=4, max_eigenvalue=1.5)
    stream0 = wp.Stream(device, priority=0)
    stream1 = wp.Stream(device, priority=-1)
    x0 = wp.full(count, 1.0, dtype=wp.float32, device=device)
    x1 = wp.array(np.linspace(1.0, 2.0, count, dtype=np.float32), device=device)
    z0, z1 = wp.zeros_like(x0), wp.zeros_like(x1)
    expected0, expected1 = wp.zeros_like(x0), wp.zeros_like(x1)
    M.matvec(x0, expected0, expected0, 1.0, 0.0)
    M.matvec(x1, expected1, expected1, 1.0, 0.0)
    wp.synchronize_device(device)
    expected0, expected1 = expected0.numpy(), expected1.numpy()
    test.assertFalse(np.allclose(expected0, expected1))
    for _ in range(50):
        # Zero each output on the stream that writes it so the memset stays ordered.
        with wp.ScopedStream(stream0, sync_enter=False, sync_exit=False):
            z0.zero_()
            M.matvec(x0, z0, z0, 1.0, 0.0)
        with wp.ScopedStream(stream1, sync_enter=False, sync_exit=False):
            z1.zero_()
            M.matvec(x1, z1, z1, 1.0, 0.0)
        wp.synchronize_device(device)
        np.testing.assert_array_equal(z0.numpy(), expected0)
        np.testing.assert_array_equal(z1.numpy(), expected1)


devices = get_test_devices()
cuda_devices = get_cuda_test_devices()


class TestChebyshev(unittest.TestCase):
    pass


add_function_test(TestChebyshev, "test_chebyshev_matches_reference", test_chebyshev_matches_reference, devices=devices)
add_function_test(TestChebyshev, "test_chebyshev_gershgorin_bound", test_chebyshev_gershgorin_bound, devices=devices)
add_function_test(TestChebyshev, "test_chebyshev_spd", test_chebyshev_spd, devices=devices)
add_function_test(
    TestChebyshev, "test_chebyshev_alpha_beta_aliasing", test_chebyshev_alpha_beta_aliasing, devices=devices
)
add_function_test(
    TestChebyshev, "test_chebyshev_block_matches_scalar", test_chebyshev_block_matches_scalar, devices=devices
)
add_function_test(TestChebyshev, "test_chebyshev_cg_cr", test_chebyshev_cg_cr, devices=devices)
add_function_test(TestChebyshev, "test_chebyshev_biharmonic", test_chebyshev_biharmonic, devices=devices)
add_function_test(TestChebyshev, "test_chebyshev_graph_capture", test_chebyshev_graph_capture, devices=cuda_devices)
add_function_test(TestChebyshev, "test_chebyshev_dtypes", test_chebyshev_dtypes, devices=devices)
add_function_test(TestChebyshev, "test_chebyshev_errors", test_chebyshev_errors, devices=devices)
add_function_test(TestChebyshev, "test_chebyshev_empty", test_chebyshev_empty, devices=devices)
add_function_test(TestChebyshev, "test_chebyshev_padded_input", test_chebyshev_padded_input, devices=devices)
add_function_test(TestChebyshev, "test_chebyshev_cached_views", test_chebyshev_cached_views, devices=devices)
add_function_test(
    TestChebyshev,
    "test_chebyshev_conditional_graph_solve",
    test_chebyshev_conditional_graph_solve,
    devices=cuda_devices,
)
add_function_test(
    TestChebyshev, "test_chebyshev_concurrent_streams", test_chebyshev_concurrent_streams, devices=cuda_devices
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
