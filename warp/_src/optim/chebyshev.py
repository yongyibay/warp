# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Jacobi-preconditioned Chebyshev polynomial preconditioning in Warp.

The operator applies a fixed polynomial in ``D^-1 A`` to ``D^-1 x``, computed with
the three-term Chebyshev recurrence (Saad, *Iterative Methods for Sparse Linear
Systems*, 2nd ed., Algorithm 12.1) started from a zero initial guess. Each
application costs ``degree - 1`` sparse matrix-vector products and no inner
products, so it does not add reductions or host synchronizations to a solver
iteration.
"""

import math
from functools import lru_cache
from typing import Any

import warp as wp
from warp._src import sparse as sp
from warp._src.optim.linear import LinearOperator, _as_scalar_array

__all__ = ["Chebyshev"]


def _block_entry(block_type, dtype):
    if block_type == dtype:

        @wp.func
        def entry(values: wp.array[block_type], e: int, k: int, c: int):
            return dtype(values[e])

    else:

        @wp.func
        def entry(values: wp.array[block_type], e: int, k: int, c: int):
            return dtype(values[e][k, c])

    return entry


@lru_cache(None)
def _diagonal_kernel(block_type, dtype):
    """Create a kernel inverting the diagonal of each scalar row and flagging invalid rows."""
    block_size = 1 if block_type == dtype else block_type._shape_[0]
    entry = _block_entry(block_type, dtype)

    @wp.kernel(enable_backward=False, module="unique")
    def diagonal(
        offsets: wp.array[int],
        row_counts: wp.array[int],
        columns: wp.array[int],
        values: wp.array[block_type],
        inv_diag: wp.array[dtype],
        status: wp.array[int],
    ):
        r = wp.tid()
        block_row = r // wp.static(block_size)
        k = r % wp.static(block_size)
        d = dtype(0)
        for e in range(offsets[block_row], sp._bsr_row_end(offsets, row_counts, block_row)):
            for c in range(wp.static(block_size)):
                if columns[e] * wp.static(block_size) + c == r:
                    d = entry(values, e, k, c)
        inv = dtype(1) / d
        # The inverse can overflow even for a positive diagonal, for example in float16.
        if d > dtype(0) and wp.isfinite(d) and wp.isfinite(inv):
            inv_diag[r] = inv
        else:
            inv_diag[r] = dtype(0)
            wp.atomic_add(status, 0, 1)

    return diagonal


@lru_cache(None)
def _bound_kernel(block_type, dtype):
    """Create a kernel computing two Gershgorin bounds on the spectrum of ``D^-1 A`` for each scalar row.

    ``bounds[0]`` takes the maximum of the row sums of ``|D^-1 A|`` and ``bounds[1]`` of the row sums of
    ``|D^-1/2 A D^-1/2|``. Both matrices have the spectrum of ``D^-1 A``, so each maximum bounds it.
    """
    # float16 has no atomic maximum; accumulate its bounds in float32.
    bound_type = wp.float32 if dtype == wp.float16 else dtype
    block_size = 1 if block_type == dtype else block_type._shape_[0]
    entry = _block_entry(block_type, dtype)

    @wp.kernel(enable_backward=False, module="unique")
    def gershgorin(
        offsets: wp.array[int],
        row_counts: wp.array[int],
        columns: wp.array[int],
        values: wp.array[block_type],
        inv_diag: wp.array[dtype],
        bounds: wp.array[bound_type],
        status: wp.array[int],
    ):
        r = wp.tid()
        block_row = r // wp.static(block_size)
        k = r % wp.static(block_size)
        inv_r = bound_type(inv_diag[r])
        row_sum = bound_type(0)
        scaled_sum = bound_type(0)
        for e in range(offsets[block_row], sp._bsr_row_end(offsets, row_counts, block_row)):
            for c in range(wp.static(block_size)):
                a = bound_type(wp.abs(entry(values, e, k, c)))
                row_sum += a
                scaled_sum += a * wp.sqrt(inv_r * bound_type(inv_diag[columns[e] * wp.static(block_size) + c]))
        row_bound = row_sum * inv_r
        if wp.isfinite(row_bound) and wp.isfinite(scaled_sum):
            wp.atomic_max(bounds, 0, row_bound)
            wp.atomic_max(bounds, 1, scaled_sum)
        else:
            wp.atomic_add(status, 0, 1)

    return gershgorin


@wp.kernel(enable_backward=False)
def _chebyshev_first(
    inv_diag: wp.array[Any],
    x: wp.array[Any],
    r: wp.array[Any],
    d: wp.array[Any],
    u: wp.array[Any],
    scale: Any,
):
    # r = x; d = u = D^-1 x / theta
    i = wp.tid()
    xi = x[i]
    di = scale * inv_diag[i] * xi
    r[i] = xi
    d[i] = di
    u[i] = di


@wp.kernel(enable_backward=False)
def _chebyshev_step(
    inv_diag: wp.array[Any],
    r: wp.array[Any],
    d: wp.array[Any],
    u: wp.array[Any],
    c_d: Any,
    c_r: Any,
):
    # d = c_d * d + c_r * D^-1 r; u += d
    i = wp.tid()
    di = c_d * d[i] + c_r * inv_diag[i] * r[i]
    d[i] = di
    u[i] = u[i] + di


@wp.kernel(enable_backward=False)
def _chebyshev_last(
    inv_diag: wp.array[Any],
    r: wp.array[Any],
    d: wp.array[Any],
    u: wp.array[Any],
    y: wp.array[Any],
    z: wp.array[Any],
    c_d: Any,
    c_r: Any,
    alpha: Any,
    beta: Any,
):
    # Final recurrence step fused with z = alpha * u + beta * y
    i = wp.tid()
    result = alpha * (u[i] + c_d * d[i] + c_r * inv_diag[i] * r[i])
    if beta != type(beta)(0):
        result += beta * y[i]
    z[i] = result


@wp.kernel(enable_backward=False)
def _chebyshev_single(
    inv_diag: wp.array[Any],
    x: wp.array[Any],
    y: wp.array[Any],
    z: wp.array[Any],
    alpha: Any,
    beta: Any,
):
    # Degree one: z = alpha * D^-1 x / theta + beta * y, with the 1 / theta folded into alpha
    i = wp.tid()
    result = alpha * inv_diag[i] * x[i]
    if beta != type(beta)(0):
        result += beta * y[i]
    z[i] = result


class Chebyshev(LinearOperator):
    """Build a Jacobi-preconditioned Chebyshev polynomial preconditioner for an SPD BSR matrix.

    This :class:`warp.optim.linear.LinearOperator` applies ``M = p(D^-1 A) D^-1``, where
    ``D`` is the diagonal of ``A`` and ``p`` is the polynomial of degree ``degree - 1`` for
    which the residual polynomial ``1 - t p(t)`` is the shifted and scaled Chebyshev
    polynomial of degree ``degree`` on the interval ``[lower_fraction * max_eigenvalue,
    max_eigenvalue]``. ``M x`` equals ``degree`` Chebyshev iterations for ``A u = x``
    started from ``u = 0``.

    When ``max_eigenvalue`` is at least the largest eigenvalue of ``D^-1 A``, ``p`` is
    positive on the spectrum, so ``M`` is symmetric positive definite and can be passed
    as ``M`` to :func:`warp.optim.linear.cg` or :func:`warp.optim.linear.cr`. The residual
    polynomial is then below 1 in magnitude on the spectrum, so ``I - M A`` is a contraction
    in the ``A``-norm and a symmetric multigrid cycle that smooths with ``M`` stays SPD. The
    default bound always satisfies this condition.

    Each application performs ``degree - 1`` sparse matrix-vector products with ``A`` and
    no inner products. ``degree=1`` is a scaled Jacobi preconditioner.

    Args:
        A: Square :class:`warp.sparse.BsrMatrix` with square blocks and ``float16``,
            ``float32`` or ``float64`` scalar entries, and positive, finite diagonal
            entries. Symmetry and positive definiteness are caller preconditions, not
            checked.
        degree: Degree of the residual polynomial, in [1, 64], equal to the number of
            diagonal scalings per application.
        lower_fraction: Lower end of the target interval as a fraction of
            ``max_eigenvalue``, in (0, 1). Smaller values damp a wider part of the
            spectrum, as suits a standalone preconditioner. As a multigrid smoother, where
            only the upper part of the spectrum needs damping, ``degree=2`` with
            ``lower_fraction=0.1`` is a good starting point.
        max_eigenvalue: Upper bound on the eigenvalues of ``D^-1 A``. ``None`` uses the
            smaller of two Gershgorin bounds, ``max_i sum_j |a_ij| / a_ii`` and
            ``max_i sum_j |a_ij| / sqrt(a_ii a_jj)``, computed on the device. Both are valid
            because ``D^-1/2 A D^-1/2`` is similar to ``D^-1 A``; the second is often
            tighter when neighboring diagonal entries differ widely, as in cut-cell matrices.

    Attributes:
        max_eigenvalue: Upper end of the target interval.
        lower_fraction: Lower end of the target interval, relative to ``max_eigenvalue``.
        degree: Degree of the residual polynomial.

    Note:
        Construction synchronizes to read the eigenvalue bound and validate the diagonal,
        and cannot be captured. Application is CUDA graph-capturable after warming up the
        kernels, including inside the conditional graph loop of the iterative solvers.
        Applications share scratch vectors, so applications on different streams are
        ordered against each other and never overlap. Rebuild after changing ``A``.

    Raises:
        TypeError: The matrix scalar type is unsupported.
        ValueError: The matrix shape or an option is invalid, or a diagonal entry is
            missing, nonpositive or nonfinite.

    Example:
        >>> from warp.optim.linear import Chebyshev, cg
        >>> from warp.sparse import bsr_from_triplets
        >>> n = 100
        >>> i = np.arange(n)
        >>> rows = wp.array(np.concatenate([i, i[1:], i[:-1]]), dtype=int)
        >>> cols = wp.array(np.concatenate([i, i[:-1], i[1:]]), dtype=int)
        >>> vals = wp.array(np.concatenate([np.full(n, 2.0), np.full(2 * n - 2, -1.0)]), dtype=wp.float64)
        >>> A = bsr_from_triplets(n, n, rows, cols, vals)
        >>> M = Chebyshev(A, degree=4)
        >>> M.max_eigenvalue
        2.0
        >>> b = wp.ones(n, dtype=wp.float64)
        >>> x = wp.zeros(n, dtype=wp.float64)
        >>> niter, residual, tolerance = cg(A, b, x, tol=1.0e-8, M=M)
        >>> bool(residual <= tolerance)
        True
    """

    def __init__(
        self,
        A: sp.BsrMatrix,
        degree: int = 4,
        lower_fraction: float = 0.01,
        max_eigenvalue: float | None = None,
    ):
        if not isinstance(A, sp.BsrMatrix) or A.shape[0] != A.shape[1] or A.block_shape[0] != A.block_shape[1]:
            raise ValueError("Chebyshev requires a square BSR matrix with square blocks")
        if A.scalar_type not in (wp.float16, wp.float32, wp.float64):
            raise TypeError("Chebyshev supports float16, float32 and float64")
        if not isinstance(degree, int) or not 1 <= degree <= 64:
            raise ValueError("degree must be an integer in [1, 64]")
        if not 0.0 < lower_fraction < 1.0:
            raise ValueError("lower_fraction must be in (0, 1)")
        if max_eigenvalue is not None and not 0.0 < max_eigenvalue < math.inf:
            raise ValueError("max_eigenvalue must be positive and finite")

        n = A.shape[0]
        dtype, device = A.scalar_type, A.device
        self._inv_diag = wp.empty(n, dtype=dtype, device=device)
        bounds = wp.zeros(2, dtype=wp.float32 if dtype == wp.float16 else dtype, device=device)
        status = wp.zeros(1, dtype=int, device=device)
        wp.launch(
            _diagonal_kernel(A.dtype, dtype),
            n,
            [A.offsets, A.row_counts, A.columns, A.values, self._inv_diag, status],
            device=device,
        )
        wp.launch(
            _bound_kernel(A.dtype, dtype),
            n,
            [A.offsets, A.row_counts, A.columns, A.values, self._inv_diag, bounds, status],
            device=device,
        )
        invalid = int(status.numpy()[0])
        if invalid:
            raise ValueError(f"Chebyshev requires finite positive diagonals ({invalid} invalid rows)")
        if max_eigenvalue is None:
            # Each bound is at least 1 for any nonempty matrix with a positive diagonal. An empty
            # matrix has no spectrum, so any positive value works.
            max_eigenvalue = float(bounds.numpy().min()) if n > 0 else 1.0

        self.degree = degree
        self.lower_fraction = float(lower_fraction)
        self.max_eigenvalue = float(max_eigenvalue)

        # The recurrence coefficients depend only on the interval and the degree, so they
        # are computed once here and passed to the kernels as constants.
        upper = self.max_eigenvalue
        lower = self.lower_fraction * upper
        theta = 0.5 * (upper + lower)
        delta = 0.5 * (upper - lower)
        sigma = theta / delta
        rho = 1.0 / sigma
        self._scale = 1.0 / theta
        self._coefficients = []
        for _ in range(degree - 1):
            rho_next = 1.0 / (2.0 * sigma - rho)
            self._coefficients.append((rho_next * rho, 2.0 * rho_next / delta))
            rho = rho_next

        # Persistent scratch vectors, so application allocates nothing and can run inside
        # a conditional graph body. Applications on different CUDA streams are ordered
        # against each other through an event.
        if degree > 1:
            block_dtype = dtype if A.block_shape[0] == 1 else wp.types.vector(length=A.block_shape[0], dtype=dtype)
            self._r = wp.empty(A.nrow, dtype=block_dtype, device=device)
            self._d = wp.empty(A.nrow, dtype=block_dtype, device=device)
            self._u = wp.empty(A.nrow, dtype=block_dtype, device=device)
            self._r_flat = _as_scalar_array(self._r)
            self._d_flat = _as_scalar_array(self._d)
            self._u_flat = _as_scalar_array(self._u)
        self._event = wp.Event(device) if device.is_cuda else None
        self._last_stream = None
        self._views = {}
        self._A = A
        super().__init__(A.shape, A.dtype, device, self._apply)
        if device.is_cuda:
            wp.synchronize_stream(device.stream)

    def _flat(self, vector):
        """Return a flat scalar view of ``vector``, cached so repeated applications skip the view setup."""
        if vector.dtype == self.scalar_type and vector.ndim == 1:
            return vector
        key = (vector.ptr, vector.shape, vector.dtype)
        entry = self._views.get(key)
        if entry is None:
            if len(self._views) >= 8:
                self._views.clear()
            # The entry keeps ``vector`` alive, so its address cannot be reused while cached.
            entry = (vector, vector.view(self.scalar_type).flatten())
            self._views[key] = entry
        return entry[1]

    def _order_streams(self, device):
        # Outside graph capture, order this application after the previous one on any other
        # stream, since both share the scratch vectors. Inside capture the graph's own
        # dependencies apply and events must not be recorded or waited on.
        stream = device.stream if device.is_cuda and not device.stream.is_capturing else None
        if stream is not None and stream is not self._last_stream:
            last = self._last_stream
            if last is not None and not last.is_capturing:
                last.record_event(self._event)
                stream.wait_event(self._event)
            self._last_stream = stream

    def _apply(self, x, y, z, alpha, beta):
        device = self.device
        dtype = self.scalar_type
        n = self.shape[0]
        xf, yf, zf = (self._flat(v) for v in (x, y, z))
        if self.degree == 1:
            wp.launch(
                _chebyshev_single,
                n,
                [self._inv_diag, xf, yf, zf, dtype(float(alpha) * self._scale), dtype(float(beta))],
                device=device,
            )
            return

        self._order_streams(device)
        # x is fully consumed by the first kernel and y only by the last, so x, y and z may alias.
        wp.launch(
            _chebyshev_first,
            n,
            [self._inv_diag, xf, self._r_flat, self._d_flat, self._u_flat, dtype(self._scale)],
            device=device,
        )
        last = len(self._coefficients) - 1
        for step, (c_d, c_r) in enumerate(self._coefficients):
            sp.bsr_mv(self._A, self._d, self._r, alpha=-1.0, beta=1.0)
            if step < last:
                wp.launch(
                    _chebyshev_step,
                    n,
                    [self._inv_diag, self._r_flat, self._d_flat, self._u_flat, dtype(c_d), dtype(c_r)],
                    device=device,
                )
            else:
                wp.launch(
                    _chebyshev_last,
                    n,
                    [
                        self._inv_diag,
                        self._r_flat,
                        self._d_flat,
                        self._u_flat,
                        yf,
                        zf,
                        dtype(c_d),
                        dtype(c_r),
                        dtype(float(alpha)),
                        dtype(float(beta)),
                    ],
                    device=device,
                )
