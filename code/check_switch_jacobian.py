"""Checks of the fixed-horizon formulas used in the sufficiency proof.

For x' = A(x - p_I), p_0 = 0, b = -A p_1, and a switching word started in
mode `start` with switch times s_1 < ... < s_n in (0, T):
  (a) X_T = exp(AT) X_0 + Z, Z = int_0^T exp(A(T-s)) b 1{I_s = 1} ds,
      compared with a Runge-Kutta solution of the ODE;
  (b) dZ/ds_j = +/- exp(A(T-s_j)) b, compared with central differences;
  (c) the d x d minor of the first d switch-time derivatives is nonzero at
      random switch times when p_1 is cyclic, and vanishes identically when
      p_1 lies in a proper invariant subspace.
Matrices: a Jordan-type matrix in d = 3 and random nonnormal Hurwitz
matrices in d = 4, 5. Pure Python, fixed seeds.
"""
import math
import random


def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))]
            for i in range(len(A))]


def matvec(A, v):
    return [sum(a * x for a, x in zip(row, v)) for row in A]


def expm(A, t):
    d = len(A)
    M = [[A[i][j] * t for j in range(d)] for i in range(d)]
    nrm = max(sum(abs(x) for x in row) for row in M)
    sq = max(0, int(math.ceil(math.log2(nrm))) + 1) if nrm > 0 else 0
    M = [[x / 2**sq for x in row] for row in M]
    E = [[float(i == j) for j in range(d)] for i in range(d)]
    term = [row[:] for row in E]
    for k in range(1, 25):
        term = [[x / k for x in row] for row in matmul(term, M)]
        E = [[E[i][j] + term[i][j] for j in range(d)] for i in range(d)]
    for _ in range(sq):
        E = matmul(E, E)
    return E


def det(M):
    M = [row[:] for row in M]
    n, s = len(M), 1.0
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        if M[piv][c] == 0:
            return 0.0
        if piv != c:
            M[c], M[piv] = M[piv], M[c]
            s = -s
        s *= M[c][c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return s


def Z_of(A, b, T, times, start):
    """Displacement Z for switch times `times` starting in mode `start`."""
    edges = [0.0] + list(times) + [T]
    d = len(b)
    Z = [0.0] * d
    mode = start
    for lo, hi in zip(edges[:-1], edges[1:]):
        if mode == 1 and hi > lo:
            # int_lo^hi exp(A(T-s)) b ds = A^{-1}(exp(A(T-lo)) - exp(A(T-hi))) b
            v = [x - y for x, y in zip(matvec(expm(A, T - lo), b), matvec(expm(A, T - hi), b))]
            Z = [z + w for z, w in zip(Z, solve(A, v))]
        mode = 1 - mode
    return Z


def solve(A, v):
    n = len(A)
    M = [row[:] + [x] for row, x in zip(A, v)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]


def rk4(A, p1, x0, T, times, start, h=1e-3):
    edges = [0.0] + list(times) + [T]
    x, mode = x0[:], start
    for lo, hi in zip(edges[:-1], edges[1:]):
        c = p1 if mode == 1 else [0.0] * len(x0)
        f = lambda y: matvec(A, [yi - ci for yi, ci in zip(y, c)])
        n = max(1, int(math.ceil((hi - lo) / h)))
        dt = (hi - lo) / n
        for _ in range(n):
            k1 = f(x)
            k2 = f([a + dt / 2 * b for a, b in zip(x, k1)])
            k3 = f([a + dt / 2 * b for a, b in zip(x, k2)])
            k4 = f([a + dt * b for a, b in zip(x, k3)])
            x = [a + dt / 6 * (q + 2 * r + 2 * s + t) for a, q, r, s, t in zip(x, k1, k2, k3, k4)]
        mode = 1 - mode
    return x


def random_hurwitz(d, rng):
    N = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(d)]
    fro = math.sqrt(sum(x * x for row in N for x in row))
    # real parts of eigenvalues of N are at most its Frobenius norm
    return [[N[i][j] - (fro + 0.5) * (i == j) for j in range(d)] for i in range(d)]


def check(A, p1, label, rng, draws=200, T=3.0):
    d = len(A)
    b = [-x for x in matvec(A, p1)]
    # (a) variation of constants vs RK4 on one word with 2d switches
    times = sorted(rng.uniform(0, T) for _ in range(2 * d))
    x0 = [rng.uniform(-1, 1) for _ in range(d)]
    lhs = [u + v for u, v in zip(matvec(expm(A, T), x0), Z_of(A, b, T, times, 0))]
    rhs = rk4(A, p1, x0, T, times, 0)
    err_a = max(abs(u - v) for u, v in zip(lhs, rhs))
    # (b) derivative formula
    err_b, h = 0.0, 1e-5
    for j, sj in enumerate(times):
        tp = times[:]; tp[j] += h
        tm = times[:]; tm[j] -= h
        fd = [(u - v) / (2 * h) for u, v in zip(Z_of(A, b, T, tp, 0), Z_of(A, b, T, tm, 0))]
        w = matvec(expm(A, T - sj), b)
        sign = 1 if j % 2 == 1 else -1     # start in mode 0: odd-indexed (0-based even) switch enters mode 1
        err_b = max(err_b, max(abs(f - sign * x) for f, x in zip(fd, w)))
    # (c) d x d minors at random ordered times
    mins = []
    for _ in range(draws):
        s = sorted(rng.uniform(0, T) for _ in range(d))
        cols = [matvec(expm(A, T - t), b) for t in s]
        M = [[cols[j][i] for j in range(d)] for i in range(d)]
        scale = math.prod(math.sqrt(sum(x * x for x in c)) for c in cols)
        mins.append(abs(det(M)) / scale)
    mins.sort()
    print(f"{label}: |X_T - RK4| = {err_a:.1e}; max derivative error = {err_b:.1e}; "
          f"normalized |minor| over {draws} draws: median {mins[draws // 2]:.2e}, "
          f"max {mins[-1]:.2e}, number exactly 0: {sum(m == 0.0 for m in mins)}")


if __name__ == "__main__":
    rng = random.Random(20261209)
    J3 = [[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0], [0.0, 0.0, -1.0]]
    check(J3, [0.3, -0.2, 1.0], "d=3 Jordan block, cyclic p1", rng)
    for d in (4, 5):
        check(random_hurwitz(d, rng), [rng.uniform(-1, 1) for _ in range(d)],
              f"d={d} random nonnormal, random p1", rng)
    # control: p1 in the proper invariant subspace span(e1, e2) of the Jordan block
    check(J3, [1.0, 0.5, 0.0], "d=3 Jordan block, NON-cyclic p1 (control)", rng)
