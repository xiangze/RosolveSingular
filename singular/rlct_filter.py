"""
rlct_filter.py -- Python (sympy / scipy (linprog, qr) / numpy / python-flint) port of
rlct_filter.lib:  stratify -> lci/lc test -> "lambda = c/2" test for the RLCT of
K = sum f_i^2 at a point (shifted to the origin).

What maps over 1:1 from Singular
  * Jacobians, ranks over Q and over Q(t) (real-arc check)     -> sympy DomainMatrix
  * Groebner bases (global orders) and Krull dimension          -> sympy.groebner
  * local number of generators mu(I_0) = dim I/mI               -> truncated linear
                                                                   algebra mod p (flint)
What has NO sympy/scipy equivalent and is replaced
  * minAssGTZ (primary decomposition)  -> numerical sampling of X near 0
                                          (Gauss-Newton projection + SVD ranks);
                                          component *count* only structurally (RRR)
  * local orderings (ds, standard bases) -> truncation mod m^N  /  homogeneity
  * bfct (Bernstein-Sato via D-modules) -> (a) rigorous UPPER bound lambda <= 1/t
                                             from the Newton polyhedron of K (linprog),
                                             equality if K is non-degenerate;
                                          (b) numerical estimate of the REAL lambda and m
                                             by replica-exchange MCMC:  beta*E_beta[K] =
                                             lambda - (m-1)/log(beta) + o(1/log beta)
  Consequence: the Python version proves the upper bound lambda <= c/2 and the
  smooth case; the lower bound lct_C = c (the log-canonical test) is replaced by
  numerical evidence.  (Hybrid option: call Singular's bfct via subprocess.)
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
import sympy as sp
from scipy.linalg import qr
from scipy.optimize import linprog
from sympy.polys.matrices import DomainMatrix

try:
    import flint
except ImportError:  # pragma: no cover
    flint = None

P_MOD = 2_147_483_629  # prime < 2^31


# --------------------------------------------------------------------------
# exact algebra
# --------------------------------------------------------------------------

def jacobian(F, X):
    return sp.Matrix(F).jacobian(X)


def rank_over(M: sp.Matrix, domain=None) -> int:
    dm = DomainMatrix.from_Matrix(M)
    if domain is not None:
        dm = dm.convert_to(domain)
    else:
        dm = dm.to_field()
    return dm.rank()


def gb_dimension(F, X) -> int:
    """Krull dimension of Q[X]/(F) from leading monomials of a grevlex GB.
    For homogeneous F this equals the local dimension at 0 (X is a cone)."""
    G = sp.groebner(F, *X, order="grevlex")
    n = len(X)
    supports = []
    for g in G.exprs:
        lm = sp.Poly(g, *X).monoms(order="grevlex")[0]
        supports.append(frozenset(i for i, e in enumerate(lm) if e > 0))
    if any(len(s) == 0 for s in supports):
        return -1  # unit ideal
    for size in range(n, -1, -1):
        for S in itertools.combinations(range(n), size):
            S = frozenset(S)
            if not any(s <= S for s in supports):
                return size
    return 0


def _mod_p(q: sp.Rational) -> int:
    q = sp.Rational(q)
    return (int(q.p) % P_MOD) * pow(int(q.q) % P_MOD, -1, P_MOD) % P_MOD


def _rank_mod_p(rows: list[dict], ncols: int) -> int:
    if not rows:
        return 0
    if flint is not None:
        M = flint.nmod_mat(len(rows), ncols, P_MOD)
        for i, r in enumerate(rows):
            for j, v in r.items():
                M[i, j] = v
        return M.rank()
    A = np.zeros((len(rows), ncols), dtype=np.int64)  # numpy fallback
    for i, r in enumerate(rows):
        for j, v in r.items():
            A[i, j] = v
    rk, col = 0, 0
    for col in range(ncols):
        piv = np.nonzero(A[rk:, col])[0]
        if piv.size == 0:
            continue
        p = rk + piv[0]
        A[[rk, p]] = A[[p, rk]]
        A[rk] = A[rk] * pow(int(A[rk, col]), -1, P_MOD) % P_MOD
        nz = np.nonzero(A[:, col])[0]
        nz = nz[nz != rk]
        A[nz] = (A[nz] - np.outer(A[nz, col], A[rk])) % P_MOD
        rk += 1
        if rk == len(rows):
            break
    return rk


def local_mu(F, X, max_cols=4000):
    """mu(I_0) = dim_k I/mI at 0, via mu_N = dim (I+m^N)/(mI+m^N).
    mu_N is non-decreasing in N and equals mu for N >> 0 (Artin-Rees).
    Returns (mu_N at the largest N that fits, N, stable_flag)."""
    n = len(X)
    polys = [sp.Poly(f, *X) for f in F]
    terms = [{m: _mod_p(c) for m, c in p.terms()} for p in polys]
    ords = [min(sum(m) for m in t) for t in terms]
    assert all(o >= 1 for o in ords), "all f_i must vanish at 0"
    maxdeg = max(p.total_degree() for p in polys)
    history = []
    N = max(ords) + 1
    while True:
        mons = [m for d in range(N) for m in _monomials(n, d)]
        if len(mons) > max_cols:
            break
        idx = {m: i for i, m in enumerate(mons)}
        rows_all, rows_m = [], []
        for t, o in zip(terms, ords):
            for d in range(N - o):
                for beta in _monomials(n, d):
                    row = {}
                    for m, c in t.items():
                        e = tuple(a + b for a, b in zip(m, beta))
                        if sum(e) < N:
                            j = idx[e]
                            row[j] = (row.get(j, 0) + c) % P_MOD
                    row = {j: v for j, v in row.items() if v}
                    if row:
                        rows_all.append(row)
                        if d >= 1:
                            rows_m.append(row)
        mu_N = _rank_mod_p(rows_all, len(mons)) - _rank_mod_p(rows_m, len(mons))
        history.append((N, mu_N))
        if N > maxdeg + 2:
            break
        N += 1
    N, mu_N = history[-1]
    stable = len(history) >= 2 and history[-2][1] == mu_N
    return mu_N, N, stable


def _monomials(n, d):
    for c in itertools.combinations_with_replacement(range(n), d):
        e = [0] * n
        for i in c:
            e[i] += 1
        yield tuple(e)


# --------------------------------------------------------------------------
# numerics: sampling X near the origin
# --------------------------------------------------------------------------

def gauss_newton(fun, jac, w0, iters=200, tol=1e-13):
    """Minimum-norm Gauss-Newton  w <- w - J^+ F(w): projects w0 onto {F = 0}
    (quadratic convergence at smooth reduced points, linear at singular ones)."""
    w = np.array(w0, dtype=float)
    for _ in range(iters):
        Fw = fun(w)
        if np.linalg.norm(Fw) < tol:
            break
        w = w - np.linalg.lstsq(jac(w), Fw, rcond=None)[0]
        if not np.all(np.isfinite(w)):
            break
    return w


def _num_rank(J, rtol=1e-7):
    s = np.linalg.svd(J, compute_uv=False)
    return int(np.sum(s > rtol * max(1.0, s[0])))


def sample_codims(F, X, radius=0.5, nsamp=300, seed=0):
    """Project random points of the box onto X (Levenberg-Marquardt) and record
    the numerical Jacobian rank at the limit points.  At a generic (smooth,
    reduced) point the rank is the codimension of its component."""
    rng = np.random.default_rng(seed)
    n = len(X)
    f = sp.lambdify(X, F, "numpy")
    jf = sp.lambdify(X, jacobian(F, X), "numpy")
    fun = lambda w: np.atleast_1d(np.asarray(f(*w), dtype=float))
    jac = lambda w: np.atleast_2d(np.asarray(jf(*w), dtype=float))
    ranks = []
    for _ in range(nsamp):
        w0 = radius * rng.uniform(-1, 1, n)
        w = gauss_newton(fun, jac, w0)
        if np.all(np.isfinite(w)) and np.linalg.norm(fun(w)) < 1e-10 and np.linalg.norm(w) < 3 * radius:
            ranks.append(_num_rank(jac(w)))
    vals, counts = np.unique(ranks, return_counts=True)
    return dict(zip(vals.tolist(), counts.tolist()))


def manifold_certificate(F, X, q, c, nsamp=40, rad=1e-3, seed=1):
    """Numerical certificate that q is a smooth point of X of codimension c:
    choose c generators with an independent Jacobian at q, sample their common
    zero set near q, and check the remaining generators vanish there."""
    rng = np.random.default_rng(seed)
    f = sp.lambdify(X, F, "numpy")
    jf = sp.lambdify(X, jacobian(F, X), "numpy")
    J = np.asarray(jf(*q), dtype=float)
    _, _, piv = qr(J.T, pivoting=True)
    sel = sorted(piv[:c])
    if _num_rank(J[sel]) < c:
        return False
    rest = [i for i in range(len(F)) if i not in sel]
    fs = lambda w: np.asarray(f(*w), dtype=float)[sel]
    js = lambda w: np.asarray(jf(*w), dtype=float)[sel]
    worst = 0.0
    for _ in range(nsamp):
        w0 = np.asarray(q, dtype=float) + rad * rng.standard_normal(len(X))
        w = gauss_newton(fs, js, w0)
        if rest:
            worst = max(worst, float(np.max(np.abs(np.asarray(f(*w), dtype=float)[rest]))))
    return worst < 1e-9


def arc_check(F, X, arc, t, c, t_values=(sp.Rational(1, 10), sp.Rational(1, 100))):
    """Exact: F(arc(t)) = 0 and rank Jac(arc(t)) = c over Q(t).
    Numerical: at arc(t0), t0 in t_values, X is locally the smooth manifold
    cut out by c of the generators (=> real points of dimension n-c near 0)."""
    sub = dict(zip(X, arc))
    on_X = all(sp.expand(f.subs(sub)) == 0 for f in F)
    J = jacobian(F, X).subs(sub)
    rk = rank_over(J, sp.QQ.frac_field(t))
    cert = all(manifold_certificate(F, X, [float(a.subs(t, tv)) for a in arc], c)
               for tv in t_values) if (on_X and rk == c) else False
    return on_X, rk, cert


# --------------------------------------------------------------------------
# replacements for the b-function
# --------------------------------------------------------------------------

def newton_upper_bound(K, X):
    """lambda(K) <= 1/t0, t0 = Newton distance of K at 0 (K >= 0 analytic).
    Equality when K is non-degenerate w.r.t. its Newton polyhedron."""
    S = np.array(sp.Poly(sp.expand(K), *X).monoms(), dtype=float)
    s, n = S.shape
    # variables: weights l_1..l_s >= 0, t ; minimise t
    c = np.r_[np.zeros(s), 1.0]
    A_ub = np.c_[S.T, -np.ones(n)]          # sum l_k S_k,i - t <= 0
    A_eq = np.r_[np.ones(s), 0.0][None, :]  # sum l_k = 1
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(n), A_eq=A_eq, b_eq=[1.0],
                  bounds=[(0, None)] * s + [(0, None)], method="highs")
    t0 = Fraction(res.fun).limit_denominator(1000)
    return 1 / t0


def estimate_lambda(F, X, radius=1.0, betas=None, chains_per_beta=200, nsweeps=3000,
                    seed=0):
    """Replica-exchange (parallel tempering) random-walk Metropolis on the box
    [-radius, radius]^n with density ~ exp(-beta K), K = sum f_i^2.
    Fits beta*E_beta[K] = lambda - (m-1)/log(beta) on the upper half of the
    ladder.  This is the thermodynamic (WBIC / LLC-type) estimator of the REAL
    lambda; it is evidence, not proof (finite beta, slow log corrections)."""
    rng = np.random.default_rng(seed)
    n = len(X)
    f = sp.lambdify(X, F, "numpy")

    def K(W):
        vals = f(*W.T)
        return sum(np.asarray(v, dtype=float) ** 2 * np.ones(W.shape[0]) for v in vals)

    if betas is None:
        betas = np.geomspace(1e0, 1e6, 25)
    L, C = len(betas), chains_per_beta
    W = radius * rng.uniform(-1, 1, (L, C, n))
    kW = K(W.reshape(-1, n)).reshape(L, C)
    step = np.repeat((0.3 * radius / np.sqrt(betas) ** 0.5)[:, None], C, axis=1)
    sums = np.zeros(L); cnt = 0
    burn = nsweeps // 3
    for sweep in range(nsweeps):
        P = W + step[..., None] * rng.standard_normal((L, C, n))
        inside = np.all(np.abs(P) <= radius, axis=2)
        kP = np.where(inside, K(np.clip(P, -radius, radius).reshape(-1, n)).reshape(L, C), np.inf)
        acc = np.log(rng.uniform(size=(L, C))) < -betas[:, None] * (kP - kW)
        W[acc], kW[acc] = P[acc], kP[acc]
        if sweep < burn:
            step *= np.where(acc, 1.02, 0.99)                    # ~1/3 acceptance
        # replica exchange between neighbouring temperatures (even/odd pairs)
        for k in range(sweep % 2, L - 1, 2):
            d = (betas[k + 1] - betas[k]) * (kW[k + 1] - kW[k])
            sw = np.log(rng.uniform(size=C)) < d
            W[k, sw], W[k + 1, sw] = W[k + 1, sw].copy(), W[k, sw].copy()
            kW[k, sw], kW[k + 1, sw] = kW[k + 1, sw].copy(), kW[k, sw].copy()
        if sweep >= burn:
            sums += kW.mean(axis=1); cnt += 1
    out = betas * sums / cnt
    hi = betas >= np.sqrt(betas[0] * betas[-1])          # upper half of the ladder
    A = np.c_[np.ones(hi.sum()), -1.0 / np.log(betas[hi])]
    (lam, m1), *_ = np.linalg.lstsq(A, out[hi], rcond=None)
    return dict(lam=float(lam), m=float(m1 + 1), raw=float(out[-1]))


# --------------------------------------------------------------------------
# the filter
# --------------------------------------------------------------------------

@dataclass
class Report:
    n: int
    c: int
    c_source: str
    rank_hist: dict
    mu: int
    mu_N: int
    mu_stable: bool
    lci: bool
    smooth: bool
    arc: tuple | None
    newton_ub: Fraction
    mcmc: dict | None
    verdict: str
    lam_c2: Fraction = field(default=None)


def rlct_filter(F, X, arc=None, t=None, homogeneous=None, exact_dim_max_vars=8,
                mcmc=True, mcmc_radius=1.0, verbose=True) -> Report:
    F = [sp.expand(f) for f in F if sp.expand(f) != 0]
    n = len(X)
    if homogeneous is None:
        homogeneous = all(sp.Poly(f, *X).is_homogeneous for f in F)

    # 1. stratification (numerical) + exact dimension when it is local
    hist = sample_codims(F, X, radius=0.5)
    tot = sum(hist.values())
    c_num = min(r for r, k in hist.items() if k >= 0.1 * tot)
    c, src = c_num, "numerical sampling"
    if homogeneous and n <= exact_dim_max_vars:
        d = gb_dimension(F, X)
        c, src = n - d, "Groebner (homogeneous => local)"
        if c != c_num:
            src += f" [sampling said {c_num}]"

    # 2. local algebra
    mu_N, N, stable = local_mu(F, X)
    lci = (mu_N == c and stable) or (len(F) == c)
    J0 = jacobian(F, X).subs({x: 0 for x in X})
    smooth = rank_over(J0) == c

    # 3. real arc
    arc_res = arc_check(F, X, arc, t, c) if arc is not None else None
    arc_ok = bool(arc_res and arc_res[0] and arc_res[1] == c and arc_res[2])

    # 4. bounds that replace the b-function
    K = sum(f ** 2 for f in F)
    nub = newton_upper_bound(K, X)
    est = estimate_lambda(F, X, radius=mcmc_radius) if mcmc else None

    # 5. verdict
    lam = Fraction(c, 2)
    if smooth:
        v = f"PROVED lambda = c/2 = {lam}, m = 1 (smooth at 0)"
    elif nub < lam:
        # the Newton polyhedron alone shows the singularity lowers lambda
        v = f"PROVED lambda <= {nub} < c/2 = {lam} (Newton): resolution needed"
        if est is not None:
            v += f"; MCMC lambda ~ {est['lam']:.3f}"
    elif arc_ok:
        v = f"PROVED lambda <= c/2 = {lam}"
        if est is not None:
            lo, hi = sorted((est["raw"], est["lam"]))
            agree = lo - 0.05 <= float(lam) <= hi + 0.05
            v += (f"; MCMC lambda in [{lo:.3f}, {hi:.3f}] " +
                  ("=> consistent with lambda = c/2" if agree else "=> MCMC disagrees (inconclusive)"))
    else:
        v = f"no real arc: only lambda <= {nub} (Newton)"
        if est is not None:
            v += f"; MCMC lambda ~ {est['lam']:.3f}"

    rep = Report(n, c, src, hist, mu_N if stable else -1, mu_N, stable, lci, smooth,
                 arc_res, nub, est, v, lam)
    if verbose:
        print(f"  n = {n}, c = {c}  [{src}],  sampled Jacobian ranks {hist}")
        print(f"  mu_N(I_0) = {mu_N} (N = {N}, stable = {stable}),  lci: {lci},  smooth at 0: {smooth}")
        if arc_res:
            print(f"  real arc: on X {arc_res[0]}, rank over Q(t) = {arc_res[1]}, "
                  f"smooth-point certificate {arc_res[2]}")
        else:
            print("  real arc: none given")
        print(f"  Newton upper bound 1/t0 = {nub}")
        if est:
            print(f"  MCMC: lambda ~ {est['lam']:.3f}, m ~ {est['m']:.2f}  (beta*E[K] at max beta = {est['raw']:.3f})")
        print("  => " + v)
    return rep


# --------------------------------------------------------------------------
# reduced rank regression / 2-layer linear net
# --------------------------------------------------------------------------

def rrr_setup(M, N, H, r, seed=12345):
    """y = BAx, A: HxM, B: NxH, E[xx^T]=I, true B*A* = diag(1..1,0..) rank r.
    Coordinates shifted so that the true point is the origin.
    Returns F (entries of BA - B*A*), X, real arc, t."""
    a = sp.symbols(f"a1:{H*M+1}")
    b = sp.symbols(f"b1:{N*H+1}")
    X = list(a) + list(b)
    As = sp.zeros(H, M); Bs = sp.zeros(N, H)
    for i in range(r):
        As[i, i] = 1; Bs[i, i] = 1
    A = As + sp.Matrix(H, M, a)
    B = Bs + sp.Matrix(N, H, b)
    F = [e for e in sp.expand(B * A - Bs * As) if e != 0]

    # witness arc: A = [I_r 0; 0 t A0'], B = [I_r 0; 0 t B0'], B0'A0' = 0
    Mp, Np, Hp = M - r, N - r, H - r
    kbest = max(range(min(Hp, Mp) + 1),
                key=lambda k: (k * (Hp + Mp - k) + Np * (Hp - k), -k))
    t = sp.Symbol("t")
    rng = np.random.default_rng(seed)
    e = [sp.Integer(0)] * len(X)
    for i in range(kbest):
        e[(r + i) * M + (r + i)] = t
    for i in range(Np):
        for j in range(kbest, Hp):
            e[H * M + (r + i) * H + (r + j)] = int(rng.integers(1, 10)) * t
    return F, X, e, t


def rrr_top_strata(M, N, H, r):
    """number of rank strata of maximal dimension (= # top components, checked
    against Singular's minAssGTZ for all cases in run_examples)."""
    Mp, Np, Hp = M - r, N - r, H - r
    d = [k * (Hp + Mp - k) + Np * (Hp - k) for k in range(min(Hp, Mp) + 1)]
    return d.count(max(d))


def aoyagi_rrr(M, N, H, r):
    """Aoyagi & Watanabe, Neural Networks 18 (2005) 924-933."""
    if M + H < N + r:
        return Fraction(H * M - H * r + N * r, 2), 1
    if N + H < M + r:
        return Fraction(H * N - H * r + M * r, 2), 1
    if M + N < H + r:
        return Fraction(M * N, 2), 1
    lam = 2 * (H + r) * (M + N) - (M - N) ** 2 - (H + r) ** 2
    if (M + H + N + r) % 2:
        return Fraction(lam + 1, 8), 2
    return Fraction(lam, 8), 1
