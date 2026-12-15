r"""sos_cert.py — 有理数係数の平方和 (SOS) 証明書による λ の**下界**

なぜ要るか
----------
λ は体積の指数 `Vol{K ≤ ε} ≍ ε^λ` なので

- **上界** ⟸ 体積の下界 ⟸ `{K ≤ ε}` の**中に**領域を一つ示せばよい(τ、解消チャート)
- **下界** ⟸ 体積の上界 ⟸ `{K ≤ ε}` を**全部覆う**大域的な言明が要る

この非対称性のため、本リポジトリの下界経路 (`lc_filter` の L1/L2/L3、
`lemmas` の単調性) はいずれも実スケールで発火しない。ここでは

    K ≥ c·Q  (c > 0、原点の近傍)   ⟹   λ(K) ≥ λ(Q)

という **minorant** の形で下界を作り、その `≥` を**有理数係数の平方和**で
証明する。平方和は多項式等式なので、数値 SDP で見つけた後に**有理数で厳密に
検算**できる。これが「判定は厳密演算に載せる」という本件の方針と合う。

健全性の根拠
------------
`F − c·Q = Σ_k σ_k²`(`σ_k` は有理数係数の多項式)が**恒等式として**成り立てば
`F ≥ c·Q` が全点で成り立つ。等式の検算は有理数演算で完結するので、数値部分が
どれだけ荒くても結論は汚れない。**見つける**のは数値、**信じる**のは厳密。

API
---
`sos_minorant(F, variables, Q, ...) -> SOSResult`
    `F − c·Q` が SOS になる最大の有理数 `c > 0` を探し、厳密な証明書を返す。

`is_sos(F, variables, ...) -> SOSResult`
    `F` 自身が SOS かを判定する(`Q = 0`、`c = 0` の場合)。

`verify_sos(F, variables, c, Q, gram, basis) -> bool`
    証明書の**厳密な検算**。これだけで独立に確認できる。

仕組み
------
`F − cQ` を単項式ベクトル `m` の二次形式 `mᵀ G m` として表す。SOS であること
は「`G ⪰ 0` となる `G` が取れる」ことと同値で、`G` は `m` の単項式の積が
衝突する分だけ自由度を持つ(その自由度を張るのが「単項式関係のイデアル」)。

  1. 単項式基底 `m` を作る。**Newton 多面体で絞る**: `F − cQ` の Newton 多面体の
     半分に入らない単項式は SOS 分解に現れない (Reznick)。これで基底が劇的に
     小さくなる。
  2. `G = G_0 + Σ_t y_t E_t` と書く(`G_0` は特定の解、`E_t` は自由度)。
  3. `y` を数値で探す(cvxpy があれば SDP、無ければ交互射影)。
  4. `G` を**有理数に丸め**、`F − cQ − mᵀGm == 0` を記号で確認し、
     `G` の有理 LDLᵀ で `⪰ 0` を厳密に確認する。
  5. 丸めで `⪰ 0` が崩れたら、対角に有理数の余裕を足して再試行する。

限界(明記)
------------
- SOS は非負性の**十分条件**にすぎない。失敗は「`F ≥ cQ` が偽」ではなく
  「この基底では証明できなかった」である(次数を上げれば通ることがある)。
- `Q` は**こちらで与える**。良い `Q` を選ぶのが本質で、`newton_cert.py` が
  τ の LP から `Q` を自動で作る。
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import sympy as sp

__all__ = [
    "SOSResult", "sos_minorant", "is_sos", "verify_sos",
    "lambda_of_monomial_sum", "self_check",
]


# ----------------------------------------------------------------------
# 結果
# ----------------------------------------------------------------------

@dataclass
class SOSResult:
    """SOS 証明書。`ok` が True のときだけ他のフィールドに意味がある。"""

    ok: bool
    c: sp.Rational = sp.Integer(0)          # F - c*Q が SOS
    squares: List[sp.Expr] = field(default_factory=list)   # sigma_k
    weights: List[sp.Rational] = field(default_factory=list)  # 係数 (>0)
    basis: List[sp.Expr] = field(default_factory=list)     # 単項式ベクトル m
    gram: Optional[sp.Matrix] = None        # G (有理数、半正定値)
    reason: str = ""                        # 失敗の理由 / 成功の経路
    witness: Optional[Dict[sp.Symbol, sp.Rational]] = None  # F < cQ の反例
    notes: List[str] = field(default_factory=list)

    def report(self) -> str:
        L = ["######## SOS 証明書 ########"]
        if self.ok:
            L.append(f"  **成立**: F - ({self.c})*Q = Σ w_k σ_k²  "
                     f"({len(self.squares)} 個の平方、基底 {len(self.basis)})")
            L.append(f"  経路: {self.reason}")
            L.append("  => F >= c*Q が全点で成立 (有理数係数の恒等式として検算済み)")
        else:
            L.append(f"  **不成立**: {self.reason}")
            if self.witness is not None:
                w = {str(k): str(v) for k, v in self.witness.items() if v != 0}
                L.append(f"  反例 (F < c*Q となる点): {w}")
                L.append("  => この Q では下界は作れない (次数を上げても無理)")
            else:
                L.append("  => この基底では証明できなかった (偽の証明ではない)")
        for n in self.notes:
            L.append(f"  - {n}")
        return "\n".join(L)


# ----------------------------------------------------------------------
# 単項式の道具
# ----------------------------------------------------------------------

def _poly(F, variables) -> sp.Poly:
    return sp.Poly(sp.expand(F), *variables)


def _support(F, variables) -> List[Tuple[int, ...]]:
    return [tuple(m) for m in _poly(F, variables).monoms()]


def _half_newton_basis(F, variables) -> List[Tuple[int, ...]]:
    """SOS 分解に現れうる単項式の指数 (Reznick の半 Newton 多面体)。

    F = Σ σ_k² なら各 σ_k の単項式は (1/2)·Newton(F) に入る。ここでは
    凸包を作らずに**箱 + 偶数頂点 + 総次数**で絞る(12 変数で凸包は原理的に
    無理なので、健全に緩めた絞り方にする。基底が大きくなるだけで、正しさには
    影響しない)。
    """
    sup = _support(F, variables)
    n = len(variables)
    if not sup:
        return []
    # 各変数ごとの上限は (F に現れる最大次数)/2 の切り捨て
    cap = [max(m[i] for m in sup) // 2 for i in range(n)]
    dmax = max(sum(m) for m in sup) // 2
    dmin_even = 0
    # 偶数単項式 (2a) が F の support にある a は必ず基底に入れる
    forced = {tuple(x // 2 for x in m) for m in sup if all(x % 2 == 0 for x in m)}
    out = set(forced)
    ranges = [range(0, cap[i] + 1) for i in range(n)]
    total = 1
    for rg in ranges:
        total *= len(rg)
        if total > 400_000:
            break
    if total <= 400_000:
        for a in itertools.product(*ranges):
            if dmin_even <= sum(a) <= dmax:
                out.add(a)
    else:
        # 変数が多すぎる場合は support から構成的に作る (安全側に狭める)
        for m in sup:
            for i in range(n):
                a = [0] * n
                a[i] = m[i] // 2 if m[i] else 0
                out.add(tuple(a))
            out.add(tuple(x // 2 for x in m))
    return sorted(out)


def _mono(exp: Sequence[int], variables) -> sp.Expr:
    e = sp.Integer(1)
    for v, k in zip(variables, exp):
        if k:
            e *= v ** k
    return e


# ----------------------------------------------------------------------
# Gram 行列のパラメータ化
# ----------------------------------------------------------------------

def _gram_system(F, variables, basis):
    """mᵀ G m = F となる G の空間を作る。

    Returns (A, b, pairs) で、`A @ vec(G の上三角) = b` が制約。
    pairs[(i,j)] は基底の積 basis[i]*basis[j] の指数。
    """
    N = len(basis)
    # 単項式 -> その単項式を作る (i,j) の組
    byexp: Dict[Tuple[int, ...], List[Tuple[int, int]]] = {}
    for i in range(N):
        for j in range(i, N):
            e = tuple(a + b for a, b in zip(basis[i], basis[j]))
            byexp.setdefault(e, []).append((i, j))
    P = _poly(F, variables)
    coeff = {tuple(m): sp.Rational(c) for m, c in zip(P.monoms(), P.coeffs())}
    return byexp, coeff


def _solve_gram_affine(byexp, coeff, N):
    """G の成分に関する線形制約を解き、特殊解と自由度の基底を返す。

    各単項式 e について   Σ_{(i,j) ∈ byexp[e]} (1 if i==j else 2) G_ij = coeff[e]
    """
    idx = {}
    for e, ps in byexp.items():
        for (i, j) in ps:
            idx.setdefault((i, j), len(idx))
    rows, rhs = [], []
    exps = sorted(set(byexp) | set(coeff))
    for e in exps:
        row = [sp.Integer(0)] * len(idx)
        ps = byexp.get(e, [])
        if not ps:
            if coeff.get(e, 0) != 0:
                return None, None, None, f"単項式 {e} は基底の積で作れません"
            continue
        for (i, j) in ps:
            row[idx[(i, j)]] += 1 if i == j else 2
        rows.append(row)
        rhs.append(coeff.get(e, sp.Integer(0)))
    if not rows:
        return None, None, None, "制約が空です"
    A = sp.Matrix(rows)
    b = sp.Matrix(rhs)
    sol = sp.linsolve((A, b))
    if not sol:
        return None, None, None, "mᵀGm = F となる G が存在しません (基底不足)"
    sol = list(sol)[0]
    free = sorted({s for expr in sol for s in expr.free_symbols},
                  key=lambda s: s.name)
    return sol, free, idx, ""


def _build_matrix(sol, idx, N, subs=None):
    G = sp.zeros(N, N)
    for (i, j), k in idx.items():
        val = sol[k]
        if subs:
            val = val.subs(subs)
        G[i, j] = val
        G[j, i] = val
    return G


# ----------------------------------------------------------------------
# 厳密な半正定値判定 (有理数)
# ----------------------------------------------------------------------

def _rational_psd(G: sp.Matrix):
    """有理数行列が半正定値かを厳密に判定し、分解 (L, D) を返す。

    対称ピボット付きの LDLᵀ。D の対角が全て ≥ 0 なら半正定値。
    `(ok, squares_as_(weight, vector)) ` を返す。
    """
    n = G.rows
    A = [[sp.Rational(G[i, j]) for j in range(n)] for i in range(n)]
    perm = list(range(n))
    Lrows: List[Tuple[sp.Rational, List[sp.Rational]]] = []
    for step in range(n):
        # ピボット: 残りの対角で最大のもの
        p = max(range(step, n), key=lambda i: A[i][i])
        if A[p][p] < 0:
            return False, None, f"対角に負のピボット {A[p][p]} (半正定値でない)"
        if A[p][p] == 0:
            # 対応する行・列が全部 0 でなければ半正定値でない
            for j in range(step, n):
                if A[p][j] != 0:
                    return False, None, "対角 0 の行に非零の非対角成分 (半正定値でない)"
            continue
        if p != step:
            A[step], A[p] = A[p], A[step]
            for row in A:
                row[step], row[p] = row[p], row[step]
            perm[step], perm[p] = perm[p], perm[step]
        d = A[step][step]
        vec = [sp.Rational(0)] * n
        for j in range(step, n):
            vec[perm[j]] = A[step][j] / d
        vec[perm[step]] = sp.Rational(1)
        Lrows.append((d, vec))
        for i in range(step + 1, n):
            f = A[i][step] / d
            if f == 0:
                continue
            for j in range(step, n):
                A[i][j] -= f * A[step][j]
    return True, Lrows, ""


# ----------------------------------------------------------------------
# 数値で G を探す
# ----------------------------------------------------------------------

def _numeric_fill(sol, free, idx, N, *, verbose=False):
    """自由変数 y を数値で決めて、最小固有値を最大にする。

    cvxpy があれば SDP、無ければ交互射影 (PSD 錐とアフィン空間)。
    """
    import numpy as np
    if not free:
        return {}, "自由度なし"
    # G(y) = G0 + Σ y_t E_t を数値で作る
    G0 = np.zeros((N, N))
    Es = []
    for (i, j), k in idx.items():
        expr = sol[k]
        const = float(expr.subs({s: 0 for s in free}))
        G0[i, j] = G0[j, i] = const
    for t, s in enumerate(free):
        E = np.zeros((N, N))
        for (i, j), k in idx.items():
            co = float(sp.diff(sol[k], s))
            E[i, j] = E[j, i] = co
        Es.append(E)
    try:
        import cvxpy as cp
        y = cp.Variable(len(free))
        G = G0 + sum(y[t] * Es[t] for t in range(len(free)))
        t_ = cp.Variable()
        prob = cp.Problem(cp.Maximize(t_),
                          [G - t_ * np.eye(N) >> 0, t_ <= 1e3])
        prob.solve(solver=cp.CLARABEL, verbose=False)
        if y.value is not None:
            return ({s: float(y.value[t]) for t, s in enumerate(free)},
                    f"cvxpy/CLARABEL (最小固有値 {float(t_.value):.3g})")
    except Exception as e:                                     # noqa: BLE001
        if verbose:
            print(f"    cvxpy は使えませんでした: {type(e).__name__}: {e}")
    # 交互射影: PSD 錐への射影と、アフィン空間への最小二乗射影を繰り返す
    y = np.zeros(len(free))
    M = np.stack([E.ravel() for E in Es], axis=1)      # (N*N, T)
    pinv = np.linalg.pinv(M)
    for _ in range(600):
        G = G0 + sum(y[t] * Es[t] for t in range(len(free)))
        w, V = np.linalg.eigh(G)
        if w.min() > 1e-9:
            break
        w2 = np.clip(w, 1e-6, None)
        Gp = V @ np.diag(w2) @ V.T
        y = y + pinv @ (Gp - G).ravel()
    G = G0 + sum(y[t] * Es[t] for t in range(len(free)))
    mn = float(np.linalg.eigvalsh(G).min())
    return ({s: float(y[t]) for t, s in enumerate(free)},
            f"交互射影 (最小固有値 {mn:.3g})")


def _rationalize(x: float, max_den: int = 10 ** 6) -> sp.Rational:
    return sp.Rational(Fraction(x).limit_denominator(max_den))


# ----------------------------------------------------------------------
# 本体
# ----------------------------------------------------------------------

def verify_sos(F, variables, c, Q, gram: sp.Matrix, basis) -> Tuple[bool, str]:
    """証明書の厳密な検算。これ単体で独立に確認できる。

    (1) mᵀ G m == F - c*Q が**恒等式**として成立するか (記号で展開して比較)
    (2) G が有理数行列として半正定値か (有理 LDLᵀ)
    """
    m = sp.Matrix([_mono(b, variables) for b in basis])
    lhs = sp.expand((m.T * gram * m)[0, 0])
    rhs = sp.expand(sp.sympify(F) - sp.Rational(c) * sp.sympify(Q))
    if sp.expand(lhs - rhs) != 0:
        return False, "恒等式 mᵀGm = F - cQ が成立しません"
    if any(not sp.Rational(x).is_rational for x in gram):
        return False, "G に有理数でない成分があります"
    ok, _L, why = _rational_psd(gram)
    if not ok:
        return False, f"G が半正定値でありません: {why}"
    return True, "恒等式と半正定値性をどちらも有理数で確認"


def is_sos(F, variables, *, verbose: bool = False,
           max_basis: int = 120) -> SOSResult:
    """F 自身が SOS かを判定する。"""
    return sos_minorant(F, variables, sp.Integer(0), verbose=verbose,
                        max_basis=max_basis, c_fixed=sp.Integer(0))


def _int_eval_table(expr, variables):
    """多項式を (指数タプル, Fraction 係数) の列に落とす。

    0/±1 の格子点での評価を **sympy を通さずに**行うため。元の実装は
    各点で `sp.expand(expr.subs(...))` を呼んでいたが、16 変数 81 項では
    1 点あたり数ミリ秒かかり、3^12 = 531441 点で時間切れしなくなる
    (実測: `relu 3-3-1 redundant n=8 T1` が 20 分以上返らなかった)。
    """
    from fractions import Fraction
    P = sp.Poly(sp.expand(expr), *variables)
    out = []
    for mon, co in zip(P.monoms(), P.coeffs()):
        r = sp.Rational(co)
        out.append((tuple(mon), Fraction(int(r.p), int(r.q))))
    return out


def _eval_at_pattern(table, pat):
    """0/±1 の点での値。単項式は 0 を含めば 0、でなければ符号だけ。"""
    from fractions import Fraction
    tot = Fraction(0)
    for mon, co in table:
        v = 1
        for e, x in zip(mon, pat):
            if e:
                if x == 0:
                    v = 0
                    break
                if x < 0 and e % 2:
                    v = -v
        if v:
            tot += co if v > 0 else -co
    return tot


def _witness_zero(F, Q, variables, *, max_patterns: int = 400_000,
                  deadline: Optional[float] = None):
    """`F = 0` かつ `Q > 0` となる 0/±1 の有理点を探す。

    見つかれば `F >= c·Q` は `c > 0` では成立しえないので、SOS を試すまでも
    なく偽である (**反証**)。

    戻り値は `(点 または None, 状態)`。状態は

      "found"  …… 反証が見つかった
      "none"   …… 走査し切って見つからなかった
      "budget" …… 点数または時間の予算で打ち切った

    **"budget" と "none" を混ぜてはいけない。** 打ち切りは「反証が無い」
    ことの証明ではないので、呼び出し側は SOS を試すだけで、退化の判定には
    使えない。
    """
    variables = list(variables)
    n = len(variables)
    try:
        tF = _int_eval_table(F, variables)
        tQ = _int_eval_table(Q, variables)
    except Exception:                                          # noqa: BLE001
        return (None, "budget")        # Poly に落ちない: 判定を放棄する
    k = min(n, 12)
    count = 0
    for pat in itertools.product((0, 1, -1), repeat=k):
        count += 1
        if count > max_patterns:
            return (None, "budget")
        if deadline is not None and (count & 0x3FF) == 0 \
                and time.monotonic() > deadline:
            return (None, "budget")
        full = list(pat) + [0] * (n - k)
        if _eval_at_pattern(tQ, full) <= 0:
            continue
        if _eval_at_pattern(tF, full) == 0:
            return ({v: sp.Integer(x) for v, x in zip(variables, full)},
                    "found")
    return (None, "none")


def sos_minorant(F, variables, Q, *, verbose: bool = False,
                 max_basis: int = 120, c_fixed=None,
                 max_den: int = 10 ** 6,
                 timeout: Optional[float] = None) -> SOSResult:
    r"""`F - c·Q` が SOS になる有理数 `c > 0` を探し、厳密な証明書を返す。

    F, Q : 多項式 (Q ⪰ 0 を想定。Q = 0 なら F 自身の SOS 判定)
    c_fixed : c を固定する (None なら探索)

    成功すれば `F ≥ c·Q` が**全点で**成立する。λ への使い方は
    `newton_cert.py` を見ること。
    """
    variables = list(variables)
    F = sp.expand(sp.sympify(F))
    Q = sp.expand(sp.sympify(Q))
    notes: List[str] = []
    # **時間切れは「証明できなかった」であって「偽」ではない。** SOS 証明書が
    # 出ないことは下界を上げないだけなので、打ち切っても健全である
    # (z3 の unknown と同じ構え)。
    deadline = (time.monotonic() + timeout) if timeout else None

    if Q != 0:
        # まず「F = 0 かつ Q > 0」の有理点を探す。あれば c > 0 は原理的に無理
        w, wst = _witness_zero(F, Q, variables, deadline=deadline)
        if wst == "budget":
            notes.append("反証の走査を予算で打ち切りました "
                         "(反証が無いことの証明ではありません)")
        if w is not None:
            return SOSResult(
                ok=False, witness=w,
                reason="F = 0 かつ Q > 0 となる点があるので c > 0 は不可能")

    # 基底は `F - c·Q` の support (⊆ supp F ∪ supp Q) から作る。c は未定なので
    # **係数を 1 にした和**で代用する。F - Q で作ると打ち消しで単項式が落ちる
    # (x⁴+y⁴ と (x²+y²)² で x⁴, y⁴ が消えて基底が足りなくなった)。
    _sup = set(_support(F, variables))
    if Q != 0:
        _sup |= set(_support(Q, variables))
    _shape = sp.Add(*[_mono(e, variables) for e in sorted(_sup)]) \
        if _sup else sp.Integer(0)
    basis = _half_newton_basis(_shape, variables)
    if len(basis) > max_basis:
        notes.append(f"単項式基底が {len(basis)} 個 (上限 {max_basis}) なので"
                     f" 総次数の小さい方から切りました")
        basis = sorted(basis, key=lambda a: (sum(a), a))[:max_basis]
    if not basis:
        return SOSResult(ok=False, reason="単項式基底が空です", notes=notes)
    if verbose:
        print(f"  単項式基底 {len(basis)} 個")

    def expired() -> bool:
        return deadline is not None and time.monotonic() > deadline

    def _timeout_result() -> SOSResult:
        return SOSResult(ok=False, notes=list(notes),
                         reason="時間切れ (この基底では証明できなかった、"
                                "という意味。非負性の反証ではない)")

    def attempt(c: sp.Rational) -> Optional[SOSResult]:
        if expired():
            return _timeout_result()
        target = sp.expand(F - c * Q)
        byexp, coeff = _gram_system(target, variables, basis)
        sol, free, idx, why = _solve_gram_affine(byexp, coeff, len(basis))
        if sol is None:
            return SOSResult(ok=False, reason=why, notes=list(notes))
        if free:
            yv, how = _numeric_fill(sol, free, idx, len(basis), verbose=verbose)
            subs = {s: _rationalize(v, max_den) for s, v in yv.items()}
            # 数値の最小固有値が明らかに負なら、丸めの問題ではなく SOS でない
            import re as _re
            mm = _re.search(r"最小固有値 (-?[\d.eE+-]+)", how)
            if mm and float(mm.group(1)) < -1e-7:
                return SOSResult(
                    ok=False, notes=list(notes),
                    reason=f"数値でも最小固有値が負 ({mm.group(1)}) なので"
                           " この基底では SOS でない (非負性の反証ではない)")
        else:
            subs, how = {}, "自由度なし (G は一意)"
        for attempt_i in range(4):
            if expired():
                return _timeout_result()
            G = _build_matrix(sol, idx, len(basis), subs=subs)
            G = G.applyfunc(lambda x: sp.nsimplify(x, rational=True)
                            if not x.is_Rational else x)
            okv, why2 = verify_sos(F, variables, c, Q, G, basis)
            if okv:
                okp, Lrows, _ = _rational_psd(G)
                squares, weights = [], []
                if Lrows:
                    for d, vec in Lrows:
                        s = sp.Integer(0)
                        for k, co in enumerate(vec):
                            if co:
                                s += co * _mono(basis[k], variables)
                        squares.append(sp.expand(s))
                        weights.append(sp.Rational(d))
                return SOSResult(ok=True, c=sp.Rational(c), squares=squares,
                                 weights=weights, basis=basis, gram=G,
                                 reason=f"{how}、有理数に丸めて厳密に検算",
                                 notes=list(notes))
            if not free:
                return SOSResult(ok=False, reason=why2, notes=list(notes))
            # 丸めで崩れた分を対角の余裕で吸収できないので、分母を上げて再試行
            subs = {s: _rationalize(float(v), max_den * 10 ** (attempt_i + 1))
                    for s, v in subs.items()}
        return SOSResult(ok=False, reason="有理数への丸めで半正定値性が崩れました",
                         notes=list(notes))

    if c_fixed is not None:
        return attempt(sp.Rational(c_fixed))

    # c を二分探索する (大きいほど強い下界になるわけではないので、まず c=1 を
    # 試し、通らなければ下げる。c > 0 が一つ出れば下界としては十分)
    lo, hi = sp.Rational(0), sp.Rational(1)
    best: Optional[SOSResult] = None
    for _ in range(12):
        if expired():
            return _timeout_result()
        res = attempt(hi)
        if res.ok:
            best = res
            break
        hi = hi / 2
        if hi < sp.Rational(1, 2 ** 14):
            break
    if best is None:
        r = attempt(sp.Rational(1, 2 ** 14))
        if r.ok:
            best = r
    if best is None:
        return SOSResult(ok=False, notes=notes,
                         reason="どの c > 0 でも SOS 分解が見つかりませんでした"
                                " (この基底では証明できなかった、という意味)")
    return best


# ----------------------------------------------------------------------
# minorant の λ
# ----------------------------------------------------------------------

def lambda_of_monomial_sum(ks: Sequence[int]) -> sp.Rational:
    r"""`Q = Σ_i z_i^{k_i}` (k_i は正の偶数) の λ。

    `Vol{Σ|z_i|^{k_i} ≤ ε} = C ε^{Σ 1/k_i}` なので `λ(Q) = Σ_i 1/k_i`。
    k_i に現れない変数は体積に `ε^0` しか寄与しないので足さない。
    """
    out = sp.Integer(0)
    for k in ks:
        if k <= 0:
            raise ValueError("k_i は正でなければなりません")
        out += sp.Rational(1, k)
    return sp.Rational(out)


# ----------------------------------------------------------------------
# 自己検査
# ----------------------------------------------------------------------

def self_check(verbose: bool = True) -> int:
    """真値が分かっている例で、通るべきものが通り、落ちるべきものが落ちるか。

    **落ちるべきものの検査が本体である**(何でも通す証明器は無価値)。
    """
    x, y, z = sp.symbols("x y z", real=True)
    cases = [
        # (名前, F, 変数, Q, 期待 ok, 備考)
        ("x²+y² ≥ c(x²+y²)", x**2 + y**2, [x, y], x**2 + y**2, True, ""),
        ("(x²+y²)² ≥ c(x⁴+y⁴)", (x**2 + y**2)**2, [x, y],
         x**4 + y**4, True, ""),
        ("x⁴+y⁴ ≥ c(x⁴+y⁴)", x**4 + y**4, [x, y], x**4 + y**4, True, ""),
        # c=1 では偽、c=1/2 で (1/2)(x²−y²)² になる。二分探索と平方の検査
        ("x⁴+y⁴ ≥ c(x²+y²)²", x**4 + y**4, [x, y], (x**2 + y**2)**2, True,
         "c=1 は偽、c=1/2 で (1/2)(x²−y²)²"),
        # 退化した 2 次形式を minorant にする (階数落ち)
        ("(x+y)² ≥ c(x²+y²) は偽", (x + y)**2, [x, y], x**2 + y**2, False,
         "x=1,y=-1 で F=0, Q=2"),
        ("x²y² ≥ c(x⁴+y⁴) は偽", x**2 * y**2, [x, y], x**4 + y**4, False,
         "x=1,y=0 で F=0, Q=1"),
        ("(x²−y²)² ≥ c(x⁴+y⁴) は偽", (x**2 - y**2)**2, [x, y],
         x**4 + y**4, False, "x=y=1 で F=0, Q=2"),
        ("Motzkin は SOS でない", x**4 * y**2 + x**2 * y**4 + 1
         - 3 * x**2 * y**2, [x, y], sp.Integer(0), False,
         "非負だが SOS でない古典例 (c=0 固定)"),
        ("x²+y²+z² ≥ c Σz²", x**2 + y**2 + z**2, [x, y, z],
         x**2 + y**2 + z**2, True, ""),
    ]
    bad = 0
    for name, F, vs, Q, want, note in cases:
        if "Motzkin" in name:
            r = is_sos(F, vs)
        else:
            r = sos_minorant(F, vs, Q)
        got = r.ok
        mark = "o" if got == want else "**NG**"
        if got != want:
            bad += 1
        extra = ""
        if got:
            extra = f"c = {r.c}、平方 {len(r.squares)} 個"
        elif r.witness is not None:
            extra = "反例あり"
        else:
            extra = r.reason[:40]
        if verbose:
            print(f"  {name:34s} 期待 {str(want):5s} 得 {str(got):5s} "
                  f"{mark:6s} {extra}  {note}")
    # λ(Q) の計算
    for ks, want in (((2, 2), sp.Rational(1)), ((4, 4), sp.Rational(1, 2)),
                     ((2, 4, 6), sp.Rational(1, 2) + sp.Rational(1, 4)
                      + sp.Rational(1, 6))):
        got = lambda_of_monomial_sum(ks)
        mark = "o" if got == want else "**NG**"
        if got != want:
            bad += 1
        if verbose:
            print(f"  lambda_of_monomial_sum({ks}) = {got} 期待 {want} {mark}")
    print(f"\n自己検査: {len(cases)+3-bad}/{len(cases)+3} "
          + ("通過" if bad == 0 else f"**{bad} 件 失敗**"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(self_check())
