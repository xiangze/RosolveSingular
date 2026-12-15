r"""2 次部分の共通核に適合する基底 —— 依存を持たない葉のモジュール。

`L = ∩_j ker M_j`(`M_j` は生成元の 2 次部分の対称行列)の上では全ての
2 次部分が恒等的に消えるので、`dim L > 0` は `K` の最低次斉次部分が退化して
いることの**厳密な証明**になる。`L` は座標に依らない内在的部分空間なので、
点ごとに well-defined な正規座標を与える。

この計算は線形代数だけで、モデルにも解消器にも依存しない。`nn_rlct`(models
層)と `newton_fan`(closers 層)の両方が使うので、**葉として切り出した**
—— closers が models を import すると階層の規則を破り、`bench/guards.py` の
`階層: 層の向きが守られている` が落ちる。
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import sympy as sp

__all__ = ["quadratic_initial_forms", "adapted_basis"]


def quadratic_initial_forms(gens, variables) -> List[sp.Expr]:
    """各生成元の 2 次斉次部分(無いものは除く)。"""
    V = list(variables)
    out: List[sp.Expr] = []
    for g in gens:
        e = sp.expand(sp.sympify(g))
        if e == 0:
            continue
        try:
            P = sp.Poly(e, *V)
        except Exception:                                      # noqa: BLE001
            continue
        q = sum(c * sp.prod([v ** k for v, k in zip(V, m)])
                for m, c in zip(P.monoms(), P.coeffs()) if sum(m) == 2)
        q = sp.expand(q)
        if q != 0:
            out.append(q)
    return out


def adapted_basis(gens, variables) -> Tuple[Optional[sp.Matrix], int]:
    """2 次部分の共通核 `L` を最初の座標軸に乗せる正則行列と `dim L`。

    `(行列, dim L)` を返す。2 次部分が無い、または `L = 0` なら
    `(None, 0)`。
    """
    V = list(variables)
    inits = quadratic_initial_forms(gens, V)
    if not inits:
        return None, 0
    n = len(V)
    Ms = [sp.Matrix(n, n, lambda i, j:
                    sp.Rational(1, 2) * sp.diff(q, V[i], V[j]))
          for q in inits]
    L = sp.Matrix.vstack(*Ms).nullspace()
    if not L:
        return None, 0
    full = sp.Matrix.hstack(sp.Matrix.hstack(*L), sp.eye(n))
    cur = sp.Matrix(n, 0, [])
    for j in range(full.cols):
        trial = sp.Matrix.hstack(cur, full.col(j))
        if trial.rank() > cur.rank():
            cur = trial
        if cur.rank() == n:
            break
    return cur, len(L)
