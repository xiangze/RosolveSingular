r"""core_bound.py — rank J(0) = 0 の退化した core に効く健全な上界 (Newton / τ 距離)

なぜ必要か
----------
`core_probe.py` は厳密な階数 1 の DLN (3,3,3) 点で

    core 13 変数 / 生成元 4 本、 rank J(0) = 0、 g/2 = 2

を返した。`λ_core = 3` という解消器の値は上界 2 を超えるので**捕まる**が、
参照から逆算した真値 3/2 には届かない。`rank J(0) = 0` は 4 本すべてが
原点で 2 次以上で消えていることを意味し、滑らかな完全交叉の厳密パスも
使えない。より強い上界が要る。

健全な上界 (非退化性を仮定しない)
---------------------------------
重み `w > 0` で `y_i = t^{w_i} z_i` (|z| ~ 1) とスケールすると、
`g_j` の重み付き最低次数を `d_j(w) = min_{α ∈ mon(g_j)} ⟨w, α⟩` として

    K = Σ_j g_j² = O(t^{2 min_j d_j(w)}),      箱の体積 ~ t^{Σ_i w_i}

`K ≤ ε` は `t ~ ε^{1/(2 min_j d_j)}` なので

    Vol{K ≤ ε} ≳ ε^{Σw / (2 min_j d_j(w))}
    =>  λ_core ≤ min_{w>0}  Σ_i w_i / (2 min_j d_j(w))

**体積の下界からの帰結なので無条件に健全。** `min_j d_j(w) = 1` と正規化すると
線形計画になる (`d_j` は min なので `d_j ≥ 1` は「g_j の全単項式について
⟨w,α⟩ ≥ 1」と同値)。

    minimize Σ_i w_i   s.t.  ⟨w, α⟩ ≥ 1  ∀ α ∈ mon(g_j) ∀ j,   w ≥ 0
    λ_core ≤ (最適値) / 2

これは Lin [2010] Thm 1.3 の τ 距離に相当する。単項イデアルでは等号。

検証
----
  <ab>        : α=(1,1)、min w1+w2 s.t. w1+w2>=1 -> 1 -> λ <= 1/2  (真値 1/2)
  <abc>       : 同様に λ <= 1/2                              (真値 1/2)
  <y1, y2>    : w1>=1, w2>=1 -> 2 -> λ <= 1                  (真値 1)
  <y1^2, y2>  : 2w1>=1, w2>=1 -> 3/2 -> λ <= 3/4             (真値 3/4)
"""
from __future__ import annotations
import argparse
import sys
import numpy as np
import sympy as sp
from scipy.optimize import linprog


def monomial_exponents(gens, variables):
    """各生成元の単項式の指数ベクトル。定数項があれば None (原点で消えない)。"""
    V = list(variables)
    per_gen = []
    for g in gens:
        e = sp.expand(g)
        if e == 0:
            continue
        p = sp.Poly(e, *V)
        exps = [tuple(int(x) for x in m) for m in p.monoms()]
        if any(sum(m) == 0 for m in exps):
            return None          # 原点で消えていない
        per_gen.append(exps)
    return per_gen


def tau_bound(gens, variables, *, verbose=False):
    """λ <= opt/2 の opt を LP で解く。返り値 (opt, w, status)。"""
    V = list(variables)
    per_gen = monomial_exponents(gens, V)
    if per_gen is None:
        return None, None, "原点で消えない生成元がある"
    if not per_gen:
        return sp.Integer(0), None, "生成元が空"
    rows = [np.asarray(m, dtype=float) for exps in per_gen for m in exps]
    A = -np.vstack(rows)                 # -⟨w,α⟩ <= -1
    b = -np.ones(len(rows))
    c = np.ones(len(V))
    res = linprog(c, A_ub=A, b_ub=b, bounds=[(0, None)] * len(V),
                  method="highs")
    if not res.success:
        return None, None, f"LP 失敗: {res.message}"
    if verbose:
        nz = [(str(V[i]), round(float(res.x[i]), 6))
              for i in range(len(V)) if res.x[i] > 1e-9]
        print(f"    非ゼロの重み {len(nz)} 個: {nz[:8]}"
              f"{' ...' if len(nz) > 8 else ''}")
    return float(res.fun), res.x, "ok"


def rank_at_origin(gens, variables):
    V = list(variables)
    at0 = {v: 0 for v in V}
    J = sp.Matrix([[sp.diff(g, v).subs(at0) for v in V] for g in gens])
    return J.rank()


def load_core(path):
    vars_, gens, mode = [], [], None
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        if line.startswith("# core_vars"):
            mode = "v"; continue
        if line.startswith("# core_gens"):
            mode = "g"; continue
        obj = sp.sympify(line)
        (vars_ if mode == "v" else gens).append(obj)
    # 生成元が実際に使っている記号で変数を取り直す (srepr の仮定ずれを避ける)
    used = set().union(*[g.free_symbols for g in gens]) if gens else set()
    vars_ = [v for v in vars_ if v in used] + \
            sorted(used - set(vars_), key=str)
    return vars_, gens


# ----------------------------------------------------------------------
# τ を線形座標変換で最小化する (2026-12-02 に追加)
# ----------------------------------------------------------------------
def quadratic_initial_forms(gens, variables):
    """各生成元の最低次斉次部分。最低次が 2 でないものは None を返す。"""
    V = list(variables)
    out = []
    for g in gens:
        e = sp.expand(g)
        if e == 0:
            continue
        p = sp.Poly(e, *V)
        dmin = min(sum(m) for m in p.monoms())
        if dmin != 2:
            return None, dmin
        out.append(sp.expand(sum(
            c * sp.prod([V[k] ** m[k] for k in range(len(V))])
            for m, c in zip(p.monoms(), p.coeffs()) if sum(m) == 2)))
    return out, 2


def degenerate_subspace(gens, variables):
    """2 次部分の共通核 L = ∩_j ker M_j を厳密に求める。

    L 上で全ての 2 次部分が恒等的に消えるので、`dim L > 0` は
    「K の最低次斉次部分が退化している」ことの**厳密な証明**になる。
    返り値 (L の基底のリスト, 2 次部分のリスト) または (None, None)。
    """
    V = list(variables)
    inits, dmin = quadratic_initial_forms(gens, V)
    if inits is None:
        return None, None
    n = len(V)
    Ms = [sp.Matrix(n, n, lambda i, j:
                    sp.Rational(1, 2) * sp.diff(q, V[i], V[j])) for q in inits]
    L = sp.Matrix.vstack(*Ms).nullspace()
    return L, inits


def adapted_basis(gens, variables):
    """退化部分空間 L を最初の座標軸に乗せる正則行列 P を返す。

    `P` の最初の `dim L` 列が L の基底。L が自明なら None。
    """
    L, _inits = degenerate_subspace(gens, variables)
    if not L:
        return None, 0
    n = len(list(variables))
    full = sp.Matrix.hstack(sp.Matrix.hstack(*L), sp.eye(n))
    cur = sp.Matrix(n, 0, [])
    for j in range(full.cols):
        trial = sp.Matrix.hstack(cur, full.col(j))
        if trial.rank() > cur.rank():
            cur = trial
        if cur.rank() == n:
            break
    return cur, len(L)


def tau_adapted(gens, variables, *, verbose=False):
    """τ を「退化部分空間に適合する座標」で取り直す。

    τ の LP は単項式の支持集合に依るので**座標依存**だが、λ は線形座標変換で
    不変なので `min over Q の tau(Q·gens)` は健全な上界になる。正しい Q は
    2 次部分の共通核を座標軸に乗せるもの (ランダムな直交変換では当たらない)。

    返り値 (τ_元, τ_適合, dim L, 適合座標での生成元, 新しい変数)。
    """
    V = list(variables)
    opt0, _w, st0 = tau_bound(gens, V)
    t0 = (sp.Rational(opt0).limit_denominator(10 ** 6) / 2
          if opt0 is not None else None)
    P, k = adapted_basis(gens, V)
    if P is None:
        if verbose:
            print("  2 次部分の共通核は自明。適合変換なし。")
        return t0, t0, 0, list(gens), V
    Y = sp.symbols(f"z0:{len(V)}", real=True)
    sub = {V[i]: sum(P[i, j] * Y[j] for j in range(len(V)))
           for i in range(len(V))}
    newg = [g for g in (sp.expand(g.subs(sub)) for g in gens) if g != 0]
    opt1, _w1, st1 = tau_bound(newg, list(Y))
    t1 = (sp.Rational(opt1).limit_denominator(10 ** 6) / 2
          if opt1 is not None else None)
    if verbose:
        print(f"  退化部分空間 dim L = {k} / {len(V)}  "
              f"-> tau {t0} -> **{t1}**")
    return t0, t1, k, newg, list(Y)


def selfcheck_adapted():
    """適合 τ の自己検査。"""
    X = sp.symbols("x0:12", real=True)
    cases = [
        # 非退化: 4 ブロック平方和。L は自明、tau は 3 のまま (真値 3)
        ("4 ブロック平方和 (非退化)",
         [sum(X[3 * j + i] ** 2 for i in range(3)) for j in range(4)],
         list(X), sp.Integer(3), 0),
        # 退化: 4 変数しか使わない。L = 残り 8 変数、tau は 1 (真値 1)
        ("x0^2,x1^2,x2^2,x3^2 / 12 変数 (退化)",
         [X[0] ** 2, X[1] ** 2, X[2] ** 2, X[3] ** 2], list(X),
         sp.Integer(1), 8),
        # 退化: 双線形。L = 残り 4 変数
        ("x0x1,x2x3,x4x5,x6x7 / 12 変数 (退化)",
         [X[0] * X[1], X[2] * X[3], X[4] * X[5], X[6] * X[7]], list(X),
         sp.Integer(2), 4),
    ]
    print("=== 適合 tau の自己検査 ===")
    ok = 0
    for name, gens, V, truth, kexp in cases:
        t0, t1, k, _g, _Y = tau_adapted(gens, V)
        good = bool(truth <= t1) and k == kexp
        ok += int(good)
        print(f"  {name:<34} dim L {k:>2} (期待 {kexp})  "
              f"tau {str(t0):>3} -> {str(t1):>3}   真値 {str(truth):>3}  "
              f"{'o' if good else '**X**'}"
              f"{' (等号)' if bool(t1 == truth) else ''}")
    print(f"  {ok}/{len(cases)} 通過\n")
    return ok == len(cases)


def selfcheck():
    a, b, c, y1, y2 = sp.symbols("a b c y1 y2", real=True)
    cases = [
        ("<ab>", [a * b], [a, b], sp.Rational(1, 2)),
        ("<abc>", [a * b * c], [a, b, c], sp.Rational(1, 2)),
        ("<y1, y2>", [y1, y2], [y1, y2], sp.Integer(1)),
        ("<y1^2, y2>", [y1 ** 2, y2], [y1, y2], sp.Rational(3, 4)),
        ("<a^2 b, a b^2>", [a ** 2 * b, a * b ** 2], [a, b], None),
    ]
    print("=== 自己検査 (真値が分かっている例) ===")
    ok = 0
    for name, gens, V, truth in cases:
        opt, _w, st = tau_bound(gens, V)
        bound = sp.Rational(opt).limit_denominator(10 ** 6) / 2
        good = bool(truth is None or bound >= truth)
        tight = truth is not None and abs(float(bound - truth)) < 1e-9
        ok += int(good)
        print(f"  {name:<16} λ <= {str(bound):>8}   真値 "
              f"{str(truth) if truth is not None else '?':>6}   "
              f"{'健全' if good else '**不健全**'}"
              f"{' (等号)' if tight else ''}")
    print(f"  {ok}/{len(cases)} 健全\n")
    return ok == len(cases)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", default="")
    ap.add_argument("--reported", default="3",
                    help="解消器が返した λ_core (比較用)")
    ap.add_argument("--lam-reg", default="5/2")
    ap.add_argument("--lam-ref", default="4", help="参照の λ 全体")
    ap.add_argument("--adapted", action="store_true",
                    help="退化部分空間に適合する座標で tau を取り直す")
    a = ap.parse_args()

    if not selfcheck():
        print("自己検査が通らないので中止")
        return 1
    if a.adapted and not selfcheck_adapted():
        print("適合 tau の自己検査が通らないので中止")
        return 1
    if not a.core:
        return 0

    V, gens = load_core(a.core)
    print(f"=== core を読み込んだ: {a.core} ===")
    print(f"  変数 {len(V)}、生成元 {len(gens)}")
    for i, g in enumerate(gens):
        p = sp.Poly(sp.expand(g), *V)
        degs = sorted({sum(m) for m in p.monoms()})
        print(f"    g{i}: 項 {len(p.monoms())} 個、全次数 {degs}、"
              f"使う変数 {len(g.free_symbols)}")

    r = rank_at_origin(gens, V)
    print(f"  rank J(0) = {r}、g = {len(gens)}、"
          f"g/2 = {sp.Rational(len(gens), 2)} "
          f"(※ g/2 は実 RLCT では不健全。参考値)")

    opt, w, st = tau_bound(gens, V, verbose=True)
    if opt is None:
        print(f"  LP 不可: {st}")
        return 1
    optr = sp.Rational(opt).limit_denominator(10 ** 6)
    bound = optr / 2
    print(f"\n  Newton / τ 上界: Σw = {optr} -> **λ_core <= {bound}**")

    if a.adapted:
        print("\n=== 退化部分空間に適合する座標で取り直す ===")
        t0, t1, k, _g, _Y = tau_adapted(gens, V, verbose=True)
        if t1 is not None and t0 is not None and bool(t1 < t0):
            print(f"  **適合座標で tau が {t0} -> {t1} に改善。"
                  f"λ_core <= {t1}**")
            bound = t1
        elif k == 0:
            print("  2 次部分の共通核が自明なので、K の最低次部分は非退化。"
                  "その場合 tau は厳密値である。")

    rep = sp.Rational(a.reported)
    lreg = sp.Rational(a.lam_reg)
    lref = sp.Rational(a.lam_ref)
    print("\n=== 判定 ===")
    print(f"  解消器の λ_core = {rep}、健全な上界 (τ) {bound}"
          f"   [g/2 = {sp.Rational(len(gens),2)} は不健全なので判定に使わない]")
    if bound < rep:
        print(f"  **τ 上界が解消器の値を棄却する** ({bound} < {rep})")
    print(f"  λ = λ_reg + λ_core <= {lreg} + {bound} = {lreg + bound}"
          f"   参照 {lref} との差 {lreg + bound - lref}")
    if lreg + bound == lref:
        print("  **参照値とちょうど一致。τ 上界が厳密値を与えている。**")
    elif lreg + bound > lref:
        print("  参照より上なので、上界としては健全だがまだ緩い。")
    else:
        print("  **参照を下回る。健全性に反するので構成か読み込みを疑うこと。**")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
