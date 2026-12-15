r"""core_resolve.py — core の生成元から単元因子を落として解消を走らせる

なぜ必要か
----------
`exact_star --only dln` が H=(3,3,3) で OOM するのは解消の探索木ではなく
**sympy の多項式の冪の展開**だった (全 max_depth で同じ traceback):

    sympy/core/power.py:1103  _eval_expand_multinomial
    multinomial_coefficients(len(p), n)    -> MemoryError

原因は core の生成元が可逆な因子を抱えたままになっていること。
H=(3,3,3), k=1、厳密に階数 1 の θ* では

    g0 = -20   * (11項、原点で -78) * (40項、次数 2..4)
    g1 =  20   * (u-2)  * (11項、原点で -78) * (60項、次数 2..4)
    g2 = -4/13 * (11項、原点で -78) * (40項、次数 2..4)   <- g0 とは別の 40 項
    g3 =  4    * (u-2)  * (11項、原点で -78) * (60項、次数 2..4)

11 項因子は原点で -78、2 項因子は -2。**どちらも局所環の単元**なので
捨ててよい (局所イデアルは変わらないので λ も変わらない)。落とすと

    項数  363/974 -> 40/60      全次数 2..7 -> 2..4      変数 13 -> 12

となり `C(976,3) = 1.5e8` だった多項係数が `C(62,3) = 3.8e4` になる。

本体側のバグ
------------
`ideal_resolve.py` にはイデアルの生成元から単元因子を落とす処理が無い
(`_is_monomial_times_unit` は単項式×単元の判定だけ)。加えて
`resolve_singularity.py:917` の `_cached_factor_list(expr, max_terms=80)` は
80 項を超える式の因数分解を諦めるので、363/974 項の積は単一多項式の
経路でも因数分解されない。**イデアル構成の直後に単元因子を落とすべき。**

健全性
------
単元で割るのは局所環での可逆元による操作なので、イデアル
`⟨g_0,…,g_{g-1}⟩ ⊂ O_0` は不変。λ は局所イデアルの不変量なので
**この縮約は近似ではなく厳密**。

使い方
------
    (ulimit -v 6000000; python -m exp.core_resolve --core core_333.txt \
        --lam-reg 5/2 --lam-ref 4 --max-depth 12)
"""
from __future__ import annotations
import argparse
import sys
import time
from typing import List, Tuple

import sympy as sp

from exp._harness_paths import nn_rlct as NR, disable_broken_pulp
from exp.core_bound import load_core, tau_bound, rank_at_origin


def nterms(e, V) -> int:
    e = sp.expand(e)
    if e == 0:
        return 0
    used = [v for v in V if v in e.free_symbols] or list(V)
    return len(sp.Poly(e, *used).monoms())


def degrees(e, V) -> List[int]:
    e = sp.expand(e)
    used = [v for v in V if v in e.free_symbols] or list(V)
    return sorted({sum(m) for m in sp.Poly(e, *used).monoms()})


def drop_unit_factors(gens, variables, *, verbose: bool = True):
    """各生成元から原点で消えない因子を落とす。

    返り値 (縮約後の生成元, 落とした単元のログ)。
    """
    at0 = {v: 0 for v in variables}
    out, log = [], []
    for i, g in enumerate(gens):
        ge = sp.expand(g)
        if ge == 0:
            continue
        _c, facs = sp.factor_list(ge)
        keep, dropped = [], []
        for f, e in facs:
            if sp.expand(f).subs(at0) == 0:
                keep.append((f, e))
            else:
                dropped.append((f, e))
        if not keep:
            raise ValueError(f"g{i} は全因子が原点で非零 — 原点で消えていない")
        red = sp.expand(sp.prod([f ** e for f, e in keep]))
        out.append(red)
        for f, e in dropped:
            log.append((i, nterms(f, variables), sp.expand(f).subs(at0), e))
        if verbose:
            d = (f"  単元 {len(dropped)} 個を落とした"
                 if dropped else "  単元なし")
            print(f"  g{i}: {nterms(ge, variables):>4}項 次数"
                  f"{degrees(ge, variables)} -> {nterms(red, variables):>3}項 "
                  f"次数{degrees(red, variables)}{d}")
    return out, log


def dedup_proportional(gens, variables, *, verbose: bool = True):
    """定数倍で一致する生成元を 1 本に潰す。"""
    red: List[sp.Expr] = []
    for g in gens:
        dup = False
        for r in red:
            q = sp.simplify(sp.expand(g) / sp.expand(r))
            if q.is_number:
                dup = True
                break
        if not dup:
            red.append(sp.expand(g))
        elif verbose:
            print(f"  比例する生成元を 1 本落とした (係数 {q})")
    return red


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", required=True,
                    help="core_probe --dump の出力")
    ap.add_argument("--lam-reg", default="5/2")
    ap.add_argument("--lam-ref", default="4")
    ap.add_argument("--max-depth", type=int, default=12)
    ap.add_argument("--max-charts", type=int, default=20000)
    ap.add_argument("--no-resolve", action="store_true",
                    help="縮約と上界だけ出して解消はしない")
    ap.add_argument("--dump", default="",
                    help="縮約後の core をこのパスへ書き出す")
    a = ap.parse_args()
    disable_broken_pulp()

    V, G = load_core(a.core)
    print(f"=== 読み込み: {a.core} ===")
    print(f"  変数 {len(V)}、生成元 {len(G)}")
    for i, g in enumerate(G):
        print(f"    g{i}: {nterms(g, V):>4}項 次数{degrees(g, V)} "
              f"変数 {len(g.free_symbols)}")

    print("\n=== 単元因子の除去 (局所イデアルは不変 = 厳密) ===")
    red, log = drop_unit_factors(G, V)
    for i, n, v0, e in log:
        print(f"    g{i} から ({n}項, 原点で {v0})^{e} を落とした")
    red = dedup_proportional(red, V)

    used = set().union(*[r.free_symbols for r in red]) if red else set()
    RV = [v for v in V if v in used]
    print(f"\n=== 縮約後 ===")
    print(f"  変数 {len(RV)} (元 {len(V)})、生成元 {len(red)} (元 {len(G)})")
    for i, r in enumerate(red):
        print(f"    q{i}: {nterms(r, RV):>3}項 次数{degrees(r, RV)}")
    rk = rank_at_origin(red, RV)
    krull = sp.Rational(len(red), 2)
    opt, _w, st = tau_bound(red, RV)
    tau = (sp.Rational(opt).limit_denominator(10 ** 6) / 2
           if opt is not None else None)
    print(f"  rank J(0) = {rk}   Krull g/2 = {krull}   "
          f"Newton/tau = {tau if tau is not None else st}")

    if a.dump:
        with open(a.dump, "w") as fh:
            fh.write("# core_vars\n")
            for v in RV:
                fh.write(sp.srepr(v) + "\n")
            fh.write("# core_gens\n")
            for r in red:
                fh.write(sp.srepr(r) + "\n")
        print(f"  -> {a.dump} に書き出した")

    if a.no_resolve:
        return 0

    print(f"\n=== 縮約した core で解消 (max_depth={a.max_depth}) ===")
    t0 = time.time()
    try:
        L = NR.local_rlct_from_ideal(red, RV, max_depth=a.max_depth,
                                     max_charts=a.max_charts)
    except MemoryError:
        print(f"  MemoryError ({time.time()-t0:.0f}s) — まだ大きい")
        return 2
    except Exception as e:                                    # noqa: BLE001
        print(f"  {type(e).__name__}: {e}  ({time.time()-t0:.0f}s)")
        return 2
    el = time.time() - t0

    lreg, lref = sp.Rational(a.lam_reg), sp.Rational(a.lam_ref)
    lam_core = sp.Rational(L.rlct)
    print(f"  {el:.1f}s   λ_core = {lam_core}   m = {L.multiplicity}")
    print(f"  λ = λ_reg + λ_core = {lreg} + {lam_core} = {lreg + lam_core}"
          f"   参照 {lref}")
    print("\n=== 判定 ===")
    print("  ※ `λ_core <= g/2` (Krull) は **実 RLCT には成り立たない**ので")
    print("     判定に使いません (12 変数 4 ブロックの平方和で λ = 3 > g/2 = 2)。")
    print("     Krull は複素余次元の主張で、RLCT は実体積の指数です。")
    bounds = [("Newton/τ", tau)]
    try:
        from exp.core_bound import tau_adapted
        _t0, t_ad, dimL, _g2, _Y = tau_adapted(red, RV)
        if t_ad is not None and dimL:
            bounds.append((f"τ (2 次部分の共通核 dim L={dimL} に適合)", t_ad))
    except Exception as e:                                     # noqa: BLE001
        print(f"  (適合 τ を計算できませんでした: {type(e).__name__})")
    best = None
    for nm, b in bounds:
        if b is None:
            continue
        print(f"  健全な上界 {nm}: λ_core <= {b}")
        best = b if best is None else min(best, b)
    if best is None:
        print("  健全な上界が計算できませんでした。判定を保留します。")
    elif lam_core > best:
        print(f"  **λ_core = {lam_core} は健全な上界 {best} を超えるので"
              f"、この値は誤りです。**")
        print(f"     健全に言えるのは λ <= {lreg} + {best} = {lreg + best}"
              f"   (参照 {lref})")
    elif lreg + lam_core == lref:
        print("  **参照値と一致しました。**")
    else:
        print(f"  λ_core = {lam_core} は上界 {best} の内側なので、"
              "この上界では棄却できません。")
        print(f"     λ = {lreg} + {lam_core} = {lreg + lam_core}"
              f"   参照 {lref} との差 {lreg + lam_core - lref}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
