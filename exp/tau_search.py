r"""tau_search.py — tau を線形座標変換で最小化できるかを探す

なぜこれが分水嶺か
------------------
H=(3,3,3), k=1 の core で、健全な上界と解消器の値がどちらも **2** に並んだ。

    tau (元の座標)                        3
    tau (2 次部分の共通核 L に適合)        2
    解消器 (座標探索つき)                  2        <- 上界に追いついた
    参照 lambda_DLN = 4 が要求する真値     3/2

tau は**単項式の支持集合**から決まる量で、座標依存である。だから

    min over 線形座標変換 Q の  tau(Q · gens)

が 3/2 まで下がるかどうかが分水嶺になる。

  * 3/2 に届く  -> その座標で解消すれば参照値に一致する見込みがあり、
                  欠陥 C は「座標の選び方」の問題として閉じる。
  * 2 で下限    -> **3/2 は単項式 (トーリック) の議論では到達できない**。
                  参照値には非トーリックな議論が必要で、それ自体が
                  論文の主張になりうる。

どちらに転んでも意味がある。tau の評価は LP なので安い。高いのは座標変換の
代入 (密な行列だと項数が爆発する) なので、**疎な単模変換**に限って探す。

使い方
------
    python -m exp.tau_search --core core_333.txt --trials 300
    python -m exp.tau_search --core core_333.txt --target 3/2 --ops 2,3,4
"""
from __future__ import annotations
import argparse
import os
import sys
import time
from typing import List, Optional, Tuple

import numpy as np
import sympy as sp


def _load():
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (here, os.path.dirname(here), os.getcwd()):
        if p not in sys.path:
            sys.path.insert(0, p)
    lc = ab = tb = db = dd = None
    for mod in ("exp.core_bound", "core_bound"):
        try:
            m = __import__(mod, fromlist=["x"])
            lc, ab, tb = m.load_core, m.adapted_basis, m.tau_bound
            break
        except (ImportError, AttributeError):
            continue
    for mod in ("exp.core_resolve", "core_resolve"):
        try:
            m = __import__(mod, fromlist=["x"])
            db, dd = m.drop_unit_factors, m.dedup_proportional
            break
        except (ImportError, AttributeError):
            continue
    if lc is None or db is None:
        raise SystemExit("import できません。リポジトリのルートで実行してください。")
    return lc, ab, tb, db, dd


def nterms(e, V) -> int:
    e = sp.expand(e)
    if e == 0:
        return 0
    used = [v for v in V if v in e.free_symbols] or list(V)
    return len(sp.Poly(e, *used).monoms())


def tau_of(tb, gens, V) -> Optional[sp.Rational]:
    opt, _w, _st = tb(list(gens), list(V))
    if opt is None:
        return None
    return sp.Rational(opt).limit_denominator(10 ** 6) / 2


def sparse_unimodular(n: int, rng, ops: int, coeffs=(-1, 1)) -> sp.Matrix:
    """少数の基本行列の積。det = ±1 で、疎なので代入後の項数が抑えられる。"""
    P = sp.eye(n)
    for _ in range(ops):
        i, j = int(rng.integers(0, n)), int(rng.integers(0, n))
        if i == j:
            continue
        c = int(coeffs[int(rng.integers(0, len(coeffs)))])
        E = sp.eye(n)
        E[i, j] = sp.Integer(c)
        P = P * E
    return P


def apply_map(gens, V, P, prefix="t"):
    n = len(V)
    Y = sp.symbols(f"{prefix}0:{n}", real=True)
    sub = {V[i]: sum(P[i, j] * Y[j] for j in range(n)) for i in range(n)}
    out = [g for g in (sp.expand(g.subs(sub)) for g in gens) if g != 0]
    return out, list(Y)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", required=True)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--ops", default="1,2,3",
                    help="1 回の試行で掛ける基本行列の数 (カンマ区切りで候補)")
    ap.add_argument("--term-budget", type=int, default=4000,
                    help="代入後の総項数の上限。超えた候補は捨てる")
    ap.add_argument("--target", default="3/2",
                    help="到達したい値 (参照から逆算した真値)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--from-adapted", action="store_true",
                    help="L 適合座標を出発点にする")
    a = ap.parse_args()

    load_core, adapted_basis, tau_bound, drop_units, dedup = _load()
    V, G = load_core(a.core)
    red, _ = drop_units(G, V, verbose=False)
    red = dedup(red, V, verbose=False)
    used = set().union(*[g.free_symbols for g in red])
    RV = [v for v in V if v in used]
    print(f"=== core: {a.core} -> {len(RV)} 変数 / {len(red)} 生成元 ===")

    base = tau_of(tau_bound, red, RV)
    print(f"  tau (元の座標) = {base}")
    P0, dimL = adapted_basis(list(red), list(RV))
    tau_ad = None
    g_ad, V_ad = red, RV
    if P0 is not None and dimL:
        g_ad, V_ad = apply_map(red, RV, P0, prefix="a")
        tau_ad = tau_of(tau_bound, g_ad, V_ad)
        print(f"  tau (L 適合、dim L = {dimL}) = {tau_ad}")
    target = sp.Rational(a.target)
    print(f"  目標 (参照から逆算) = {target}\n")

    start_g, start_V, start_tau, start_name = (
        (g_ad, V_ad, tau_ad, "L 適合") if (a.from_adapted and tau_ad is not None)
        else (red, RV, base, "元"))
    best = start_tau
    best_desc = f"{start_name}の座標"
    rng = np.random.default_rng(a.seed)
    opslist = [int(x) for x in a.ops.split(",")]
    n = len(start_V)
    tried = skipped = 0
    t0 = time.time()
    hist = {}
    print(f"{start_name}の座標 (tau = {start_tau}) から疎な単模変換を {a.trials} 回試します")
    for t in range(a.trials):
        ops = opslist[t % len(opslist)]
        P = sparse_unimodular(n, rng, ops)
        if P == sp.eye(n):
            continue
        try:
            g2, V2 = apply_map(start_g, start_V, P, prefix="s")
        except Exception:                                      # noqa: BLE001
            continue
        tot = sum(nterms(g, V2) for g in g2)
        if tot > a.term_budget:
            skipped += 1
            continue
        tried += 1
        tv = tau_of(tau_bound, g2, V2)
        if tv is None:
            continue
        hist[tv] = hist.get(tv, 0) + 1
        if best is None or tv < best:
            best = tv
            best_desc = f"{start_name}の座標 + 基本行列 {ops} 個 (seed {a.seed}, 試行 {t})"
            print(f"  試行 {t:>4}: **tau = {tv}** に改善 (項数 {tot}) "
                  f"[{time.time()-t0:.0f}s]")
        if t % 50 == 0 and t:
            print(f"  ... {t} 回終了、最良 {best}、"
                  f"項数超過で捨てた候補 {skipped} 件 [{time.time()-t0:.0f}s]")
    print(f"\n  試した {tried} 件、捨てた {skipped} 件 ({time.time()-t0:.0f}s)")
    print(f"  tau の分布: " + "、".join(f"{k}: {v}" for k, v in
                                        sorted(hist.items())[:8]))
    print("\n=== 判定 ===")
    print(f"  最良の tau = **{best}**  ({best_desc})")
    if best is not None and best <= target:
        print(f"  **目標 {target} に到達しました。**")
        print("     その座標で解消すれば参照値に一致する見込みがあります。")
        print("     欠陥 C は「座標の選び方」の問題として閉じます。")
    else:
        print(f"  目標 {target} には届きませんでした (差 "
              f"{best - target if best is not None else '?'})。")
        print("     **これは下限の証明ではありません** (疎な単模変換の有限個を")
        print("     試しただけ)。ただし到達できないなら、3/2 は単項式")
        print("     (トーリック) の議論では出せず、参照値には非トーリックな")
        print("     議論が必要だという示唆になります。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
