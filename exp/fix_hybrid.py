"""健全かつ速いピボット戦略を実測する。本体は書き換えない。

    python fix_hybrid.py H r 層の番号 n_data [予算秒]
    python fix_hybrid.py 3-3-3 1 all 3 60      # 全層で本体と比較
    python fix_hybrid.py                       # 使い方と層の一覧

### 何をするか

1. **見積もり順**(fix_pivot2.py と同じ)で解く。速いが、厳密消去が早く
   行き止まりになることがあり、その分 lambda が緩くなる。
2. core が空ならそれで確定(消去が尽きた = codim/2 が厳密)。
3. core が残ったときだけ、**本体の順序**を予算秒まで走らせる。
4. 両方出たら **lambda の最小**を採る。

### なぜ健全か

どの経路の報告値も lambda の**上界**である。消去の一歩は陰関数定理で
ちょうど 1/2 を厳密に与え、残った core は解消器が上界で押さえる。
したがって二つの上界の最小も上界で、**どちらか片方より悪くなることはない**。
予算で本体順を打ち切った場合も、見積もり順の値(= 健全な上界)が残る。

### 測定 (著者の環境、(3,3,3) r=1、n_data=3)

| 層 | 本体 | 見積もり順 | この案 (予算 60s) |
|---|---|---|---|
| 0 [0,2] | 1.8s 9/2 | 0.4s 9/2 | 0.4s 9/2  (core 空で確定) |
| 1 [1,1] | 1.9s 4   | 0.4s 4   | 0.4s 4    (core 空で確定) |
| 2 [0,1] | 1.1s 4   | 0.7s 4   | 1.8s 4 |
| 3 [2,0] | 414s 9/2 | 6.7s 9/2 | 67s 9/2   (本体順を予算で打ち切り) |
| 4 [1,0] | 11.7s 4  | 6.6s 9/2 | 18s 4     (**悪化しない**) |
| 5 [0,0] | 6.6s 9/2 | 9.4s 9/2 | 16s 9/2 |

予算は精度と速さのつまみで、大きくするほど本体に近づき、**どんな値でも
本体より悪い lambda は返さない**。
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import (make_exact_data, parse_or_usage, pick_stratum,  # noqa: E402
                     setup_path, solve)

setup_path()

_ALL = len(sys.argv) > 3 and sys.argv[3] == "all"
if _ALL:
    sys.argv[3] = "-1"
BUDGET = int(sys.argv[5]) if len(sys.argv) > 5 else 60
H, r, si, nd, _ = parse_or_usage(os.path.basename(__file__), sys.argv,
                                 with_timeout=False)

import sympy as sp                                             # noqa: E402
import rlct.models.nn_rlct as NN                                # noqa: E402
import rlct.closers.strata_closer as SC                         # noqa: E402

_orig_cand = NN._regular_candidates
_orig_elim = NN._eliminate_regular


def _estimate(polys, gi, v, idx, na, nb):
    """A^d h(-B/A) の項数の見積もり。v-次数 e の単項式は ~ nb^e na^(d-e) 項。"""
    j = idx[v]
    lna, lnb = math.log(max(na, 1)), math.log(max(nb, 1))
    tot = 0.0
    for hj, P in enumerate(polys):
        if hj == gi or P is None:
            continue
        monoms = P.monoms()
        d = max((m[j] for m in monoms), default=0)
        for m in monoms:
            e = m[j]
            tot += math.exp(min(e * lnb + (d - e) * lna, 60.0))
    return tot


def _eliminate_cheap(gens, variables, verbose=False):
    """候補集合は本体と同じ。並べ替えだけ見積もりに変える。"""
    gens = [sp.expand(g) for g in gens if g != 0]
    variables = list(variables)
    eliminated = []
    while gens and variables:
        idx = {v: i for i, v in enumerate(variables)}
        polys = []
        for g in gens:
            try:
                polys.append(sp.Poly(g, *variables))
            except sp.PolynomialError:
                polys.append(None)
        scored = []
        for _s, gi, v, A, B in _orig_cand(gens, variables):
            na = 1 if A.is_number else len(sp.Add.make_args(A))
            nb = 1 if B.is_number else len(sp.Add.make_args(B))
            scored.append((_estimate(polys, gi, v, idx, na, nb), gi, v, A, B))
        scored.sort(key=lambda t: t[0])
        used = None
        for _e, gi, v, A, B in scored:
            new_gens, ok = [], True
            for hj, h in enumerate(gens):
                if hj == gi:
                    continue
                num = NN._pseudo_substitute(h, v, A, B, variables)
                if num is None:
                    ok = False
                    break
                if num != 0:
                    new_gens.append(num)
            if not ok:
                continue
            used = (gi, v, new_gens)
            break
        if used is None:
            break
        gi, v, new_gens = used
        variables = [w for w in variables if w is not v]
        gens = NN._linear_reduce(new_gens, variables)
        eliminated.append(v)
    return gens, variables, eliminated


def hybrid(Ws, X, *, budget: int):
    """見積もり順 -> (core が残れば) 本体順を予算まで -> lambda の最小。"""
    NN._eliminate_regular = _eliminate_cheap
    t0 = time.time()
    try:
        a = solve(Ws, X, timeout=100000)
    finally:
        NN._eliminate_regular = _orig_elim
    t_cheap = time.time() - t0
    lam_a, nc_a = a[0], a[4]
    if lam_a is not None and nc_a == 0:
        # 消去が尽きた。lambda = codim/2 が厳密なので本体順を走らせる必要はない
        return lam_a, a, None, t_cheap, 0.0, "core 空で確定"
    t1 = time.time()
    b = solve(Ws, X, timeout=budget)
    t_orig = time.time() - t1
    lam_b = b[0]
    if lam_b is None:
        return lam_a, a, b, t_cheap, t_orig, f"本体順は予算 {budget}s で打ち切り"
    if lam_a is None:
        return lam_b, a, b, t_cheap, t_orig, "見積もり順が未完"
    lam = min(sp.Rational(lam_a), sp.Rational(lam_b))
    why = ("本体順が良い" if lam == sp.Rational(lam_b) != sp.Rational(lam_a)
           else "一致" if lam_a == lam_b else "見積もり順が良い")
    return lam, a, b, t_cheap, t_orig, why


if not _ALL:
    orb, cod, oI, Ws, ranks = pick_stratum(H, r, si)
    X = make_exact_data(nd, H[-1], seed=1)
    lam, a, b, tc, to_, why = hybrid(Ws, X, budget=BUDGET)
    print(f"HYBRID H={tuple(H)} r={r} 縮約部の階数={ranks} n_data={nd} "
          f"codim={cod} ord_I={oI} 予算={BUDGET}s  lam={lam}  "
          f"(見積もり順 {a[0]} / {tc:.1f}s、本体順 "
          f"{b[0] if b else '走らせず'} / {to_:.1f}s、{why})")
    raise SystemExit(0)

# --- all: 全層で本体と比べる ------------------------------------------
Hr = [h - r for h in H]
n = len(SC.dln_strata(Hr, seed=0))
print(f"H={tuple(H)} r={r}: 層 {n} 個。本体とこの案を比べます "
      f"(n_data={nd}、予算 {BUDGET}s)\n")
print(f"  {'番号':>4} {'階数':>8} {'本体 λ':>8} {'本体 秒':>9} "
      f"{'案 λ':>7} {'案 秒':>8}  判定 / 理由")
bad = 0
sum0 = sum1 = 0.0
for i in range(n):
    orb, cod, oI, Ws, ranks = pick_stratum(H, r, i)
    X = make_exact_data(nd, H[-1], seed=1)
    t0 = time.time()
    o0 = solve(Ws, X, timeout=100000)
    t0_ = time.time() - t0
    lam1, a, b, tc, to_, why = hybrid(Ws, X, budget=BUDGET)
    t1_ = tc + to_
    sum0 += t0_
    sum1 += t1_
    lam0 = o0[0]
    if lam0 is None or lam1 is None:
        verdict = "timeout"
    elif sp.Rational(lam1) > sp.Rational(lam0):
        verdict = f"**悪化 {lam0} -> {lam1}**"
        bad += 1
    elif sp.Rational(lam1) < sp.Rational(lam0):
        verdict = f"**改善 {lam0} -> {lam1}**"
    else:
        verdict = "OK"
    print(f"  {i:>4} {str(ranks):>8} {str(lam0):>8} {t0_:>8.1f}s "
          f"{str(lam1):>7} {t1_:>7.1f}s  {verdict} / {why}")
print(f"\n悪化した層: {bad}/{n}")
print(f"合計時間: 本体 {sum0:.1f}s  ->  この案 {sum1:.1f}s "
      f"({sum0/max(sum1,1e-9):.1f} 倍)")
