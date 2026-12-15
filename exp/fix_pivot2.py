"""ピボット選択に膨張量の見積もりを入れた案を実測する。本体は書き換えない。

    python fix_pivot2.py H r 層の番号 n_data
    python fix_pivot2.py                     # 使い方と層の一覧
    python fix_pivot2.py 3-3-3 1 all 3       # 全層を回して悪化を検出

**注意: この案はそのままでは採用できません。** (3,3,3) r=1 の層 4 ([1,0]) で
lambda が 4 -> 9/2 に悪化します。速さは 61 倍 (467s -> 7.7s) ですが、
厳密消去の回数が減って、その分を解消器の上界が肩代わりするためです。
詳細は claude/elimination-pivot-cost.md。計測と比較のための道具です。

原理:
    A^d h(-B/A) = sum_e c_e (-B)^e A^(d-e)        (d = deg_v h)
なので h の v-次数 e の単項式は ~ nb^e * na^(d-e) 項に膨らむ。本体の
_regular_candidates の score には d が入っていないので、ここで

    est(v, gi) = sum_h sum_{m in h} nb^{e(m)} * na^{d_h - e(m)}

を log で評価して最小の候補を選ぶ。候補集合は本体と同じで、順序だけ変える。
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
H, r, si, nd, _to = parse_or_usage(os.path.basename(__file__), sys.argv,
                                   with_timeout=False)

import sympy as sp                                             # noqa: E402
import rlct.models.nn_rlct as NN                                # noqa: E402
import rlct.closers.strata_closer as SC                         # noqa: E402

_orig_cand = NN._regular_candidates
_orig_elim = NN._eliminate_regular
MAXTERMS = [0]
NSUBST = [0]


def _estimate(polys, gi, v, idx, na, nb):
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


def _eliminate2(gens, variables, verbose=False):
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
            new_gens, ok, worst = [], True, 0
            for hj, h in enumerate(gens):
                if hj == gi:
                    continue
                num = NN._pseudo_substitute(h, v, A, B, variables)
                NSUBST[0] += 1
                if num is None:
                    ok = False
                    break
                if num != 0:
                    new_gens.append(num)
                    worst = max(worst, len(sp.Add.make_args(num)))
            if not ok:
                continue
            used = (gi, v, new_gens, worst)
            break
        if used is None:
            break
        gi, v, new_gens, worst = used
        MAXTERMS[0] = max(MAXTERMS[0], worst)
        variables = [w for w in variables if w is not v]
        gens = NN._linear_reduce(new_gens, variables)
        eliminated.append(v)
    return gens, variables, eliminated


def run(si_, patched):
    NN._eliminate_regular = _eliminate2 if patched else _orig_elim
    MAXTERMS[0] = NSUBST[0] = 0
    orb, cod, oI, Ws, ranks = pick_stratum(H, r, si_)
    X = make_exact_data(nd, H[-1], seed=1)
    t0 = time.time()
    out = solve(Ws, X, timeout=100000)
    return ranks, cod, oI, out, time.time() - t0


if not _ALL:
    ranks, cod, oI, out, el = run(si, True)
    print(f"FIXED2 H={tuple(H)} r={r} 縮約部の階数={ranks} n_data={nd} "
          f"codim={cod} ord_I={oI}  lam={out[0]} m={out[1]} lam_reg={out[2]} "
          f"lam_core={out[3]} core={out[4]}本  "
          f"中間式の最大項数 {MAXTERMS[0]}  代入回数 {NSUBST[0]}  {el:.1f}s")
    raise SystemExit(0)

# --- all: 全層で本体と比べ、lambda の悪化を検出する ----------------------
Hr = [h - r for h in H]
n = len(SC.dln_strata(Hr, seed=0))
print(f"H={tuple(H)} r={r}: 層 {n} 個を本体と見積もり順で比べます "
      f"(n_data={nd})\n")
print(f"  {'番号':>4} {'階数':>8} {'本体 λ':>8} {'本体 秒':>9} "
      f"{'新 λ':>8} {'新 秒':>8} {'最大項数':>9}  判定")
bad = 0
for i in range(n):
    ranks, _c, _o, o0, t0_ = run(i, False)
    _r2, _c2, _o2, o1, t1_ = run(i, True)
    lam0, lam1 = o0[0], o1[0]
    verdict = "OK"
    if lam0 is None or lam1 is None:
        verdict = "timeout"
    elif lam1 > lam0:
        verdict = f"**悪化 {lam0} -> {lam1}**"
        bad += 1
    elif lam1 < lam0:
        verdict = f"**改善 {lam0} -> {lam1}** (本体が緩かった)"
    print(f"  {i:>4} {str(ranks):>8} {str(lam0):>8} {t0_:>8.1f}s "
          f"{str(lam1):>8} {t1_:>7.1f}s {MAXTERMS[0]:>9}  {verdict}")
print(f"\n悪化した層: {bad}/{n}"
      + ("  -> この案は採用できません。" if bad else
         "  -> この形状では悪化なし (他の形状でも確かめてください)。"))
