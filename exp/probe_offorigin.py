r"""probe_offorigin.py — 例外因子上の原点以外に非正規交差点が残っているかを訊く

何を決めたいか
--------------
H=(3,3,3), k=1 の core で解消器は座標ごとに違う λ_core (3 と 2) を返す。
帳簿 (`k`,`h`,`phi`,`unit`) は代入検証で全通過、枝刈りと `max_depth` も
否定済みなので、残る容疑者は

    `resolve_singularities` の `if recenter and n <= recenter_max_vars:`
    (既定 recenter_max_vars = 4、core は 12 変数なので**門前払い**)

だけである。門前払いされると例外因子上の原点以外に非正規交差点が残ったまま
終わりうる。そうなると `min over charts` は真の最小ではなく**上界**になる。

なぜ `recenter_max_vars` を上げた再解消ではなく これを使うか
-----------------------------------------------------------
`_offorigin_centers` の律速は `sp.solve(eqs, others)` で、11 変数では
完走しない (実測 580 秒で未完、再解消は 3400 秒で未完)。そこで

    **数値で候補を探し、厳密演算で判定する。**

厳密に検証できた点が一つでも出れば、その chart の解消は完備でないことの
**証明**になる (数値は候補の提示にしか使わない)。見つからない場合は
**何も証明しない** — そこは正直に報告する。

判定の条件 (`_offorigin_centers` の docstring と同じ)
---------------------------------------------------
例外因子 `{x_e = 0}` 上で

    g := f_rest|_{x_e=0} = 0   かつ   ∂g/∂v = 0  (v は x_e 以外)

かつ **その点がもとの原点に写る** (`phi(p) = 0`)。原点そのものは除く。

使い方
------
    python probe_offorigin.py --core core_333.txt
    python probe_offorigin.py --core core_333.txt --adapted --starts 400
    python probe_offorigin.py --core core_333.txt --exact-solve --timeout 600
"""
from __future__ import annotations
import argparse
import os
import signal
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import sympy as sp


def _load():
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (here, os.path.dirname(here), os.getcwd()):
        if p not in sys.path:
            sys.path.insert(0, p)
    NR = RS = None
    for mod in ("rlct.models.nn_rlct", "nn_rlct"):
        try:
            NR = __import__(mod, fromlist=["x"]); break
        except ImportError:
            continue
    for mod in ("rlct.core.resolve_singularity", "resolve_singularity"):
        try:
            RS = __import__(mod, fromlist=["x"]); break
        except ImportError:
            continue
    lc = db = dd = ab = None
    for mod in ("exp.core_bound", "core_bound"):
        try:
            m = __import__(mod, fromlist=["x"])
            lc, ab = m.load_core, m.adapted_basis; break
        except (ImportError, AttributeError):
            continue
    for mod in ("exp.core_resolve", "core_resolve"):
        try:
            m = __import__(mod, fromlist=["x"])
            db, dd = m.drop_unit_factors, m.dedup_proportional; break
        except (ImportError, AttributeError):
            continue
    miss = [n for n, v in (("nn_rlct", NR), ("resolve_singularity", RS),
                           ("core_bound", lc), ("core_resolve", db)) if v is None]
    if miss:
        raise SystemExit(f"import できません: {miss}。"
                         " リポジトリのルートで実行してください。")
    return NR, RS, lc, db, dd, ab


class _TO(Exception):
    pass


def _alarm(sec):
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(_TO()))
    signal.alarm(max(int(sec), 1))


def exceptional_vars(chart) -> List:
    return [v for v, kv, hv in zip(chart.gens, chart.k, chart.h)
            if kv > 0 or hv > 0]


def verify_point_exact(g, others, pt: Dict, phi: Dict, e, tol_den=10 ** 6):
    """候補を有理数に丸めて**厳密に**検証する。

    返り値 (厳密に成立したか, メモ)。条件は
      g(p) = 0、 ∂g/∂v(p) = 0 (全 v)、 phi(p) = 0、 p != 0。
    """
    rp = {}
    for v, val in pt.items():
        rp[v] = sp.Rational(float(val)).limit_denominator(tol_den)
    rp[e] = sp.S.Zero
    if all(x == 0 for x in rp.values()):
        return False, "原点なので除外"
    if sp.expand(g.subs(rp)) != 0:
        return False, "g(p) != 0 (厳密)"
    for v in others:
        if sp.expand(sp.diff(g, v).subs(rp)) != 0:
            return False, f"d g/d {v} (p) != 0 (厳密)"
    for x, expr in phi.items():
        if sp.expand(sp.sympify(expr).subs(rp)) != 0:
            return False, f"phi({x}) != 0 なので原点に写らない"
    return True, "**厳密に成立**"


def numeric_candidates(g, others, e, *, starts=200, seed=0, min_norm=1e-3):
    """g = 0 かつ 勾配 = 0 の実点を数値で探す。候補のリストを返す。"""
    try:
        from scipy.optimize import least_squares
    except ImportError:
        return []
    eqs = [g] + [sp.diff(g, v) for v in others]
    f = sp.lambdify(others, eqs, "numpy")

    def res(x):
        out = f(*x)
        return np.asarray([float(z) for z in out], dtype=float)

    rng = np.random.default_rng(seed)
    cands, n = [], len(others)
    for _ in range(starts):
        x0 = rng.normal(0, 1.0, size=n)
        try:
            r = least_squares(res, x0, xtol=1e-14, ftol=1e-14, gtol=1e-14,
                              max_nfev=400)
        except Exception:                                      # noqa: BLE001
            continue
        if not np.all(np.isfinite(r.x)):
            continue
        if float(np.linalg.norm(r.x)) < min_norm:
            continue                                            # 原点は除く
        if float(np.max(np.abs(res(r.x)))) > 1e-9:
            continue
        cands.append({v: float(val) for v, val in zip(others, r.x)})
    # 近いものをまとめる
    uniq = []
    for c in cands:
        vec = np.array([c[v] for v in others])
        if not any(np.linalg.norm(vec - np.array([u[v] for v in others])) < 1e-6
                   for u in uniq):
            uniq.append(c)
    return uniq


def probe_chart(RS, chart, *, starts, exact_solve, timeout, verbose=True):
    """1 chart を調べる。厳密に検証できた点のリストを返す。"""
    exc = exceptional_vars(chart)
    f = chart.f_rest()
    hits = []
    for e in exc:
        others = [v for v in chart.gens if v != e]
        g = sp.expand(f.subs({e: 0}))
        if g == 0 or not g.free_symbols:
            continue
        t0 = time.time()
        cands = []
        if exact_solve:
            _alarm(timeout)
            try:
                sols = sp.solve([g] + [sp.diff(g, v) for v in others],
                                others, dict=True)
                signal.alarm(0)
                for s in sols[:4]:
                    cands.append({v: s.get(v, sp.S.Zero) for v in others})
            except _TO:
                signal.alarm(0)
                if verbose:
                    print(f"      {e}: 厳密 solve が {timeout}s で未完 -> 数値へ")
            except Exception:                                  # noqa: BLE001
                signal.alarm(0)
        if not cands:
            cands = numeric_candidates(g, others, e, starts=starts)
        ver, why = [], []
        for c in cands:
            ok, note = verify_point_exact(g, others, dict(c), chart.phi, e)
            if ok:
                ver.append((e, c))
            else:
                why.append(note)
            # なぜ落ちたかを分けて見る: phi(p)=0 を満たすか、残差はどれだけか
            resid = max(abs(float(sp.expand(g).subs(
                {**{v: sp.Float(c[v]) for v in others}, e: 0}))),
                *[abs(float(sp.expand(sp.diff(g, v)).subs(
                    {**{vv: sp.Float(c[vv]) for vv in others}, e: 0})))
                  for v in others[:3]])
            phin = max([abs(float(sp.sympify(ex).subs(
                {**{v: sp.Float(c[v]) for v in others}, e: 0})))
                for ex in list(chart.phi.values())] or [0.0])
            why.append(f"数値残差 {resid:.2e}、|phi(p)|max {phin:.2e}")
        if verbose:
            print(f"      例外変数 {e}: g の項数 "
                  f"{len(sp.Poly(g, *others).monoms()) if g.free_symbols else 0}"
                  f"、候補 {len(cands)}、**厳密に検証できた点 {len(ver)}**"
                  f"  ({time.time()-t0:.1f}s)")
            for w in why[:6]:
                print(f"        候補が落ちた理由: {w}")
        hits.extend(ver)
    return hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", required=True)
    ap.add_argument("--adapted", action="store_true",
                    help="L 適合座標でも調べる")
    ap.add_argument("--starts", type=int, default=200)
    ap.add_argument("--exact-solve", action="store_true",
                    help="まず sp.solve を試す (重い)")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--max-charts-probe", type=int, default=12,
                    help="調べる chart の数の上限 (最小を与える chart とその祖先)")
    ap.add_argument("--max-depth", type=int, default=12)
    a = ap.parse_args()

    NR, RS, load_core, drop_units, dedup, adapted_basis = _load()
    try:
        import pulp
        if not pulp.listSolvers(onlyAvailable=True):
            pulp.LpProblem = None                               # type: ignore
    except Exception:                                           # noqa: BLE001
        pass

    V, G = load_core(a.core)
    red, _ = drop_units(G, V, verbose=False)
    red = dedup(red, V, verbose=False)
    used = set().union(*[g.free_symbols for g in red])
    RV = [v for v in V if v in used]
    coords = [("元の座標", red, RV)]
    if a.adapted:
        P, k = adapted_basis(list(red), list(RV))
        if P is not None and k:
            n = len(RV)
            Y = sp.symbols(f"z0:{n}", real=True)
            sub = {RV[i]: sum(P[i, j] * Y[j] for j in range(n))
                   for i in range(n)}
            ga = [g for g in (sp.expand(g.subs(sub)) for g in red) if g != 0]
            coords.append((f"L 適合座標 (dim L={k})", ga, list(Y)))

    print(f"=== core: {a.core} -> {len(RV)} 変数 / {len(red)} 生成元 ===")
    print("  数値で候補を探し、**厳密演算で判定**します。")
    print("  厳密に検証できた点が 1 つでも出れば、その chart の解消は"
          "完備でないことの証明になります。\n")

    verdict = {}
    for cname, gens, Vs in coords:
        print(f"--- {cname} ---")
        t0 = time.time()
        L = NR.local_rlct_from_ideal(list(gens), list(Vs),
                                     max_depth=a.max_depth, max_charts=200000)
        r = L.resolution
        print(f"  λ_core = {L.rlct}  m = {L.multiplicity}  "
              f"nodes={len(r.nodes)} done={len(r.charts)}  ({time.time()-t0:.1f}s)")
        # 最小を与える chart とその祖先を調べる
        best, bestv = None, None
        for c in r.charts:
            try:
                lm, _m = c.local_rlct()
            except Exception:                                  # noqa: BLE001
                continue
            if lm is not None and (bestv is None or lm < bestv):
                best, bestv = c, sp.Rational(lm)
        if best is None:
            print("  報告に使われた chart が取れません")
            continue
        chain = [best.name]
        nm = best.name
        while "-" in nm:
            nm = nm.rsplit("-", 1)[0]
            chain.append(nm)
        chain = [n for n in chain if n in r.nodes][:a.max_charts_probe]
        print(f"  最小を与える chart = {best.name} (λ={bestv})、"
              f"祖先を含め {len(chain)} 個を調べます")
        allhits = []
        for nm in chain:
            ch = r.nodes[nm]
            print(f"    {nm[:46]:<46} status={getattr(ch,'status','?')}")
            try:
                hits = probe_chart(RS, ch, starts=a.starts,
                                   exact_solve=a.exact_solve,
                                   timeout=a.timeout)
            except Exception as e:                             # noqa: BLE001
                print(f"      {type(e).__name__}: {str(e)[:60]}")
                continue
            if hits:
                allhits.append((nm, hits))
        verdict[cname] = allhits
        print()

    print("=== 判定 ===")
    any_hit = False
    for cname, hits in verdict.items():
        if hits:
            any_hit = True
            print(f"  {cname}: **原点以外の非正規交差点が残っています**")
            for nm, hs in hits:
                e, pt = hs[0]
                nz = {str(k): v for k, v in pt.items() if abs(v) > 1e-6}
                print(f"    chart {nm[:40]}、例外変数 {e}、"
                      f"厳密に検証できた点 {len(hs)} 個")
                print(f"      例: 非ゼロ成分 {len(nz)} 個 "
                      f"{list(nz.items())[:4]}")
        else:
            print(f"  {cname}: 厳密に検証できた点は見つかりませんでした "
                  f"(**これは「無い」ことの証明ではありません**)")
    if any_hit:
        print("\n  => 解消は完備ではありません。`min over charts` は真の最小では")
        print("     なく上界です。12 変数では `recenter_max_vars=4` の門で")
        print("     原点以外の中心が探索されないので、**門が原因だと確定します。**")
        print("     対策: recenter_max_vars を変数数以上にする"
              " (再解消は重いので計算資源が要ります)。")
    else:
        print("\n  => 門が原因だという証拠は得られませんでした。")
        print("     `--starts` を増やす、`--exact-solve` を試す、")
        print("     あるいは中心選択 (`_min_center` / `_ilp_min_hitting_set`)")
        print("     を疑う段階です。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
