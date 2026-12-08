r"""coord_vs_point.py — 欠陥 C: 座標効果と点効果を切り分け、食い違う葉を特定する

問い
----
`build_exact_dln` の seed を振ると λ_local が 11/2, 9/2, 11/2 と動いた。
これは**点が違う**のか、それとも**座標が違う**のか。

設計
----
λ は線形座標変換で不変なので、二つの実験で切り分けられる。

  実験 1 (座標効果): **同じ点** (seed 固定) の core に複数の正則線形変換を
      かけて解消器にかける。値が動けば、動いた分は純粋に座標効果である。

  実験 2 (点効果): 各 seed の core を**同一の正規座標**で解く。正規座標は
      2 次部分の共通核 `L` を座標軸に乗せたもの (`L` は座標に依らない
      内在的部分空間なので、これは点ごとに well-defined な基準である)。
      それでも値が違えば、点が本当に違う。

機構の特定
----------
各座標でチャート木を取り、`λ_core = min_j (h_j+1)/k_j` を達成した葉を
並べる。どちらかの座標で**より小さい値を持つ葉が探索されていない**なら
中心選択か分枝限定の打ち切りが原因、**同じ葉が違う値を返す**なら
チャートの閉じ方 (単元判定 / Newton 打ち切り) が原因である。
"""
from __future__ import annotations
import argparse
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import sympy as sp

from exp._harness_paths import nn_rlct as NR
from exp.core_bound import tau_bound, adapted_basis
from exp.core_resolve import drop_unit_factors, dedup_proportional


def _no_pulp() -> None:
    try:
        import pulp
        if not pulp.listSolvers(onlyAvailable=True):
            pulp.LpProblem = None                               # type: ignore
    except Exception:                                           # noqa: BLE001
        pass


def core_of_seed(H, n_data: int, seed: int):
    """seed の θ* から core (単元除去済み) とその変数、λ_reg を返す。"""
    import torch
    import torch.nn as nn
    from exp._harness_paths import fiber_ideal_from_torch
    from exp.core_probe import build_exact_dln

    Ws, Xn = build_exact_dln(H, n_data, seed=seed)
    mods = []
    for W in reversed(Ws):
        lin = nn.Linear(W.shape[1], W.shape[0], bias=False).double()
        with torch.no_grad():
            lin.weight.copy_(torch.tensor(np.asarray(W, dtype=float)))
        mods.append(lin)
    model = nn.Sequential(*mods).double()
    X = torch.tensor(Xn, dtype=torch.float64)
    out = fiber_ideal_from_torch(model, X, loss="regression",
                                params=[n for n, _ in model.named_parameters()])
    V = list(out["variables"])
    gens = NR._linear_reduce(list(out["generators"]), V)
    free = [v for v in V if not any(v in g.free_symbols for g in gens)]
    sym = out.get("symmetry_vectors") or []
    gauge = NR._gauge_fix(sym, V)[0] if sym else []
    rest = [v for v in V if v not in set(free) | set(gauge)]
    cg, cv, regular = NR._eliminate_regular(gens, rest)
    lam_reg = sp.Rational(len(regular), 2)
    if not cg:
        return lam_reg, [], []
    red, _ = drop_unit_factors(cg, cv, verbose=False)
    red = dedup_proportional(red, cv, verbose=False)
    used = set().union(*[r.free_symbols for r in red])
    return lam_reg, red, [v for v in cv if v in used]


def transform(gens, V, P):
    """生成元を座標変換 P で移す。P の列が新しい基底。"""
    n = len(V)
    Y = sp.symbols(f"w0:{n}", real=True)
    sub = {V[i]: sum(P[i, j] * Y[j] for j in range(n)) for i in range(n)}
    out = [g for g in (sp.expand(g.subs(sub)) for g in gens) if g != 0]
    return out, list(Y)


def random_rational_map(n: int, rng, denom: int = 3):
    """小さい有理数成分の正則行列 (単模行列の積なので det = ±1)。"""
    P = sp.eye(n)
    for _ in range(3 * n):
        i, j = rng.integers(0, n, size=2)
        if i == j:
            continue
        c = sp.Rational(int(rng.integers(-denom, denom + 1)), 1)
        if c == 0:
            continue
        E = sp.eye(n)
        E[int(i), int(j)] = c
        P = P * E
    return P


def chart_summary(L) -> Dict:
    """解消データから、λ を達成した葉と葉の統計を取る。"""
    res = getattr(L, "resolution", None)
    if res is None:
        return {"charts": 0, "closed": 0, "leaves": [], "how": {}}
    ch = getattr(res, "charts", None) or getattr(res, "nodes", None) or {}
    ch = list(ch.values()) if isinstance(ch, dict) else list(ch)
    leaves, how = [], {}
    for c in ch:
        st = getattr(c, "status", None) or getattr(c, "closed_by", None) or (
            "closed" if getattr(c, "closed", None) is not None else "open")
        how[str(st)] = how.get(str(st), 0) + 1
        k = list(getattr(c, "k", []) or [])
        h = list(getattr(c, "h", []) or [])
        cand = [sp.Rational(hj + 1, kj) for kj, hj in zip(k, h) if kj > 0]
        if cand and getattr(c, "closed", None) is not None:
            leaves.append((min(cand), getattr(c, "name", "?"), tuple(k), tuple(h)))
    leaves.sort(key=lambda t: t[0])
    return {"charts": len(ch),
            "closed": sum(1 for c in ch if getattr(c, "closed", None) is not None),
            "leaves": leaves, "how": how}


def solve(gens, V, *, max_depth: int, max_charts: int, label: str,
          verbose_charts: bool = False):
    t0 = time.time()
    try:
        L = NR.local_rlct_from_ideal(gens, V, max_depth=max_depth,
                                     max_charts=max_charts)
    except MemoryError:
        print(f"  {label:<22} MemoryError ({time.time()-t0:.0f}s)")
        return None
    except Exception as e:                                      # noqa: BLE001
        print(f"  {label:<22} {type(e).__name__}: {str(e)[:50]}")
        return None
    opt, _w, _st = tau_bound(gens, V)
    tau = (sp.Rational(opt).limit_denominator(10 ** 6) / 2
           if opt is not None else None)
    cs = chart_summary(L)
    print(f"  {label:<22} λ_core = {str(L.rlct):>5}  m = {L.multiplicity}  "
          f"tau = {str(tau):>4}  チャート {cs['charts']:>4} (閉 {cs['closed']:>4})  "
          f"{time.time()-t0:5.1f}s")
    if verbose_charts:
        print(f"      閉じ方: {cs['how']}")
        for val, name, k, h in cs["leaves"][:4]:
            nzk = [x for x in k if x]
            print(f"      葉 {name}: min (h+1)/k = {val}  "
                  f"k の非零 {nzk[:8]}  h {[x for x in h][:8]}")
    return {"lam": sp.Rational(L.rlct), "m": L.multiplicity, "tau": tau,
            "summary": cs}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", default="3-3-3")
    ap.add_argument("--n-data", type=int, default=24)
    ap.add_argument("--seeds", default="0,1,2,4")
    ap.add_argument("--maps", type=int, default=4,
                    help="実験 1 でかけるランダム線形変換の数")
    ap.add_argument("--max-depth", type=int, default=12)
    ap.add_argument("--max-charts", type=int, default=50000)
    ap.add_argument("--only", default="both", choices=["coord", "point", "both"])
    a = ap.parse_args()
    _no_pulp()
    H = tuple(int(x) for x in a.H.split("-"))
    seeds = [int(x) for x in a.seeds.split(",")]
    rng = np.random.default_rng(0)

    cores: Dict[int, Tuple] = {}
    for s in seeds:
        t0 = time.time()
        lam_reg, gens, V = core_of_seed(H, a.n_data, s)
        cores[s] = (lam_reg, gens, V)
        print(f"seed {s}: λ_reg = {lam_reg}、core {len(V)} 変数 / "
              f"{len(gens)} 生成元  ({time.time()-t0:.0f}s)", flush=True)

    if a.only in ("coord", "both"):
        s = seeds[0]
        lam_reg, gens, V = cores[s]
        print(f"\n=== 実験 1: 同じ点 (seed {s}) に線形変換をかける ===")
        print("  λ は線形変換で不変なので、値が動いた分はすべて座標効果。")
        vals = []
        r = solve(gens, V, max_depth=a.max_depth, max_charts=a.max_charts,
                  label="恒等 (元の座標)", verbose_charts=True)
        if r:
            vals.append(r["lam"])
        P, k = adapted_basis(gens, V)
        if P is not None:
            g2, V2 = transform(gens, V, P)
            r = solve(g2, V2, max_depth=a.max_depth, max_charts=a.max_charts,
                      label=f"L 適合 (dim L = {k})", verbose_charts=True)
            if r:
                vals.append(r["lam"])
        for t in range(a.maps):
            P = random_rational_map(len(V), rng)
            g2, V2 = transform(gens, V, P)
            r = solve(g2, V2, max_depth=a.max_depth, max_charts=a.max_charts,
                      label=f"ランダム有理変換 {t}")
            if r:
                vals.append(r["lam"])
        if vals:
            print(f"\n  座標効果: λ_core の範囲 {min(vals)} 〜 {max(vals)}"
                  f"  ({len(set(vals))} 通りの値)")
            if len(set(vals)) > 1:
                print("  **同一の点で値が動いた -> 座標依存性を確認。"
                      f"健全な上界は最小値 {min(vals)}。**")
            else:
                print("  同一の点では値が動かなかった。")

    if a.only in ("point", "both"):
        print(f"\n=== 実験 2: 各 seed を同一の正規座標 (L 適合) で解く ===")
        print("  L は座標に依らない内在的部分空間なので点ごとに well-defined。")
        print(f"  {'seed':>5} {'λ_reg':>6} {'dim L':>6}  (元の座標 / L 適合)")
        rows = []
        for s in seeds:
            lam_reg, gens, V = cores[s]
            if not gens:
                print(f"  {s:>5} {str(lam_reg):>6}  core 空")
                continue
            r0 = solve(gens, V, max_depth=a.max_depth,
                       max_charts=a.max_charts, label=f"seed {s} 元の座標")
            P, k = adapted_basis(gens, V)
            r1 = None
            if P is not None:
                g2, V2 = transform(gens, V, P)
                r1 = solve(g2, V2, max_depth=a.max_depth,
                           max_charts=a.max_charts,
                           label=f"seed {s} L 適合 (dim L={k})")
            rows.append((s, lam_reg, k if P is not None else 0,
                         r0["lam"] if r0 else None,
                         r1["lam"] if r1 else None))
        print(f"\n  {'seed':>5} {'λ_reg':>6} {'dim L':>6} {'元':>6} {'L 適合':>8} "
              f"{'λ (L 適合)':>11}")
        for s, lr, k, v0, v1 in rows:
            tot = (lr + v1) if v1 is not None else None
            print(f"  {s:>5} {str(lr):>6} {k:>6} {str(v0):>6} {str(v1):>8} "
                  f"{str(tot):>11}")
        got = [v1 for _s, _lr, _k, _v0, v1 in rows if v1 is not None]
        if got:
            if len(set(got)) == 1:
                print(f"\n  **正規座標では全 seed が {got[0]} で一致 -> "
                      f"seed 差は純粋に座標効果だった。**")
            else:
                print(f"\n  正規座標でも {sorted(set(got))} に割れる -> "
                      f"点が本当に違う部分がある。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
