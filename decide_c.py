r"""decide_c.py — 欠陥 C の残り一つの容疑者を潰す (単体で走る)

何を決めたいか
--------------
H=(3,3,3), k=1 の core で、解消器は**渡された座標ごとに違う λ_core** を返す。

    元の座標     λ_core = 3
    L 適合座標   λ_core = 2        (L = 2 次部分の共通核、dim 4〜5)

λ は線形座標変換で不変なので少なくとも一方は誤り。しかも `λ_core ≤ 2` は
**解消器を使わずに** τ の LP と厳密な線形代数だけから出るので、
**元の座標の 3 は誤りだと確定している**。参照 `λ_DLN = 4` は `λ_core = 3/2` を
要求するので、真値は 3/2、健全に言える上界は 2。

ここまでで潰した容疑者
----------------------
| 容疑者 | 結果 |
|---|---|
| チャートの帳簿 (`k`,`h`,`phi`,`unit`) | **否定**。引き戻し恒等式・ヤコビアン・値が両座標系で全通過 |
| 枝刈り | **否定**。`prune=False` で全 36 チャート解いても 3 のまま |
| `max_depth` | **否定**。12 / 20 / 24 で不変 |
| `recenter` フラグ | **否定**。`True` でも 3 のまま |
| **`recenter_max_vars` の門** | **未決着** ← これを決めたい |

最後の容疑者の中身
------------------
`resolve_singularities` には

    if recenter and n <= recenter_max_vars:      # 既定 recenter_max_vars = 4

という門がある。core は 12 変数なので、**`recenter=True` にしても原点以外の
中心の付け替えは一度も実行されない**。解消が例外因子上の原点以外で正規交差に
なっていないまま終わると、`min over charts` は真の最小ではなく**上界**になる
(解消器自身の警告文が言っているのもこれ)。

この環境 (2 コア・8 GB) では `recenter_max_vars=16` が 3400 秒、
`_offorigin_centers` の直接呼び出しが 580 秒で完走しなかった。

期待される結果
--------------
* `λ_core` が 3 より小さくなる -> **門が原因だと確定**。
  3/2 まで落ちれば参照値と一致して欠陥 C は解決。
* 変わらない -> 残るのは中心選択 (`_min_center` / `_ilp_min_hitting_set`) か
  探索戦略そのもの。

使い方
------
    python decide_c.py --core core_333.txt
    python decide_c.py --core core_333.txt --timeout 3600 --rmv 4,16,24

リポジトリのルートに置いて実行してください (`exp/` の中でも動きます)。
"""
from __future__ import annotations
import argparse
import os
import signal
import sys
import time
from typing import List, Optional, Tuple

import sympy as sp


# ------------------------------------------------------- import の解決 ----

def _load():
    """平坦配置とリファクタ後の配置の両方に対応する。"""
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (here, os.path.dirname(here), os.getcwd()):
        if p not in sys.path:
            sys.path.insert(0, p)
    NR = load_core = drop_units = dedup = tau_bound = adapted_basis = None
    for mod in ("rlct.models.nn_rlct", "nn_rlct"):
        try:
            NR = __import__(mod, fromlist=["x"])
            break
        except ImportError:
            continue
    for mod in ("exp.core_bound", "core_bound"):
        try:
            m = __import__(mod, fromlist=["x"])
            load_core, tau_bound = m.load_core, m.tau_bound
            adapted_basis = m.adapted_basis
            break
        except (ImportError, AttributeError):
            continue
    for mod in ("exp.core_resolve", "core_resolve"):
        try:
            m = __import__(mod, fromlist=["x"])
            drop_units, dedup = m.drop_unit_factors, m.dedup_proportional
            break
        except (ImportError, AttributeError):
            continue
    missing = [n for n, v in (("nn_rlct", NR), ("core_bound", load_core),
                              ("core_resolve", drop_units)) if v is None]
    if missing:
        raise SystemExit(f"import できません: {missing}。"
                         " リポジトリのルートで実行してください。")
    return NR, load_core, drop_units, dedup, tau_bound, adapted_basis


class _TO(Exception):
    pass


def _alarm(sec: int):
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(_TO()))
    signal.alarm(max(int(sec), 1))


# ------------------------------------------------------------------ 本体 ----

def run(NR, gens, V, *, label: str, timeout: int, **kw):
    t0 = time.time()
    _alarm(timeout)
    try:
        L = NR.local_rlct_from_ideal(list(gens), list(V), **kw)
        signal.alarm(0)
    except _TO:
        signal.alarm(0)
        print(f"  {label:<34} timeout {timeout}s")
        return None
    except MemoryError:
        signal.alarm(0)
        print(f"  {label:<34} MemoryError ({time.time()-t0:.0f}s)")
        return None
    except Exception as e:                                      # noqa: BLE001
        signal.alarm(0)
        print(f"  {label:<34} {type(e).__name__}: {str(e)[:44]}"
              f" ({time.time()-t0:.0f}s)")
        return None
    r = L.resolution
    nodes = len(r.nodes) if r is not None else 0
    done = len(r.charts) if r is not None else 0
    pruned = getattr(r, "n_pruned", 0) if r is not None else 0
    blow = getattr(r, "n_blowups", 0) if r is not None else 0
    unver = 0
    if r is not None:
        unver = sum(1 for c in r.charts
                    if "unverified" in str(getattr(c, "status", "")))
    print(f"  {label:<34} λ_core={str(L.rlct):>5}  m={L.multiplicity}  "
          f"nodes={nodes:>4} done={done:>3} pruned={pruned:>4} "
          f"blowups={blow:>3}  {time.time()-t0:6.1f}s"
          + (f"  **検証不通過 {unver}**" if unver else ""))
    if r is not None and getattr(r, "warnings", None):
        for w in r.warnings:
            print(f"      警告: {w[:96]}")
    return sp.Rational(L.rlct)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", required=True, help="core_probe --dump の出力")
    ap.add_argument("--timeout", type=int, default=3600,
                    help="1 設定あたりの制限時間 (秒)")
    ap.add_argument("--rmv", default="4,16,24",
                    help="試す recenter_max_vars をカンマ区切りで")
    ap.add_argument("--max-depth", type=int, default=12)
    ap.add_argument("--max-charts", type=int, default=200000)
    ap.add_argument("--skip-prune-off", action="store_true",
                    help="prune=False の比較を省く (重いので)")
    a = ap.parse_args()

    NR, load_core, drop_units, dedup, tau_bound, adapted_basis = _load()
    try:
        import pulp
        if not pulp.listSolvers(onlyAvailable=True):
            pulp.LpProblem = None                               # type: ignore
    except Exception:                                           # noqa: BLE001
        pass

    V, G = load_core(a.core)
    red, _log = drop_units(G, V, verbose=False)
    red = dedup(red, V, verbose=False)
    used = set().union(*[g.free_symbols for g in red])
    RV = [v for v in V if v in used]
    print(f"=== core: {a.core} -> 単元除去後 {len(RV)} 変数 / {len(red)} 生成元 ===")

    # 健全な上界 (解消器を使わない)
    opt, _w, _st = tau_bound(list(red), list(RV))
    tau = (sp.Rational(opt).limit_denominator(10 ** 6) / 2
           if opt is not None else None)
    P, dimL = adapted_basis(list(red), list(RV))
    coords: List[Tuple[str, list, list]] = [("元の座標", red, RV)]
    tau_a = None
    if P is not None and dimL:
        n = len(RV)
        Y = sp.symbols(f"z0:{n}", real=True)
        sub = {RV[i]: sum(P[i, j] * Y[j] for j in range(n)) for i in range(n)}
        ga = [g for g in (sp.expand(g.subs(sub)) for g in red) if g != 0]
        o2, _w2, _s2 = tau_bound(ga, list(Y))
        tau_a = (sp.Rational(o2).limit_denominator(10 ** 6) / 2
                 if o2 is not None else None)
        coords.append((f"L 適合座標 (dim L={dimL})", ga, list(Y)))

    print(f"  健全な上界: τ = {tau}"
          + (f"、τ(L 適合) = {tau_a}" if tau_a is not None else ""))
    best_bound = min([x for x in (tau, tau_a) if x is not None] or [None])
    print(f"  => 解消器を使わずに言えるのは **λ_core <= {best_bound}**")
    print(f"  参照 λ_DLN = 4 と λ_reg = 5/2 から、真値は λ_core = 3/2 のはず\n")

    results = {}
    for cname, gens, Vs in coords:
        print(f"--- {cname} ---")
        for rmv in [int(x) for x in a.rmv.split(",")]:
            lab = f"recenter=True, recenter_max_vars={rmv}"
            results[(cname, rmv)] = run(
                NR, gens, Vs, label=lab, timeout=a.timeout,
                max_depth=a.max_depth, max_charts=a.max_charts,
                recenter=True, recenter_max_vars=rmv)
        if not a.skip_prune_off:
            results[(cname, "noprune")] = run(
                NR, gens, Vs, label="prune=False (参考)", timeout=a.timeout,
                max_depth=a.max_depth, max_charts=a.max_charts, prune=False)
        print()

    print("=== 判定 ===")
    rmvs = [int(x) for x in a.rmv.split(",")]
    gate_effect = []
    for cname, _g, _V in coords:
        got = [(r, results.get((cname, r))) for r in rmvs]
        got = [(r, v) for r, v in got if v is not None]
        if not got:
            print(f"  {cname}: どの設定も完走しませんでした")
            continue
        base = dict(got).get(min(rmvs))
        lo = min(v for _r, v in got)
        line = "、".join(f"rmv={r} -> {v}" for r, v in got)
        print(f"  {cname}: {line}")
        if base is not None and lo < base:
            gate_effect.append((cname, base, lo))
            print(f"    **門を上げると {base} -> {lo} に下がった**")
        elif base is not None and len(got) > 1:
            print(f"    門を上げても下がらなかった")
        elif base is not None:
            print(f"    (比較する設定が 1 つだけなので門の効果は未判定。"
                  f"--rmv 4,16,24 のように複数指定してください)")
        np_ = results.get((cname, "noprune"))
        if np_ is not None:
            print(f"    (参考) prune=False -> {np_}")

    print()
    multi = any(len([1 for r in rmvs if results.get((c, r)) is not None]) > 1
                for c, _g, _V in coords)
    if gate_effect:
        print("  **recenter_max_vars の門が原因だと確定しました。**")
        for cname, base, lo in gate_effect:
            tot = sp.Rational(5, 2) + lo
            print(f"    {cname}: λ_core {base} -> {lo}、λ = 5/2 + {lo} = {tot}"
                  + ("  **参照 4 と一致。欠陥 C 解決**" if tot == 4 else
                     f"  (参照 4 との差 {tot - 4})"))
    elif multi:
        print("  **門を上げても λ_core は下がりませんでした。**")
        print("     -> 残る容疑者は中心選択 (`_min_center` /"
              " `_ilp_min_hitting_set`) か探索戦略そのもの。")
    else:
        print("  門の効果は未判定 (--rmv に複数の値を指定してください)。")

    # 座標依存性そのもの (欠陥 C の症状) は別に報告する
    per_rmv = {}
    for (cname, r), v in results.items():
        if v is not None and r != "noprune":
            per_rmv.setdefault(r, {})[cname] = v
    for r, d in sorted(per_rmv.items()):
        if len(set(d.values())) > 1:
            print(f"\n  rmv={r} で座標による食い違いが残っています: "
                  + "、".join(f"{k} -> {v}" for k, v in d.items()))
            print(f"    λ は線形座標変換で不変なので、小さい方 {min(d.values())}"
                  " が正しい上界です。")
    allv = [v for v in results.values() if v is not None]
    if allv and best_bound is not None and min(allv) > best_bound:
        print(f"\n  どの設定でも健全な上界 {best_bound} に届いていないので、"
              "返り値は依然として誤りです。")
    print("\n  λ = λ_reg + λ_core = 5/2 + λ_core。参照 λ_DLN = 4。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
