"""実コア (12 変数) で原点以外の中心の付け替えを走らせ、厳密性を判定する。

    python exp/recenter_real.py [timeout秒] [starts]

目的は**値を下げること**ではない。lambda_core = 2 は真値だと三経路で
一致している (解消器・層の公式・tau)。必要なのは**2 が厳密であることの証明**で、
原点以外に中心が残っていなければ解消は完備で、解消器の値は等号になる。
"""
import os, signal, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import setup_path, pick_stratum, make_exact_data
setup_path()
import numpy as np, sympy as sp, torch, torch.nn as nn
from rlct.models.torch_rlct import fiber_ideal_from_torch
import rlct.models.nn_rlct as NN
import rlct.core.resolve_singularity as RS
from rlct.core.offorigin_search import (install, restore, exactness_report,
                                        find_offorigin_centers)

TO = int(sys.argv[1]) if len(sys.argv) > 1 else 900
STARTS = int(sys.argv[2]) if len(sys.argv) > 2 else 120
MAXD = int(sys.argv[3]) if len(sys.argv) > 3 else 24
P = lambda *a: print(*a, flush=True)


class _TO(Exception):
    pass


orb, cod, oI, Ws, ranks = pick_stratum([3, 3, 3], 1, -1)
X = make_exact_data(3, 3, seed=1)
mods = []
for W in reversed(Ws):
    l = nn.Linear(W.shape[1], W.shape[0], bias=False).double()
    with torch.no_grad(): l.weight.copy_(torch.tensor(W))
    mods.append(l)
m = nn.Sequential(*mods).double()
out = fiber_ideal_from_torch(m, torch.tensor(X, dtype=torch.float64),
                             loss="regression",
                             params=[n for n, _ in m.named_parameters()])
L = NN.local_rlct_from_ideal(out["generators"], out["variables"],
                             symmetry_vectors=out["symmetry_vectors"])
G, V = list(L.core_gens), list(L.core_vars)
K = sp.expand(sum(sp.expand(g) ** 2 for g in G))
P(f"core: {len(G)} 生成元、{len(V)} 変数、K は {len(sp.Add.make_args(K))} 項")
P(f"三経路の上界が一致する値 (真値とは限らない): lambda_core = {L.lam_core}\n")

for tag, rc, rmv in (("recenter 無し (基準)", False, 4),
                     ("recenter 有り + 数値探索", True, 16)):
    if rc:
        orig = install(starts=STARTS, seed=0, verbose=False, max_points=2,
                       max_recenter_depth=3,
                       require_blowup_after_recenter=True,
                       check_invariant=True)
    t0 = time.time()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(_TO()))
    signal.alarm(TO)
    try:
        r = RS.resolve_singularities(K, V, recenter=rc, recenter_max_vars=rmv,
                                     max_depth=MAXD)
        signal.alarm(0)
    except _TO:
        signal.alarm(0)
        P(f"=== {tag}: {TO} 秒でタイムアウト ===\n")
        if rc:
            st = RS._offorigin_centers.stats
            P(f"  探索の呼び出し {st['calls']} 回、数値 {st['numeric']} 回、"
              f"見つかった点 {st['found']} 個")
            restore(orig)
        continue
    except RS.ResolutionFailure as e:
        signal.alarm(0)
        P(f"=== {tag}: ResolutionFailure ({time.time()-t0:.1f}s) ===")
        # 分枝限定の途中結果を取り出す。bound は到達した上界、lower は
        # 未解消 chart の健全な下界。両者が挟めば値の範囲が分かる。
        P(f"  到達した上界 bound = {e.bound}、未解消 chart の下界 lower = {e.lower}")
        P(f"  未解消 chart: {str(getattr(e, 'chart', None))[:60]}")
        nrec = sum(1 for nd in (e.nodes or {}).values()
                   for st in nd.steps if st.kind == "recenter")
        P(f"  節点 {len(e.nodes or {})}、recenter 手数 {nrec}")
        if rc:
            st = RS._offorigin_centers.stats
            P(f"  探索: 呼び出し {st['calls']} 回、見つかった点 {st['found']} 個")
            P(f"  付け替え単独を禁止して弾いた: "
              f"{st['blocked_bare_recenter']} 回、"
              f"不変量が減らず打ち切り: {st['capped']} 回")
            for _nm, _pv, _nw in st["invariant_violations"][:4]:
                P(f"    不変量が減らない: {_nm}  {_pv} -> {_nw}")
            restore(orig)
        P("")
        continue
    except Exception as e:
        signal.alarm(0)
        P(f"=== {tag}: {type(e).__name__}: {str(e)[:100]} ===\n")
        if rc:
            restore(orig)
        continue
    el = time.time() - t0
    nrec = sum(1 for nd in r.nodes.values() for s in nd.steps
               if s.kind == "recenter")
    P(f"=== {tag}  ({el:.1f}s) ===")
    P(f"  lambda = {r.rlct}  m = {r.multiplicity}  節点 {len(r.nodes)}"
      f"  recenter 手数 {nrec}")
    if rc:
        st = RS._offorigin_centers.stats
        P(f"  探索: 呼び出し {st['calls']} 回 (記号 {st['symbolic']} / "
          f"数値 {st['numeric']})、見つかった点 {st['found']} 個")
    for w in (r.warnings or [])[:4]:
        P(f"  警告: {w[:110]}")
    # 中心探索の完全性は解消の**途中で**積算してある (追加費用ゼロ)。
    # 後から全節点を再検査すると 101 節点 x starts=40 で予算を使い切る (実測)。
    if rc:
        st = RS._offorigin_centers.stats
        complete = bool(st["all_complete"]) and st["found"] == 0
        P(f"  中心探索の完全性: all_complete={st['all_complete']}、"
          f"見つかった点 {st['found']} 個 -> 「中心は無い」と言える: {complete}")
        for nm, why in st["incomplete_charts"]:
            P(f"    未完了: {nm}: {why}")
    else:
        complete = None
    rep = exactness_report(r, center_search_complete=complete)
    P(rep.report())
    P("")
    if rc:
        restore(orig)
