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
P(f"真値 (三経路一致): lambda_core = {L.lam_core}\n")

for tag, rc, rmv in (("recenter 無し (基準)", False, 4),
                     ("recenter 有り + 数値探索", True, 16)):
    if rc:
        orig = install(starts=STARTS, seed=0, verbose=True)
    t0 = time.time()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(_TO()))
    signal.alarm(TO)
    try:
        r = RS.resolve_singularities(K, V, recenter=rc, recenter_max_vars=rmv)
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
    # 残っている中心が本当に無いかを全節点で確認する
    complete, tot_cand, tot_ver = True, 0, 0
    for nd in r.nodes.values():
        if not getattr(nd, "resolved", False):
            continue
        s = find_offorigin_centers(nd, starts=40, seed=1)
        tot_cand += s.n_candidates
        tot_ver += s.n_verified
        if not s.verified_complete:
            complete = False
    P(f"  解消済み節点の再検査: 候補 {tot_cand}、検証済み {tot_ver}、"
      f"「無い」と言える: {complete}")
    rep = exactness_report(r, center_search_complete=(complete and tot_ver == 0))
    P(rep.report())
    P("")
    if rc:
        restore(orig)
