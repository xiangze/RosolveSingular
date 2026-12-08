"""実コア (12 変数, 4 生成元) で L2/L3 を測る。結果は逐次 flush する。

L3: lambda >= lct_C(f),  f = sum g^2        (lct_C <= 1 なので構造的に弱い)
L2: lambda >= k * lct_C(h_1...h_k) / 2      (係数 k で 1 を超えられる)
"""
import os, sys, time, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import setup_path, pick_stratum, make_exact_data
setup_path()
import numpy as np, sympy as sp, torch, torch.nn as nn
from rlct.models.torch_rlct import fiber_ideal_from_torch
import rlct.models.nn_rlct as NN
from rlct.closers.lc_filter import _singular_lct

TO = int(sys.argv[1]) if len(sys.argv) > 1 else 90
KS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 2]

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
P = lambda *a: print(*a, flush=True)
P(f"core: {len(G)} 生成元、{len(V)} 変数、"
  f"項数 {[len(sp.Add.make_args(sp.expand(g))) for g in G]}")
P(f"真値 (三経路一致): lambda_core = {L.lam_core}   (1 回あたり {TO}s まで)\n")

P("=== L3: lct_C(f), f = sum g^2 ===")
f = sp.expand(sum(sp.expand(g)**2 for g in G))
P(f"  f は {len(sp.Add.make_args(f))} 項、次数 {sp.Poly(f,*V).total_degree()}")
t0 = time.time(); v = _singular_lct(f, V, timeout=TO); el = time.time()-t0
P(f"  lct_C(f) = {v}  -> L3: lambda >= {v}   ({el:.1f}s)\n")

P("=== L2: lambda >= k * lct_C(h_1...h_k) / 2 ===")
for k in KS:
    best, bestwit = None, None
    for combo in itertools.combinations(range(len(G)), k):
        prod = sp.expand(sp.prod([sp.expand(G[i]) for i in combo]))
        nt, dg = len(sp.Add.make_args(prod)), sp.Poly(prod, *V).total_degree()
        t0 = time.time(); v = _singular_lct(prod, V, timeout=TO)
        el = time.time() - t0
        if v is None:
            P(f"  k={k} {combo}: timeout/失敗 ({nt} 項, 次数 {dg})  {el:.1f}s")
            continue
        bound = sp.Rational(k) * sp.Rational(v) / 2
        P(f"  k={k} {combo}: lct_C = {v} ({nt} 項, 次数 {dg})"
          f"  -> lambda >= {bound}   {el:.1f}s")
        if best is None or bound > best:
            best, bestwit = bound, combo
    if best is not None:
        P(f"  **k={k} の最良: lambda >= {best}  (生成元 {bestwit})**\n")
