"""実コア (12 変数, 4 生成元) で L2 を測る。lct_max_vars の門を外す。"""
import os, sys, time, itertools
sys.path.insert(0, "/home/claude/real/RosolveSingular/exp")
from _common import setup_path, pick_stratum, make_exact_data
setup_path()
import numpy as np, sympy as sp, torch, torch.nn as nn
from rlct.models.torch_rlct import fiber_ideal_from_torch
import rlct.models.nn_rlct as NN
from rlct.closers.lc_filter import _singular_lct, lct_ideal_lower, lc_bounds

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
print(f"core: {len(G)} 生成元、{len(V)} 変数、"
      f"項数 {[len(sp.Add.make_args(sp.expand(g))) for g in G]}")
print(f"真値 (三経路一致): lambda_core = {L.lam_core}\n")

print("=== L3: lct_C(f), f = sum g^2 (12 変数) ===")
f = sp.expand(sum(sp.expand(g)**2 for g in G))
print(f"  f は {len(sp.Add.make_args(f))} 項、次数 {sp.Poly(f,*V).total_degree()}")
t0=time.time(); v=_singular_lct(f, V, timeout=600); el=time.time()-t0
print(f"  lct_C(f) = {v}  -> L3 の下界 lambda >= {v}   ({el:.1f}s)\n")

print("=== L2: lambda >= k * lct_C(h_1...h_k) / 2 ===")
for k in (1, 2, 3, 4):
    best, bestwit = None, None
    t0 = time.time()
    for combo in itertools.combinations(range(len(G)), k):
        prod = sp.expand(sp.prod([sp.expand(G[i]) for i in combo]))
        v = _singular_lct(prod, V, timeout=300)
        if v is None:
            continue
        bound = sp.Rational(k) * sp.Rational(v) / 2
        if best is None or bound > best:
            best, bestwit = bound, (combo, v,
                                    len(sp.Add.make_args(prod)),
                                    sp.Poly(prod,*V).total_degree())
    el = time.time() - t0
    if best is None:
        print(f"  k={k}: 全て timeout/失敗   ({el:.1f}s)")
    else:
        combo, v, nt, dg = bestwit
        print(f"  k={k}: lct_C = {v} (生成元 {combo}, {nt} 項, 次数 {dg})"
              f"  -> **lambda >= {best}**   ({el:.1f}s)", flush=True)
