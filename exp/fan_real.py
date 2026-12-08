"""実コア (12 変数) にトーリック扇の細分を当てる。"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import setup_path, pick_stratum, make_exact_data
setup_path()
import numpy as np, sympy as sp, torch, torch.nn as nn
from rlct.models.torch_rlct import fiber_ideal_from_torch
import rlct.models.nn_rlct as NN
from rlct.closers.newton_fan import lambda_via_fan, subdivide_and_certify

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
print(f"core: {len(G)} 生成元、{len(V)} 変数、真値 lambda_core = {L.lam_core}",
      flush=True)
for md, mc in ((3, 24), (5, 64)):
    t0 = time.time()
    r = subdivide_and_certify(G, V, max_depth=md, max_cones=mc,
                              max_terms=400000)
    print(f"\n--- max_depth={md}, max_cones={mc}  ({time.time()-t0:.1f}s) ---",
          flush=True)
    print(r.report(), flush=True)
