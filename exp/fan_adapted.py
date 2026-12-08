"""L 適合座標に直してから扇の細分をかける。

障害が線形代数的な退化 (2 次部分の共通核 L) のとき、トーリック細分は
原理的に届かない (gens=[a+b] と同じ構図)。線形変換を先に当てる順序を試す。
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import setup_path, pick_stratum, make_exact_data
setup_path()
import numpy as np, sympy as sp, torch, torch.nn as nn
from rlct.models.torch_rlct import fiber_ideal_from_torch
import rlct.models.nn_rlct as NN
from rlct.closers.newton_fan import subdivide_and_certify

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
P(f"core: {len(G)} 生成元、{len(V)} 変数、真値 lambda_core = {L.lam_core}")

B, dimL = NN._adapted_basis(G, V)
P(f"2 次部分の共通核 dim L = {dimL}"
  + ("" if B is None else f"、適合基底 {B.shape}"))
if B is None:
    P("適合基底が作れません。終了。")
    raise SystemExit(0)
Z = sp.symbols(f"z0:{len(V)}", real=True)
sub = {V[i]: sum(B[i, j] * Z[j] for j in range(len(V))) for i in range(len(V))}
G2 = [sp.expand(sp.sympify(g).subs(sub, simultaneous=True)) for g in G]
P(f"適合座標での項数: {[len(sp.Add.make_args(g)) for g in G2]}")

for tag, gens, vs in (("元の座標", G, V), ("L 適合座標", G2, list(Z))):
    for md, mc in ((3, 24), (5, 48)):
        t0 = time.time()
        r = subdivide_and_certify(gens, vs, max_depth=md, max_cones=mc,
                                  max_terms=400000)
        ok = sum(1 for c in r.charts if c.resolved)
        st = sum(1 for c in r.charts if c.strict)
        P(f"  {tag:10s} depth={md} cones={mc}: tau={r.tau} "
          f"チャート {len(r.charts)} / 解消 {ok} / 厳密 {st}"
          f"  status={r.status} upper={r.upper}  ({time.time()-t0:.1f}s)")
