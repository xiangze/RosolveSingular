"""実コアで L6 (錐ごとの SOS) と線形変換つきの版を測る。§6 の本命。"""
import sys, time
sys.path.insert(0,'/home/claude/real/RosolveSingular'); sys.path.insert(0,'/home/claude/real/RosolveSingular/exp')
from _common import setup_path, pick_stratum, make_exact_data
setup_path()
import sympy as sp, torch, torch.nn as nn
from rlct.models.torch_rlct import fiber_ideal_from_torch
import rlct.models.nn_rlct as NN
from rlct.closers.newton_fan import cone_sos_lower, cone_sos_lower_linear

orb, cod, oI, Ws, ranks = pick_stratum([3,3,3], 1, -1)
X = make_exact_data(3, 3, seed=1)
mods=[]
for W in reversed(Ws):
    l = nn.Linear(W.shape[1], W.shape[0], bias=False).double()
    with torch.no_grad(): l.weight.copy_(torch.tensor(W))
    mods.append(l)
m = nn.Sequential(*mods).double()
out = fiber_ideal_from_torch(m, torch.tensor(X,dtype=torch.float64), loss="regression",
                            params=[n for n,_ in m.named_parameters()])
L = NN.local_rlct_from_ideal(out["generators"], out["variables"],
                             symmetry_vectors=out["symmetry_vectors"])
G=[sp.expand(g) for g in L.core_gens]; V=list(L.core_vars)
print(f"core: {len(G)} 生成元、{len(V)} 変数、lambda_reg = {L.lam_regular}, "
      f"lambda_core (上界) = {L.lam_core}", flush=True)

print("\nA. 恒等座標、深さごと", flush=True)
for d in (0, 1, 2):
    t0=time.time()
    r = cone_sos_lower(G, V, max_depth=d, max_cones=16)
    print(f"   深さ {d}: 錐 {r.n_cones:>2} / 成立 {r.n_ok:>2} -> 下界 {r.lower}"
          f"  [{time.time()-t0:.1f}s]", flush=True)
    for ct in r.certs[:3]:
        print(f"      lam_Q={ct.lam_Q} {ct.reason[:72]}", flush=True)

print("\nB. 線形変換を振る (恒等 / L 適合 / 乱数 4 個)", flush=True)
t0=time.time()
lo, tag, rows = cone_sos_lower_linear(G, V, depths=(0,1), n_random=4, seed=1,
                                      max_cones=16, verbose=True)
print(f"\n   最良 {lo} [{tag}]  [{time.time()-t0:.1f}s]", flush=True)
print(f"\n=> lambda_core >= {lo if lo is not None else '(出ず)'}", flush=True)
if lo is not None:
    print(f"   lambda >= {L.lam_regular + sp.Rational(lo)} "
          f"(現状の L5 は 1/2 -> lambda >= 3、上界 {L.lam_regular+L.lam_core})", flush=True)
