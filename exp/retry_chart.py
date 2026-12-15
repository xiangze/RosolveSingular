"""止まっていた 1 チャートで真っ直ぐ化を再試行する。"""
import json, sys, time
sys.path.insert(0,'/home/claude/real/RosolveSingular'); sys.path.insert(0,'/home/claude/real/RosolveSingular/exp')
from _common import setup_path, pick_stratum, make_exact_data
setup_path()
import sympy as sp, torch, torch.nn as nn
from rlct.models.torch_rlct import fiber_ideal_from_torch
import rlct.models.nn_rlct as NN
import rlct.core.subvariety_center as SV
from rlct.core.resolve_singularity import Chart
from rlct.core.offorigin_search import find_offorigin_centers_exact, chart_invariant

orb, cod, oI, Ws, ranks = pick_stratum([3,3,3], 1, -1)
X = make_exact_data(3,3,seed=1)
mods=[]
for W in reversed(Ws):
    l=nn.Linear(W.shape[1],W.shape[0],bias=False).double()
    with torch.no_grad(): l.weight.copy_(torch.tensor(W))
    mods.append(l)
m=nn.Sequential(*mods).double()
out=fiber_ideal_from_torch(m, torch.tensor(X,dtype=torch.float64), loss='regression',
                           params=[n for n,_ in m.named_parameters()])
L=NN.local_rlct_from_ideal(out['generators'], out['variables'],
                           symmetry_vectors=out['symmetry_vectors'])
SV.set_generators(L.core_gens, L.core_vars)
print(f"生成元 {len(L.core_gens)} 本を登録", flush=True)

line = open('/home/claude/work/ev2.log.charts.jsonl').readline()
d = json.loads(line)
V=[sp.sympify(g) for g in d['gens']]
BYNAME={str(v): v for v in V}
def _k(name): return BYNAME[name]
f=sp.sympify(d['f_rest'])
phi={_k(k): sp.sympify(v) for k,v in d['phi'].items()}
pt={_k(k): sp.sympify(v) for k,v in d['point'].items()}
ch=Chart(name=d['name'], poly=sp.Poly(sp.expand(f), *V), k=list(d['k']),
         h=list(d['h']), phi=phi, unit=sp.Integer(1))
print(f"チャート {d['name']}", flush=True)
cg = SV.center_generators_via_phi(ch)
print(f"中心の式 {len(cg)} 本 (各 "
      f"{[len(sp.Poly(sp.expand(g),*V).monoms()) for g in cg]} 項)", flush=True)

print("\n=== 点を構成する ===", flush=True)
t0=time.time()
got = SV.find_straighten_point(ch, cg, verbose=True)
print(f"[{time.time()-t0:.1f}s] -> {'構成できた' if got else '**できなかった**'}", flush=True)
if got:
    p, h, v = got
    nz = {k2:v2 for k2,v2 in p.items() if v2!=0}
    print(f"   点の非零成分 {len(nz)} 個: {[(str(k2)[-14:], v2) for k2,v2 in nz.items()]}", flush=True)
    print(f"   真っ直ぐにする変数: {v}", flush=True)

print("\n=== try_straighten 全体 ===", flush=True)
t0=time.time()
kid = SV.try_straighten(ch, pt, d['name']+'z', verbose=True)
print(f"[{time.time()-t0:.1f}s] -> {'**OK**' if kid is not None else 'None'}", flush=True)
if kid is not None:
    P=sp.Poly(sp.expand(kid.f_rest()), *kid.gens)
    print(f"   変換後の f_rest: {len(P.monoms())} 項 次数 {P.total_degree()}", flush=True)
    print(f"   k={kid.k}\n   h={kid.h}", flush=True)
    s2 = find_offorigin_centers_exact(kid)
    print(f"   変換後の中心の点 {len(s2.points)} 個  不変量 {chart_invariant(kid, s2.points)}", flush=True)
    from rlct.core.resolve_singularity import hull_center_indices
    hc = hull_center_indices(kid, s2.points) if s2.points else None
    print(f"   hull_center_indices -> {('J='+str(len(hc))) if hc else None}", flush=True)
