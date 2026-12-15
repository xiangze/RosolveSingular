"""生成元モードが見つけた 4 点が**本物の中心か**を厳密に検算する。

条件: 変換後のチャートで f_rest(p) = 0、∇f_rest(p) = 0、phi(p) = 0、p != 0。
"""
import json, sys
sys.path.insert(0,'/home/claude/real/RosolveSingular'); sys.path.insert(0,'/home/claude/real/RosolveSingular/exp')
from _common import setup_path, pick_stratum, make_exact_data
setup_path()
import sympy as sp, torch, torch.nn as nn
from rlct.models.torch_rlct import fiber_ideal_from_torch
import rlct.models.nn_rlct as NN
import rlct.core.subvariety_center as SV
import rlct.core.offorigin_search as OS
from rlct.core.resolve_singularity import Chart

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
OS.install_generator_hook(SV.center_generators_via_phi)
d = json.loads(open('/home/claude/work/ev2.log.charts.jsonl').readline())
V=[sp.sympify(g) for g in d['gens']]; BY={str(v):v for v in V}
ch=Chart(name=d['name'], poly=sp.Poly(sp.expand(sp.sympify(d['f_rest'])),*V),
         k=list(d['k']), h=list(d['h']),
         phi={BY[k]: sp.sympify(v) for k,v in d['phi'].items()}, unit=sp.Integer(1))
pt={BY[k]: sp.sympify(v) for k,v in d['point'].items()}
kid = SV.try_straighten(ch, pt, d['name']+'z')
KV=list(kid.gens); f=sp.expand(kid.f_rest())
print(f"変換後: {len(sp.Poly(f,*KV).monoms())} 項 次数 {sp.Poly(f,*KV).total_degree()}")

r = OS.find_offorigin_centers_exact(kid)
print(f"生成元モードの中心 {r.n_verified} 個\n")
for i,p in enumerate(r.points):
    sub={v: p.get(v, sp.Integer(0)) for v in KV}
    nz={str(k)[-16:]: v for k,v in sub.items() if v!=0}
    fv = sp.expand(f.subs(sub, simultaneous=True))
    gv = [sp.expand(sp.diff(f,v).subs(sub,simultaneous=True)) for v in KV]
    pv = {str(k)[-16:]: sp.expand(sp.sympify(e).subs(sub,simultaneous=True))
          for k,e in kid.phi.items()}
    pv_bad = {k2:v2 for k2,v2 in pv.items() if v2!=0}
    ok = (fv==0 and all(x==0 for x in gv) and not pv_bad and nz)
    print(f"[{i+1}] 非零成分 {nz}")
    print(f"    f_rest(p) = {fv}   ∇f_rest(p) = {'すべて 0' if all(x==0 for x in gv) else '非零あり'}")
    print(f"    phi(p) = {'すべて 0' if not pv_bad else pv_bad}")
    print(f"    => {'**本物の中心**' if ok else '**中心でない (取りこぼしではなく誤検出)**'}")
