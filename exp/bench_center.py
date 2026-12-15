"""中心判定の費用を「f_rest + 勾配」と「生成元」で比べる。"""
import json, sys, time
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
d = json.loads(open('/home/claude/work/ev2.log.charts.jsonl').readline())
V=[sp.sympify(g) for g in d['gens']]; BY={str(v):v for v in V}
ch=Chart(name=d['name'], poly=sp.Poly(sp.expand(sp.sympify(d['f_rest'])),*V),
         k=list(d['k']), h=list(d['h']),
         phi={BY[k]: sp.sympify(v) for k,v in d['phi'].items()}, unit=sp.Integer(1))
pt={BY[k]: sp.sympify(v) for k,v in d['point'].items()}

for label, chart in (("もとのチャート (80 項)", ch),):
    for mode in ("f_rest + 勾配", "生成元"):
        old = OS.install_generator_hook(SV.center_generators_via_phi
                                        if mode == "生成元" else None)
        t0=time.time()
        r = OS.find_offorigin_centers_exact(chart)
        dt=time.time()-t0
        OS.install_generator_hook(old)
        print(f"{label} / {mode:14s}: {dt:7.2f}s  候補 {r.n_candidates:>3} "
              f"中心 {r.n_verified}  棄却 {dict(r.rejected)}", flush=True)

# 真っ直ぐ化した 920 項のチャートでも比べる
OS.install_generator_hook(SV.center_generators_via_phi)
kid = SV.try_straighten(ch, pt, d['name']+'z')
if kid is not None:
    P=sp.Poly(sp.expand(kid.f_rest()), *kid.gens)
    lab = f"変換後のチャート ({len(P.monoms())} 項)"
    for mode in ("f_rest + 勾配", "生成元"):
        old = OS.install_generator_hook(SV.center_generators_via_phi
                                        if mode == "生成元" else None)
        t0=time.time()
        r = OS.find_offorigin_centers_exact(kid)
        dt=time.time()-t0
        OS.install_generator_hook(old)
        print(f"{lab} / {mode:14s}: {dt:7.2f}s  候補 {r.n_candidates:>3} "
              f"中心 {r.n_verified}  棄却 {dict(r.rejected)}", flush=True)
