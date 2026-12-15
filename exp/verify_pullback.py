"""`center_generators_via_phi` が本当に f_rest の零点集合を与えるかを検算する。

**これを先に確かめるべきだった。** 格子走査が中心と認めた点 p で
    f_rest(p) = 0   と   Σ_j (g_j∘φ)²(p) = 0
が一致するかを厳密に比べる。食い違えば引き戻しの前提が誤っている。
"""
import json, sys
sys.path.insert(0,'/home/claude/real/RosolveSingular'); sys.path.insert(0,'/home/claude/real/RosolveSingular/exp')
from _common import setup_path, pick_stratum, make_exact_data
setup_path()
import sympy as sp, torch, torch.nn as nn
from rlct.models.torch_rlct import fiber_ideal_from_torch
import rlct.models.nn_rlct as NN
import rlct.core.subvariety_center as SV
from rlct.core.resolve_singularity import Chart
from rlct.core.offorigin_search import find_offorigin_centers_exact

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
G=[sp.expand(g) for g in L.core_gens]; CV=list(L.core_vars)
SV.set_generators(G, CV)

d = json.loads(open('/home/claude/work/ev2.log.charts.jsonl').readline())
V=[sp.sympify(g) for g in d['gens']]
BYNAME={str(v): v for v in V}
def _k(name): return BYNAME[name]
fr=sp.expand(sp.sympify(d['f_rest']))
phi={_k(k): sp.sympify(v) for k,v in d['phi'].items()}
ch=Chart(name=d['name'], poly=sp.Poly(fr,*V), k=list(d['k']), h=list(d['h']),
         phi=phi, unit=sp.Integer(1))
pt={_k(k): sp.sympify(v) for k,v in d['point'].items()}
print("チャート", d['name'])
print("格子走査の点:", {str(k)[-16:]: v for k,v in pt.items() if v!=0})

sub={v: pt.get(v, sp.Integer(0)) for v in V}
print("\n--- 点での値 ---")
print("  f_rest(p)      =", sp.expand(fr.subs(sub, simultaneous=True)))
print("  grad f_rest(p) =", [sp.expand(sp.diff(fr,v).subs(sub,simultaneous=True)) for v in V][:6], "...")
print("  phi(p)         =", {str(k)[-16:]: sp.expand(e.subs(sub,simultaneous=True))
                             for k,e in phi.items() if sp.expand(e.subs(sub,simultaneous=True))!=0} or "すべて 0")

cg=SV.center_generators_via_phi(ch)
print("\n--- 引き戻した生成元の点での値 ---")
vals=[sp.expand(sp.sympify(g).subs(sub,simultaneous=True)) for g in cg]
print("  (g_j∘φ)(p) =", vals)
print("  Σ(g_j∘φ)²(p) =", sp.expand(sum(v**2 for v in vals)))

# K = Σ g² を phi で引き戻したものと f_rest・単項式の関係を厳密に確かめる
K=sp.expand(sum(g**2 for g in G))
Kphi=sp.expand(K.subs(dict(ch.phi), simultaneous=True))
print("\n--- 恒等式の検算 ---")
print("  K∘φ の項数:", len(sp.Poly(Kphi,*V).monoms()) if Kphi!=0 else 0)
q=sp.cancel(sp.together(Kphi/fr)) if fr!=0 else None
print("  (K∘φ)/f_rest =", str(sp.factor(q))[:110] if q is not None else None)
print("  それは単項式か:", (q is not None and len(sp.Poly(sp.expand(q),*V).monoms())==1)
      if q is not None and sp.expand(q).is_polynomial(*V) else "いいえ(多項式でない)")
