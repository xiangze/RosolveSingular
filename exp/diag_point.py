"""点の構成がどの段で落ちるかを数える。推測しない。"""
import itertools, json, sys, time
sys.path.insert(0,'/home/claude/real/RosolveSingular'); sys.path.insert(0,'/home/claude/real/RosolveSingular/exp')
from _common import setup_path, pick_stratum, make_exact_data
setup_path()
import sympy as sp, torch, torch.nn as nn
from rlct.models.torch_rlct import fiber_ideal_from_torch
import rlct.models.nn_rlct as NN
import rlct.core.subvariety_center as SV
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
V=[sp.sympify(g) for g in d['gens']]
BYNAME={str(v): v for v in V}
def _k(name): return BYNAME[name]
ch=Chart(name=d['name'], poly=sp.Poly(sp.expand(sp.sympify(d['f_rest'])), *V),
         k=list(d['k']), h=list(d['h']),
         phi={_k(k): sp.sympify(v) for k,v in d['phi'].items()},
         unit=sp.Integer(1))
cg = SV.center_generators_via_phi(ch)
exc=[v for v,kv,hv in zip(V,ch.k,ch.h) if kv>0 or hv>0]
print(f"変数 {len(V)} 本、例外因子 {len(exc)} 本: {[str(x)[-14:] for x in exc]}", flush=True)
print(f"中心の式 {len(cg)} 本\n", flush=True)
for i,g in enumerate(cg):
    print(f"  h_{i} = {g}", flush=True)
print(f"\nphi の成分 (非零のみ):", flush=True)
for k2,v2 in ch.phi.items():
    if sp.expand(v2)!=0: print(f"   {str(k2)[-16:]} -> {str(sp.expand(v2))[:70]}", flush=True)

print("\n=== (h, v) の組ごとに段を数える ===", flush=True)
cnt={"deg!=1":0,"A に自由変数が無い":0,"A(fixed)=0":0,"solve が空":0,
     "解が有理でない":0,"A(p)=0":0,"中心でない":0,"**成功**":0}
phis=[sp.expand(e) for e in ch.phi.values()]
def is_center(p):
    sub={v:p.get(v,sp.Integer(0)) for v in V}
    for e in list(cg)+phis:
        if sp.expand(sp.sympify(e).subs(sub,simultaneous=True))!=0: return False
    return any(x!=0 for x in sub.values())

shown=0
for h in cg:
    for v in V:
        if v in exc: continue
        P=sp.Poly(h, v)
        if P.degree()!=1: cnt["deg!=1"]+=1; continue
        A=sp.expand(P.coeff_monomial(v))
        Avars=[x for x in V if x in A.free_symbols and x not in exc]
        if not Avars: cnt["A に自由変数が無い"]+=1; continue
        if shown<3:
            print(f"   v={str(v)[-14:]}  A={A}  (A の自由変数 {len(Avars)} 個)", flush=True)
            shown+=1
        done=False
        for signs in itertools.islice(itertools.product((1,-1),repeat=len(Avars)),8):
            fixed={x:sp.Integer(s) for x,s in zip(Avars,signs)}
            fixed.update({x:sp.Integer(0) for x in exc})
            if sp.expand(A.subs(fixed,simultaneous=True))==0: cnt["A(fixed)=0"]+=1; continue
            unknown=[x for x in V if x not in fixed]
            eqs=[e for e in (sp.expand(sp.sympify(g).subs(fixed,simultaneous=True)) for g in cg) if e!=0]
            if not eqs:
                p=dict(fixed)
                if is_center(p): cnt["**成功**"]+=1; done=True; break
                cnt["中心でない"]+=1; continue
            try: sols=sp.solve(eqs, unknown, dict=True, rational=True)
            except Exception: sols=None
            if not sols: cnt["solve が空"]+=1; continue
            for sol in sols[:4]:
                p=dict(fixed); ok=True
                for x in unknown:
                    val=sol.get(x, sp.Integer(0))
                    if not getattr(val,'is_number',False): val=sp.Integer(0)
                    if not val.is_rational: ok=False; break
                    p[x]=sp.Rational(val)
                if not ok: cnt["解が有理でない"]+=1; continue
                if sp.expand(A.subs(p,simultaneous=True))==0: cnt["A(p)=0"]+=1; continue
                if is_center(p): cnt["**成功**"]+=1; done=True; break
                cnt["中心でない"]+=1
            if done: break
        if done: break
    if cnt["**成功**"]: break

print("\n=== 段ごとの件数 ===")
for k2,v2 in cnt.items(): print(f"   {k2:22s} {v2}")
