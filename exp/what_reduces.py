"""変換後の 920 項の式に対して**何が縮約できるか**を測る。推測しない。

候補:
  (a) 現れない変数を落とす          -> 局所問題の変数が減る
  (b) 真の因子分解                  -> 単元でない因子に分かれるか
  (c) 真っ直ぐ化後の生成元の大きさ    -> 920 項が「正しい大きさ」かの確認
  (d) 単項式の gcd / 単元因子        -> 既に実装済 (効かなかった)
"""
import json, sys, time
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
ch=Chart(name=d['name'], poly=sp.Poly(sp.expand(sp.sympify(d['f_rest'])),*V),
         k=list(d['k']), h=list(d['h']),
         phi={BYNAME[k]: sp.sympify(v) for k,v in d['phi'].items()},
         unit=sp.Integer(1))
pt={BYNAME[k]: sp.sympify(v) for k,v in d['point'].items()}
kid = SV.try_straighten(ch, pt, d['name']+'z')
if kid is None:
    print("真っ直ぐ化に失敗"); sys.exit(1)
f = sp.expand(kid.f_rest()); KV=list(kid.gens)
P = sp.Poly(f, *KV)
print(f"変換後: {len(P.monoms())} 項 次数 {P.total_degree()} 変数 {len(KV)}", flush=True)

print("\n(a) 現れない変数", flush=True)
used = [v for v in KV if v in f.free_symbols]
absent = [v for v in KV if v not in f.free_symbols]
print(f"   現れる {len(used)} / {len(KV)}  現れない {len(absent)}: "
      f"{[str(x)[-14:] for x in absent]}", flush=True)
print(f"   k, h が非零の変数: "
      f"{[(str(v)[-14:], k2, h2) for v,k2,h2 in zip(KV,kid.k,kid.h) if k2 or h2]}", flush=True)

print("\n(c) 真っ直ぐ化後の生成元の大きさ", flush=True)
cg = SV.center_generators_via_phi(kid)
if cg:
    for i,g in enumerate(cg):
        try:
            Q=sp.Poly(sp.expand(g), *KV)
            print(f"   g_{i}: {len(Q.monoms())} 項 次数 {Q.total_degree()}", flush=True)
        except Exception as e:
            print(f"   g_{i}: 多項式でない ({type(e).__name__})", flush=True)
    tot = sum(len(sp.Poly(sp.expand(g),*KV).monoms())**2 for g in cg
              if sp.expand(g).is_polynomial(*KV))
    print(f"   Σ(項数²) の上限目安 = {tot}  (実際 {len(P.monoms())} 項)", flush=True)

print("\n(b) 因子分解を試す", flush=True)
t0=time.time()
try:
    fac = sp.factor(f)
    dt=time.time()-t0
    if fac.is_Mul:
        parts=[(b,e) for b,e in fac.as_powers_dict().items()]
        print(f"   {len(parts)} 因子  [{dt:.1f}s]", flush=True)
        for b,e in parts:
            try:
                Q=sp.Poly(sp.expand(b),*KV)
                at0=sp.expand(sp.sympify(b).subs({v:0 for v in KV},simultaneous=True))
                print(f"      指数 {e}: {len(Q.monoms())} 項 次数 "
                      f"{Q.total_degree()}  原点での値 {at0}", flush=True)
            except Exception:
                print(f"      指数 {e}: {str(b)[:50]}", flush=True)
    else:
        print(f"   既約 (分解しない)  [{dt:.1f}s]", flush=True)
except Exception as e:
    print(f"   例外 {type(e).__name__}  [{time.time()-t0:.1f}s]", flush=True)
