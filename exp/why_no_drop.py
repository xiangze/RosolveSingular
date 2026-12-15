"""単元が落とせない理由と、生成元が多項式にならない理由を測る。"""
import json, sys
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
V=[sp.sympify(g) for g in d['gens']]; BY={str(v):v for v in V}
ch=Chart(name=d['name'], poly=sp.Poly(sp.expand(sp.sympify(d['f_rest'])),*V),
         k=list(d['k']), h=list(d['h']),
         phi={BY[k]: sp.sympify(v) for k,v in d['phi'].items()}, unit=sp.Integer(1))
pt={BY[k]: sp.sympify(v) for k,v in d['point'].items()}
kid = SV.try_straighten(ch, pt, d['name']+'z')
KV=list(kid.gens); f=sp.expand(kid.f_rest())

print("=== 単元因子をファイバー上で見る ===")
FZ = SV.fiber_zero_subs(kid)
print(f"phi = 0 が強制する 0: {len(FZ)} 変数 {[str(x)[-14:] for x in FZ]}")
fac = sp.factor(f)
for b,e in fac.as_powers_dict().items():
    if b.is_number: continue
    at0 = sp.expand(sp.sympify(b).subs({v:0 for v in KV},simultaneous=True))
    onf = sp.expand(sp.sympify(b).subs(FZ,simultaneous=True)) if FZ else sp.expand(b)
    print(f"  指数 {e}: 原点で {at0}、ファイバー上は "
          f"{'定数 '+str(onf) if onf.is_number else str(len(sp.Poly(onf,*KV).monoms()))+' 項 (定数でない)'}")
    if not onf.is_number:
        print(f"      ファイバー上の式: {str(onf)[:100]}")
        # ファイバー上で実零点を持つか (有理点を少し試す)
        import itertools
        fv=[v for v in KV if v in onf.free_symbols]
        print(f"      ファイバー上で残る変数 {len(fv)} 個")
        hit=None
        for vals in itertools.islice(itertools.product((0,1,-1,2,-2), repeat=min(len(fv),4)), 400):
            sub=dict(zip(fv[:4], [sp.Integer(x) for x in vals]))
            if sp.expand(onf.subs(sub,simultaneous=True))==0: hit=sub; break
        print(f"      実零点の例: {hit if hit else '見つからず (400 点中)'}")

print("\n=== 生成元が多項式にならない理由 ===")
gens, _V = SV._ROOT_GENS
for i,g in enumerate(gens):
    e = sp.sympify(g).subs(dict(kid.phi), simultaneous=True)
    num, den = sp.fraction(sp.cancel(sp.together(e)))
    print(f"  g_{i}: 分母 = {str(sp.factor(den))[:70]}")
    try:
        sp.Poly(sp.expand(num), *KV); print(f"      分子は多項式 ({len(sp.Poly(sp.expand(num),*KV).monoms())} 項)")
    except Exception as ex:
        print(f"      分子も多項式でない: {type(ex).__name__}")
