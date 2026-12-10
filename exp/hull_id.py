"""中心軌跡のアフィン包を**厳密に**特定する。

不変量が `(2, 1, k)` だったことは「アフィン包の次元が 1」= 標本点が
**同一直線上**を意味する。双曲線なら 2 になる。したがって軌跡は(少なくとも
標本の範囲では)**直線**である可能性が高い。もしそうなら要るのは一般の曲線
ではなく**アフィン直線中心**で、既存の `hull_center_indices` が `None` を
返すのは「座標部分空間でない」ためだけになる。

各チャートについて厳密に判定する:
  1. アフィン包の次元と、その基点・方向ベクトル
  2. `f_rest` が包の上で**恒等的に 0** か (点だけでなく包全体で)
  3. `grad f_rest` が包の上で恒等的に 0 か (中心の条件)
  4. `phi` が包の上で恒等的に 0 か (もとの原点に写る条件)
  5. 座標部分空間からのずれ: 固定値が非零か / 方向が軸に平行か
"""
import sys
import time

sys.path.insert(0, '/home/claude/real/RosolveSingular')
sys.path.insert(0, '/home/claude/real/RosolveSingular/exp')
from _common import setup_path, pick_stratum, make_exact_data        # noqa: E402

setup_path()
import sympy as sp                                                   # noqa: E402
import torch                                                         # noqa: E402
import torch.nn as nn                                                # noqa: E402
from rlct.models.torch_rlct import fiber_ideal_from_torch            # noqa: E402
import rlct.models.nn_rlct as NN                                     # noqa: E402
from rlct.core.resolve_singularity import (                          # noqa: E402
    resolve_singularities, ResolutionFailure, hull_center_indices)
from rlct.core.offorigin_search import (                             # noqa: E402
    find_offorigin_centers_exact, center_locus)

orb, cod, oI, Ws, ranks = pick_stratum([3, 3, 3], 1, -1)
X = make_exact_data(3, 3, seed=1)
mods = []
for W in reversed(Ws):
    lin = nn.Linear(W.shape[1], W.shape[0], bias=False).double()
    with torch.no_grad():
        lin.weight.copy_(torch.tensor(W))
    mods.append(lin)
m = nn.Sequential(*mods).double()
out = fiber_ideal_from_torch(m, torch.tensor(X, dtype=torch.float64),
                             loss="regression",
                             params=[n for n, _ in m.named_parameters()])
L = NN.local_rlct_from_ideal(out["generators"], out["variables"],
                             symmetry_vectors=out["symmetry_vectors"])
K = sp.expand(sum(sp.expand(g) ** 2 for g in L.core_gens))
V = list(L.core_vars)

t0 = time.time()
try:
    res = resolve_singularities(K, V, recenter=False)
    nodes = dict(res.nodes)
except ResolutionFailure as e:
    nodes = dict(e.nodes)
print(f"[{time.time()-t0:.1f}s] 解消木 {len(nodes)} 節点", flush=True)

# 因子分解で絞る (健全: 落とした節点は f_rest が単元因子しか持たない)
pre = []
for nm, ch in nodes.items():
    fr = ch.f_rest()
    if fr == 0:
        continue
    zero = {v: 0 for v in ch.gens}
    if any(g.subs(zero) == 0 for g, _ in sp.factor_list(sp.expand(fr))[1]):
        pre.append((nm, ch))
print(f"{len(nodes)} 節点 -> 絞り込み {len(pre)} 節点", flush=True)

t = sp.Symbol("t_param")
examined = 0
summary = {"直線": 0, "点": 0, "高次": 0, "包で f_rest が 0 でない": 0,
           "座標部分空間": 0, "固定値が非零": 0, "方向が軸に非平行": 0}
for nm, ch in pre:
    s = find_offorigin_centers_exact(ch)
    if not s.points:
        continue
    examined += 1
    gens = list(ch.gens)
    mmax, pts = center_locus(ch, s.points)
    rows = [[sp.Rational(p.get(v, 0)) for v in gens] for p in pts]
    base = rows[0]
    D = sp.Matrix([[a - b for a, b in zip(r, base)] for r in rows[1:]])
    dim = int(D.rank()) if D.rows else 0
    print(f"\n{nm[-46:]}  点 {len(pts)} 個  包の次元 {dim}", flush=True)
    if dim == 0:
        summary["点"] += 1
        continue
    if dim >= 2:
        summary["高次"] += 1
        print("   ** 包の次元が 2 以上。直線ではない。 **", flush=True)
        continue
    summary["直線"] += 1
    # 方向ベクトル (次元 1 なので 1 本)
    d = [r for r in D.rowspace()][0]
    d = sp.Matrix([sp.nsimplify(x) for x in d])
    # 原始化
    den = sp.lcm([sp.Rational(x).q for x in d])
    d = sp.Matrix([sp.Integer(sp.Rational(x) * den) for x in d])
    g0 = sp.gcd([abs(x) for x in d if x != 0])
    if g0 and g0 != 1:
        d = sp.Matrix([x / g0 for x in d])
    nz_dir = [i for i in range(len(gens)) if d[i] != 0]
    nz_base = [i for i in range(len(gens)) if base[i] != 0]
    print(f"   基点の非零成分 {len(nz_base)} 個: "
          f"{[(str(gens[i])[-14:], base[i]) for i in nz_base]}", flush=True)
    print(f"   方向の非零成分 {len(nz_dir)} 個: "
          f"{[(str(gens[i])[-14:], d[i]) for i in nz_dir]}", flush=True)
    # **包の上で恒等的に 0 か。** 点だけでなく直線全体で確かめる。
    sub = {gens[i]: base[i] + t * d[i] for i in range(len(gens))}
    fr_on = sp.expand(sp.expand(ch.f_rest()).subs(sub, simultaneous=True))
    gr_on = [sp.expand(sp.expand(sp.diff(ch.f_rest(), v))
                       .subs(sub, simultaneous=True)) for v in gens]
    phi_on = [sp.expand(sp.expand(e).subs(sub, simultaneous=True))
              for e in ch.phi.values()]
    ok_f = (fr_on == 0)
    ok_g = all(x == 0 for x in gr_on)
    ok_p = all(x == 0 for x in phi_on)
    print(f"   包の上で f_rest = 0: {ok_f},  grad = 0: {ok_g},  "
          f"phi = 0: {ok_p}", flush=True)
    if not ok_f:
        summary["包で f_rest が 0 でない"] += 1
        print(f"      f_rest|包 = {str(fr_on)[:90]}", flush=True)
    axis = (len(nz_dir) == 1)
    zero_base = (len(nz_base) == 0)
    if axis and zero_base:
        summary["座標部分空間"] += 1
    else:
        if not zero_base:
            summary["固定値が非零"] += 1
        if not axis:
            summary["方向が軸に非平行"] += 1
    hc = hull_center_indices(ch, s.points)
    print(f"   hull_center_indices -> {hc}  "
          f"(軸平行 {axis} / 基点が原点 {zero_base})", flush=True)

print(f"\n=== 中心を持つチャート {examined} 個を調べた ===")
for k, v in summary.items():
    print(f"   {k:28s} {v}")
