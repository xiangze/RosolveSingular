"""双曲線中心での連鎖を**直接駆動**して、各手が発火するかを 1 手ずつ確かめる。

解消全体を回すと 40 分で終わらないので、観測したい 1 本の鎖だけを手で進める:

    双曲線のチャートを取り出す
      -> 厳密な格子走査で双曲線上の有理点を得る
      -> その点へ _recenter
      -> _smooth_factor_change が発火するか
      -> 発火後に中心軌跡の不変量が実際に減るか

**各段で「何件調べたか」を必ず出す。0 件は合格ではない。**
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
    resolve_singularities, ResolutionFailure,
    _smooth_factor_change, _recenter)
from rlct.core.offorigin_search import (                             # noqa: E402
    find_offorigin_centers_exact, chart_invariant, center_locus,
    multiplicity_at_point)

# ---------- コアを作る ----------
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
core_gens, core_vars = list(L.core_gens), list(L.core_vars)
K = sp.expand(sum(sp.expand(g) ** 2 for g in core_gens))
print(f"core: {len(core_gens)} 生成元、{len(core_vars)} 変数、"
      f"K は {len(sp.Add.make_args(K))} 項", flush=True)

# ---------- 付け替え無しで解消木を作り、双曲線のチャートを探す ----------
t0 = time.time()
nodes = {}
try:
    res = resolve_singularities(K, core_vars, recenter=False)
    nodes = dict(res.nodes)
except ResolutionFailure as e:
    nodes = dict(e.nodes)
    print(f"ResolutionFailure ({time.time()-t0:.1f}s) — 途中の木を使う", flush=True)
print(f"[{time.time()-t0:.1f}s] 解消木 {len(nodes)} 節点", flush=True)

# ---------- 候補を絞る。**絞った件数と絞り方を必ず出す。** ----------
# 101 節点すべてに格子走査 (各 2046 回の代入) をかけると 40 分で終わらない。
# 中心があるなら f_rest は単元でない因子を持つので、**因子分解で先に絞る**。
# これは健全な絞り込み: 落とした節点には中心が無い。
pre = []
for nm, ch in nodes.items():
    fr = ch.f_rest()
    if fr == 0:
        continue
    r = sp.factor_list(sp.expand(fr))
    zero = {v: 0 for v in ch.gens}
    if any(g.subs(zero) == 0 for g, _ in r[1]):
        pre.append((nm, ch))
print(f"\n{len(nodes)} 節点を因子分解で絞り込み -> 単元でない因子を持つ "
      f"{len(pre)} 節点 (落とした {len(nodes)-len(pre)} 節点には中心が無い)",
      flush=True)
cands = []
for i, (nm, ch) in enumerate(pre):
    s = find_offorigin_centers_exact(ch)
    print(f"   [{i+1}/{len(pre)}] {nm[-40:]:40s} 点 {len(s.points)} 個",
          flush=True)
    if s.points:
        cands.append((nm, ch, s))
print(f"\n{len(pre)} 節点を走査 -> 原点以外の中心を持つチャート "
      f"{len(cands)} 個", flush=True)
if not cands:
    print("** 中心が 1 つも見つからない。これは合格ではなく観測の失敗である。 **")
    sys.exit(1)

for nm, ch, s in cands:
    mmax, pts = center_locus(ch, s.points)
    print(f"  {nm[-46:]:46s} 点 {len(s.points):>3} 個  "
      f"不変量 {chart_invariant(ch, s.points)}  動く座標 "
      f"{len({v for p in s.points for v in p})}", flush=True)

# ---------- 中心軌跡が曲線 (アフィン包の次元 >= 1 で座標部分空間でない) のものを選ぶ ----------
print("\n=== 連鎖を 1 手ずつ駆動する ===", flush=True)
fired = {"recenter": 0, "coordchg": 0, "inv_down": 0}
examined = 0
for nm, ch, s in cands:
    inv0 = chart_invariant(ch, s.points)
    fr = sp.factor(ch.f_rest())
    examined += 1
    print(f"\n[{examined}/{len(cands)}] {nm[-46:]}", flush=True)
    print(f"   f_rest の因子分解: {str(fr)[:110]}", flush=True)
    print(f"   付け替え前の不変量: {inv0}", flush=True)

    # 既存の座標変換はこのチャートで発火するか (付け替え前)
    before = _smooth_factor_change(ch, nm + "c")
    print(f"   付け替え**前**の _smooth_factor_change: "
          f"{'発火' if before else '発火しない'}", flush=True)

    # 双曲線上の点へ付け替える
    p = s.points[0]
    ch2 = _recenter(ch, p, nm + "r0")
    fired["recenter"] += 1
    mult = multiplicity_at_point(ch, p)
    print(f"   付け替え先 {dict(list(p.items())[:3])} (重複度 {mult})", flush=True)

    # **ここが要点。** 付け替えで u, v が自由変数になるので A(0) != 0 が成り立つ
    after = _smooth_factor_change(ch2, ch2.name + "c")
    if after:
        fired["coordchg"] += 1
        print(f"   付け替え**後**の _smooth_factor_change: **発火**", flush=True)
        print(f"      {after.steps[-1].detail[:130]}", flush=True)
        s3 = find_offorigin_centers_exact(after)
        inv3 = chart_invariant(after, s3.points)
        down = inv3 < inv0
        fired["inv_down"] += int(down)
        print(f"      変換後の不変量: {inv3}  (前 {inv0}) "
              f"-> {'**減少**' if down else '減っていない'}", flush=True)
        print(f"      変換後の f_rest(0) = "
              f"{sp.expand(after.f_rest()).subs({v: 0 for v in after.gens})}", flush=True)
    else:
        print(f"   付け替え**後**の _smooth_factor_change: 発火しない", flush=True)
        f2 = sp.factor(ch2.f_rest())
        print(f"      付け替え後の f_rest: {str(f2)[:110]}", flush=True)
        freev = [v for v, kv, hv in zip(ch2.gens, ch2.k, ch2.h)
                 if kv == 0 and hv == 0]
        print(f"      自由変数 {len(freev)} 個 / {len(ch2.gens)}", flush=True)

print(f"\n=== まとめ: チャート {examined} 個を調べた ===")
print(f"   付け替えを行った: {fired['recenter']}")
print(f"   座標変換が発火した: {fired['coordchg']}")
print(f"   不変量が減った: {fired['inv_down']}")
