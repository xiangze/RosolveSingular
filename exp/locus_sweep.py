"""解消木の**全チャート**で中心軌跡を特定する。不変量の値で絞らない。

前回の測定は不変量が `(2, 1, k)` だったチャート 10 個だけを見て
「曲線中心は無い」と結論したが、これは二重に不十分だった:

  1. **他の不変量の値のチャートを見ていない。** 中心を持つチャートは
     `(2,1,k)` のものに限らない。
  2. **標本点のアフィン包は軌跡の下界にすぎない。** 次元 1 は「標本点が
     同一直線上」であって「軌跡が直線」の証明ではない。

この掃引は `rlct/core/center_ideal.py` で軌跡を**イデアルとして**求め、
各チャートについて

  - 複素既約成分の次元と生成元の最大次数 (肯定側: 全部 1 次なら線形)
  - 実点による非線形性の反証 (否定側: これがあれば線形でない)

を出す。**判定不能も「判定不能」と出す。** 0 件を合格扱いにしない。

使い方:
    python exp/locus_sweep.py [H...] [r] [層] [timeout]
    python exp/locus_sweep.py 3 3 3 1 -1 120
"""
import sys
import time
from collections import Counter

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
    find_offorigin_centers_exact, chart_invariant)
from rlct.core.center_ideal import analyze_center_ideal              # noqa: E402

argv = sys.argv[1:]
if len(argv) >= 5:
    H = [int(x) for x in argv[:-3]]
    r, idx, TO = int(argv[-3]), int(argv[-2]), int(argv[-1])
else:
    H, r, idx, TO = [3, 3, 3], 1, -1, 120
print(f"H={H} r={r} 層={idx} Singular timeout={TO}s", flush=True)

orb, cod, oI, Ws, ranks = pick_stratum(H, r, idx)
X = make_exact_data(H[-1], H[-1], seed=1)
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
print(f"core: {len(L.core_gens)} 生成元、{len(V)} 変数", flush=True)

t0 = time.time()
try:
    res = resolve_singularities(K, V, recenter=False)
    nodes = dict(res.nodes)
except ResolutionFailure as e:
    nodes = dict(e.nodes)
print(f"[{time.time()-t0:.1f}s] 解消木 {len(nodes)} 節点\n", flush=True)

# **絞らない。** 中心を持つ可能性のある節点を全部見る。
inv_hist = Counter()
verdicts = Counter()
rows = []
n_with_center = 0
for i, (nm, ch) in enumerate(sorted(nodes.items())):
    s = find_offorigin_centers_exact(ch)
    inv = chart_invariant(ch, s.points)
    inv_hist[inv] += 1
    has_origin = (sp.expand(ch.f_rest()) != 0 and
                  sp.expand(ch.f_rest()).subs({v: 0 for v in ch.gens}) == 0)
    if not s.points and not has_origin:
        continue
    n_with_center += 1
    ci = analyze_center_ideal(ch, order=2, timeout=TO, points=s.points)
    J = hull_center_indices(ch, s.points) if s.points else None
    v = ci.verdict()
    key = ("線形 (健全)" if "射程内" in v else
           "非線形 (反証あり)" if "反証あり" in v else
           "空" if "空" in v else
           "時間切れ" if "時間切れ" in v else "不明")
    verdicts[key] += 1
    rows.append((nm, inv, ci.dim, len(ci.components),
                 [c.max_gen_degree for c in ci.components], key,
                 J is not None, len(s.points)))
    print(f"[{n_with_center}] {nm[-44:]:44s} 不変量 {inv}", flush=True)
    print(f"      標本点 {len(s.points):>2} 個  軌跡の次元(ℂ) {ci.dim}  "
          f"成分 {len(ci.components)} 個  生成元の最大次数 "
          f"{[c.max_gen_degree for c in ci.components]}  "
          f"剥がせた {ci.peeled}", flush=True)
    print(f"      hull_center_indices {'あり' if J is not None else 'なし'}"
          f"  判定: {key}", flush=True)
    if ci.nonlinear_witness is not None:
        p0, p1, q = ci.nonlinear_witness
        print(f"      反証: {p0} と {p1} の結合 {q} が軌跡の外", flush=True)
    for n_ in ci.notes:
        print(f"      note: {n_}", flush=True)

print(f"\n=== 節点 {len(nodes)} 個を調べ、中心を持つもの {n_with_center} 個 ===")
print("\n不変量の分布 (全節点):")
for k, c in sorted(inv_hist.items()):
    print(f"   {str(k):18s} {c}")
print("\n軌跡の判定 (中心を持つ節点):")
for k, c in verdicts.most_common():
    print(f"   {k:20s} {c}")
nl = verdicts.get("非線形 (反証あり)", 0)
unk = verdicts.get("不明", 0) + verdicts.get("時間切れ", 0)
print(f"\n結論: 非線形が確定した軌跡 **{nl}** 個、判定不能 **{unk}** 個。")
if nl > 0:
    print("  -> **一般の部分多様体中心の実装が必要**")
elif unk > 0:
    print("  -> 判定不能が残るので**まだ結論できない**")
else:
    print("  -> 全て線形。forced_center の射程内 (この層・この X について)")
