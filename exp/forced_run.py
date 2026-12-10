"""`forced_center`(部分多様体中心)経路を端から端まで走らせて数える。

中心軌跡は 10 個すべて**原点を通る座標軸**で `hull_center_indices` が
正しい添字集合を返す。したがって理屈の上では

  - 付け替え(点の平行移動)は**一度も要らない**
  - 代わりに `forced_center` で軌跡全体を中心にブローアップすればよい

これが実際に起きているかを数え、解消が完走するかを測る。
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
import rlct.core.resolve_singularity as RS                           # noqa: E402
from rlct.core.resolve_singularity import (                          # noqa: E402
    resolve_singularities, ResolutionFailure)
from rlct.core.offorigin_search import install, restore              # noqa: E402

MAXCH = int(sys.argv[1]) if len(sys.argv) > 1 else 1200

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
print(f"core: {len(L.core_gens)} 生成元、{len(V)} 変数、"
      f"lambda_reg = {L.lam_regular}、lambda_core (上界) = {L.lam_core}",
      flush=True)

# `hull_center_indices` の発火を数える
counters = {"hull_calls": 0, "hull_hits": 0, "hull_none": 0}
_orig_hull = RS.hull_center_indices


def _counting_hull(chart, points, **kw):
    counters["hull_calls"] += 1
    r = _orig_hull(chart, points, **kw)
    if r is None:
        counters["hull_none"] += 1
    else:
        counters["hull_hits"] += 1
    return r


RS.hull_center_indices = _counting_hull
orig = install(starts=0, max_points=2, seed=0, max_recenter_depth=3,
               numeric_fallback=False, require_blowup_after_recenter=True,
               check_invariant=True)
t0 = time.time()
res = None
fail = None
try:
    res = resolve_singularities(K, V, recenter=True, recenter_max_vars=16,
                                prune="ties", max_charts=MAXCH,
                                max_tree_nodes=MAXCH)
except ResolutionFailure as e:
    fail = e
except Exception as e:                                             # noqa: BLE001
    fail = e
dt = time.time() - t0
st = dict(RS._offorigin_centers.stats)
restore(orig)
RS.hull_center_indices = _orig_hull

print(f"\n[{dt:.1f}s] max_charts = {MAXCH}", flush=True)
if res is not None:
    print(f"**完走した。** lambda_core = {res.rlct}  節点 {len(res.nodes)}",
          flush=True)
    print(f"   => lambda = {L.lam_regular} + {res.rlct} = "
          f"{sp.Rational(L.lam_regular) + sp.Rational(res.rlct)}", flush=True)
else:
    print(f"{type(fail).__name__}: {str(fail)[:140]}", flush=True)
    print(f"   bound = {getattr(fail, 'bound', None)}  "
          f"lower = {getattr(fail, 'lower', None)}  "
          f"節点 {len(getattr(fail, 'nodes', {}) or {})}", flush=True)

print(f"\nhull_center_indices: 呼ばれた {counters['hull_calls']} 回、"
      f"**J を返した {counters['hull_hits']} 回**、None {counters['hull_none']} 回",
      flush=True)
print(f"探索 stats: calls={st.get('calls')} found={st.get('found')} "
      f"capped={st.get('capped')} "
      f"blocked_bare_recenter={st.get('blocked_bare_recenter')}", flush=True)
iv = st.get("invariant_violations") or []
print(f"不変量の違反 {len(iv)} 件: {iv[:3]}", flush=True)
