"""L2 の k>=2 を**変数削減**で通せるか測る。

2 本ずつの部分系 K' = g_i² + g_j² は 40 項・次数 8 で、12 変数の環では
6 組すべて 90 秒で切れた。しかし K' に**実際に現れる変数**は 12 本より
少ないはずで、Singular の環を小さくすれば通る可能性がある。

健全性: K' に現れない変数を環から落としても lct は変わらない
(その変数方向は積の因子として分離し、lct に寄与しない)。
実際には `_singular_lct(K', 現れる変数だけ)` を呼ぶだけ。

**天井も同時に測る。** lct_ℂ <= 1 なので
    k=1 (単体の g_i):  λ_core >= lct/2 <= 1/2
    k=2 (g_i²+g_j²):   λ_core >= lct   <= 1
したがって k=2 が通れば下界は最大で 1 まで上がる(現状 1/2)。
"""
import itertools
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
from rlct.closers.lc_filter import _singular_lct                     # noqa: E402

TIMEOUT = int(sys.argv[1]) if len(sys.argv) > 1 else 120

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
G = [sp.expand(g) for g in L.core_gens]
V = list(L.core_vars)
print(f"core: {len(G)} 生成元、{len(V)} 変数、lambda_reg = {L.lam_regular}, "
      f"lambda_core (上界) = {L.lam_core}", flush=True)

print(f"\n各生成元に現れる変数の数:", flush=True)
for i, g in enumerate(G):
    print(f"   g_{i}: {len(g.free_symbols & set(V))} 本", flush=True)

best = sp.Rational(1, 2)       # L5 で既に得ている
print(f"\nk=2: 部分系 g_i²+g_j² を**現れる変数だけ**の環で "
      f"(timeout {TIMEOUT}s)", flush=True)
print(f"{'組':>8} {'変数':>5} {'項数':>5} {'次数':>5} {'秒':>8}   lct", flush=True)
rows = []
for i, j in itertools.combinations(range(len(G)), 2):
    f2 = sp.expand(G[i]**2 + G[j]**2)
    vs = [v for v in V if v in f2.free_symbols]
    P = sp.Poly(f2, *vs)
    t0 = time.time()
    v = _singular_lct(f2, vs, TIMEOUT)
    dt = time.time() - t0
    print(f"  g{i}+g{j} {len(vs):>5} {len(P.monoms()):>5} "
          f"{P.total_degree():>5} {dt:>8.1f}   {v}", flush=True)
    rows.append((i, j, len(vs), v))
    if v is not None:
        best = max(best, sp.Rational(v))

print(f"\n{len(rows)} 組を調べた。通った組 "
      f"{sum(1 for r in rows if r[3] is not None)} 個", flush=True)
print(f"=> lambda_core >= {best},  lambda >= {L.lam_regular + best} "
      f"(上界 {L.lam_regular + L.lam_core})", flush=True)

if all(r[3] is None for r in rows):
    print("\n** k=2 は変数削減でも通らない。** 変数の数ではなく次数 8 の "
          "b 関数そのものが壁である(較正の結論と整合)。", flush=True)
