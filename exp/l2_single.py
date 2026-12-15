"""生成元を**単体で**Singular に当てる。費用と健全性の両方を確かめる。

健全性 (minorant の議論):

    K = Σ_j g_j²  ≥  g_i²      (各項が非負)
    K' ≤ K  ⟹  {K ≤ ε} ⊆ {K' ≤ ε}  ⟹  Vol{K≤ε} ≤ Vol{K'≤ε}
            ⟹  ε^λ(K) ≤ ε^λ(K')  ⟹  **λ(K) ≥ λ(K')**
    λ(g_i²) = lct_ℝ(g_i)/2 ≥ lct_ℂ(g_i)/2        (M. Saito 2007)

したがって **λ_core ≥ max_i lct_ℂ(g_i)/2** は健全。これは L4 (部分系の単調性、
Aoyagi Lemma 1(1)) を L2 の k=1 と合成した形で、L4 が部分系の λ を*厳密に*
要求して発火しなかったのに対し、lct_ℂ で代用すれば安く済む。

費用の比較: lct_ideal_lower(gens, X, k=1) は 4 本の**一般の一次結合**を作る
ので密になる。単体の生成元のほうがずっと小さい。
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
from rlct.closers.lc_filter import _singular_lct, lct_ideal_lower    # noqa: E402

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
G, V = list(L.core_gens), list(L.core_vars)
print(f"core: {len(G)} 生成元、{len(V)} 変数、lambda_reg = {L.lam_regular}, "
      f"lambda_core (上界) = {L.lam_core}\n", flush=True)

print("A. 各生成元を**単体で** (健全: lambda_core >= max_i lct_C(g_i)/2)")
best = sp.Integer(0)
for i, g in enumerate(G):
    P = sp.Poly(sp.expand(g), *V)
    t0 = time.time()
    v = _singular_lct(sp.expand(g), V, 90)
    dt = time.time() - t0
    print(f"   g_{i}: {len(P.monoms()):>2} 項 次数 {P.total_degree()} -> "
          f"lct_C = {v}  [{dt:.1f}s]", flush=True)
    if v is not None:
        best = max(best, sp.Rational(v) / 2)
print(f"   => lambda_core >= {best}   (lambda >= {L.lam_regular + best})", flush=True)

print("\nB. 2 本ずつの部分系 (K' = g_i² + g_j² <= K も minorant)")
done = 0
for i in range(len(G)):
    for j in range(i + 1, len(G)):
        f2 = sp.expand(G[i]**2 + G[j]**2)
        P = sp.Poly(f2, *V)
        t0 = time.time()
        v = _singular_lct(f2, V, 90)
        dt = time.time() - t0
        print(f"   g_{i}²+g_{j}²: {len(P.monoms()):>3} 項 次数 "
              f"{P.total_degree()} -> lct_C = {v}  [{dt:.1f}s]", flush=True)
        done += 1
        if v is not None:
            best = max(best, sp.Rational(v))
print(f"   {done} 組を調べた => lambda_core >= {best}", flush=True)

print("\nC. 比較: lct_ideal_lower の一般の一次結合 (現行の L2, k=1)")
t0 = time.time()
v = lct_ideal_lower(G, V, 1, seed=0, timeout=90)
print(f"   一般の一次結合 -> {v}  [{time.time()-t0:.1f}s]", flush=True)

print(f"\n最良の下界: lambda_core >= {best},  lambda >= {L.lam_regular + best}"
      f"  (上界 {L.lam_regular + L.lam_core})")
