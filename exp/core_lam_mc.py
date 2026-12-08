r"""core_lam_mc.py — 縮約した core の λ_core を数値で独立に測る

なぜ必要か
----------
H=(3,3,3), k=1 で

    λ_reg = 5/2 (= rank J(0)/2、確定、strata_closer の rho = 5 と一致)
    解消器の λ_core = 3        -> λ = 11/2
    参照 λ_DLN = 4             -> λ_core = 3/2 を要求

健全な上界は Newton/τ の LP だけで、これは 3 なので**この二つを判別できない**
(`Krull g/2` と `codim/2` は実 RLCT に対して不健全なので使えない。
反例: 12 変数 4 ブロックの平方和で λ = 3 > g/2 = 2)。

因子 2 の差なので数値で決着がつく。使うのは Watanabe の

    λ = lim_{nβ → ∞} nβ · E_{nβ}[K],
    E_{nβ}[·] は事後分布 ∝ exp(-nβ K(x)) · φ(x) の期待値

で、これは LLC 推定量そのもの。収束は

    λ̂(nβ) ≈ λ - (m-1)/log(nβ_eff)

なので下から近づく。λ = 3 と λ = 3/2 の区別には十分。

手法
----
12 次元なので SGLD は要らず、**ベクトル化した Metropolis-Hastings** で足りる。
`K = Σ_j q_j(x)²` を sympy の lambdify で numpy 化し、chains 本を同時に動かす。
提案幅は受理率 0.234 付近に自動調整する。

健全性の確認
------------
同じコードを真値が分かっている K で回して規約を確かめる:

    K = x²            (1 変数)  -> λ = 1/2
    K = (xy)²         (2 変数)  -> λ = 1/2, m = 2
    K = Σ_{j<4} (Σ_{i∈B_j} x_i²)²  (12 変数) -> λ = 3   (§ の反例)
"""
from __future__ import annotations
import argparse
import sys
import time
from typing import List, Tuple

import numpy as np
import sympy as sp

try:
    from exp.core_bound import load_core
    from exp.core_resolve import drop_unit_factors, dedup_proportional
except ImportError:
    sys.path.insert(0, "/home/claude/work")
    from core_bound import load_core                            # type: ignore
    from core_resolve import (drop_unit_factors,                # type: ignore
                              dedup_proportional)


def make_K(gens, variables):
    """K = Σ g_j² を numpy 関数にする。入力 (chains, n) -> (chains,)。"""
    V = list(variables)
    fs = [sp.lambdify(V, sp.expand(g), "numpy") for g in gens]

    def K(x: np.ndarray) -> np.ndarray:
        cols = [x[:, i] for i in range(x.shape[1])]
        out = np.zeros(x.shape[0])
        for f in fs:
            out += np.asarray(f(*cols), dtype=float) ** 2
        return out
    return K


def lam_hat(K, n: int, nbeta: float, *, chains: int = 256,
            steps: int = 60_000, burn: float = 0.4, gamma: float = 1.0,
            rng=None, step0: float = 0.1) -> Tuple[float, float, float]:
    """λ̂ = nβ·E[K] を MH で推定。返り値 (λ̂, 標準誤差, 受理率)。

    事前分布は N(0, 1/γ)。目標は exp(-nβ K(x) - γ|x|²/2)。
    """
    rng = rng or np.random.default_rng(0)
    x = rng.normal(0.0, 1.0 / np.sqrt(gamma), size=(chains, n))
    # 原点近傍から始める (K の零点集合に原点が入っている)
    x *= 0.1
    Kx = K(x)
    U = nbeta * Kx + 0.5 * gamma * (x ** 2).sum(axis=1)
    s = np.full(chains, step0)
    acc_hist: List[float] = []
    sums = np.zeros(chains)
    cnt = 0
    nburn = int(steps * burn)
    for t in range(steps):
        y = x + s[:, None] * rng.normal(size=(chains, n))
        Ky = K(y)
        Uy = nbeta * Ky + 0.5 * gamma * (y ** 2).sum(axis=1)
        a = np.exp(np.minimum(0.0, U - Uy))
        take = rng.random(chains) < a
        x[take] = y[take]
        Kx[take] = Ky[take]
        U[take] = Uy[take]
        if t < nburn:
            # 受理率 0.234 に向けて提案幅を調整
            s *= np.exp((take.astype(float) - 0.234) * 0.02)
            s = np.clip(s, 1e-9, 10.0)
        else:
            sums += Kx
            cnt += 1
        if t % 2000 == 0:
            acc_hist.append(float(take.mean()))
    per_chain = nbeta * sums / max(cnt, 1)
    lam = float(per_chain.mean())
    se = float(per_chain.std(ddof=1) / np.sqrt(chains))
    return lam, se, float(np.mean(acc_hist[-10:]) if acc_hist else np.nan)


def selfcheck(chains: int, steps: int) -> None:
    x, y = sp.symbols("x y", real=True)
    XX = sp.symbols("q0:12", real=True)
    blocks = [sum(XX[3 * j + i] ** 2 for i in range(3)) for j in range(4)]
    cases = [
        ("K=x^2            ", [x], [x], sp.Rational(1, 2)),
        ("K=(xy)^2         ", [x * y], [x, y], sp.Rational(1, 2)),
        ("4 ブロック/12 変数", blocks, list(XX), sp.Integer(3)),
    ]
    print("=== 自己検査 (真値が分かっている K) ===")
    for name, gens, V, truth in cases:
        Kf = make_K(gens, V)
        row = []
        for nb in (1e3, 1e5, 1e7):
            lam, se, acc = lam_hat(Kf, len(V), nb, chains=chains, steps=steps)
            row.append(f"{lam:.3f}±{se:.3f}")
        print(f"  {name} 真値 {str(truth):>4}   "
              f"nβ=1e3 {row[0]}   1e5 {row[1]}   1e7 {row[2]}")
    print()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", default="")
    ap.add_argument("--chains", type=int, default=256)
    ap.add_argument("--steps", type=int, default=40_000)
    ap.add_argument("--decades", default="2,3,4,5,6,7,8")
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--no-selfcheck", action="store_true")
    ap.add_argument("--candidates", default="3,3/2",
                    help="比較する候補 (解消器の値, 参照が要求する値)")
    a = ap.parse_args()

    if not a.no_selfcheck:
        selfcheck(a.chains, min(a.steps, 20_000))
    if not a.core:
        return 0

    V, G = load_core(a.core)
    red, _ = drop_unit_factors(G, V, verbose=False)
    red = dedup_proportional(red, V, verbose=False)
    used = set().union(*[r.free_symbols for r in red])
    RV = [v for v in V if v in used]
    print(f"=== 縮約した core: {len(RV)} 変数 / {len(red)} 生成元 ===")
    Kf = make_K(red, RV)

    cands = [sp.Rational(c) for c in a.candidates.split(",")]
    print(f"  候補: {', '.join(str(c) for c in cands)}")
    print(f"\n{'nβ':>8} {'λ̂':>9} {'se':>7} {'受理率':>7}   "
          + "  ".join(f"λ̂-({c})" for c in cands), flush=True)
    for d in [int(x) for x in a.decades.split(",")]:
        nb = 10.0 ** d
        t0 = time.time()
        lam, se, acc = lam_hat(Kf, len(RV), nb, chains=a.chains,
                               steps=a.steps, gamma=a.gamma)
        diffs = "  ".join(f"{lam - float(c):+8.3f}" for c in cands)
        print(f"1e{d:<6} {lam:9.4f} {se:7.4f} {acc:7.3f}   {diffs}"
              f"   ({time.time()-t0:.0f}s)", flush=True)
    print("\n  λ̂ は下から近づく (λ̂ ≈ λ - (m-1)/log nβ_eff) ので、"
          "どの候補に収束しているかで判別する。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
