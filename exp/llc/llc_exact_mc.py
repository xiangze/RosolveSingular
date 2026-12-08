r"""llc_exact_mc.py — λ̂ の定義を厳密重み付きモンテカルロで (任意の k, nβ)

なぜ求積をやめたか
------------------
`llc_exact_k.py` の (k−1) 次元求積は、nβ を上げると被積分関数が
座標超平面の近傍に針状に集まって破綻する (k=4, nβ=1e6 で 1500 秒 timeout)。

代わりに**厳密な重み付きモンテカルロ**を使う。x_k をガウス積分で消した後の
形は

    λ̂ = (nβ/2) · ∫ dV e^{−γ‖x‖²/2} P² √(2π/c)/c
                 ───────────────────────────────── ,
                      ∫ dV e^{−γ‖x‖²/2} √(2π/c)

    P = Π_{i<k} x_i,   c = nβ P² + γ

分母分子ともガウス測度 `N(0, 1/γ)` に対する期待値なので、そこから引いて
重みを平均すればよい。重みは

    w_den = √(2π/c),       w_num = P² √(2π/c) / c

で、**どちらも有界** (P→0 で √(2π/γ) と P²γ^{-3/2}、P→∞ で 0 に減衰)。
よって分散が素直で、**MCMC ではないので収束が保証され誤差棒も信頼できる**。

スケーリング則
--------------
K = (x_1...x_k)² は 2k 次の斉次式なので、x = y/√γ と置くと

    nβ K(x)/2 + γ‖x‖²/2 = (nβ/γ^k) K(y)/2 + ‖y‖²/2

つまり λ̂ は `nβ_eff = nβ/γ^k` だけの関数。だから γ=1 で nβ を振れば十分。

検証する法則
------------
    λ̂ ≈ λ − (m−1)/log(nβ_eff),    λ = 1/2, m = k
"""
from __future__ import annotations
import argparse
import numpy as np


def lam_hat_mc(k: int, nbeta: float, gamma: float = 1.0, *,
               n_samples: int = 2_000_000, batches: int = 20,
               seed: int = 0) -> tuple[float, float]:
    """λ̂ とバッチ間標準誤差を返す。k=1 は解析式。"""
    if k == 1:
        return 0.5 * nbeta / (nbeta + gamma), 0.0
    rng = np.random.default_rng(seed)
    sd = 1.0 / np.sqrt(gamma)
    per = []
    for _ in range(batches):
        x = rng.normal(0.0, sd, size=(n_samples, k - 1))
        P = np.prod(x, axis=1)
        P2 = P * P
        c = nbeta * P2 + gamma
        # √(2π/c) の共通因子 √(2π) は分子分母で消えるので省く
        w_den = 1.0 / np.sqrt(c)
        w_num = P2 * w_den / c
        per.append(nbeta / 2 * w_num.mean() / w_den.mean())
    a = np.asarray(per)
    return float(a.mean()), float(a.std(ddof=1) / np.sqrt(len(a)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 3, 4, 5])
    ap.add_argument("--nbetas", type=float, nargs="+",
                    default=[1e2, 1e4, 1e6, 1e8, 1e10])
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--samples", type=int, default=2_000_000)
    ap.add_argument("--batches", type=int, default=20)
    a = ap.parse_args()
    LAM = 0.5

    print("=== λ̂ ≈ λ − (m−1)/log(nβ_eff) を厳密重み付き MC で (MCMC ではない) ===")
    print(f"  K = (x_1...x_k)²、λ = 1/2、m = k、γ = {a.gamma}、"
          f"nβ_eff = nβ/γ^k")
    print(f"  1 点あたり {a.samples * a.batches:,} サンプル "
          f"({a.batches} バッチ)")
    print()

    # 求積との突き合わせ (k=2,3, γ=1)
    REF = {(2, 1e2): 0.33877, (2, 1e4): 0.40668, (2, 1e6): 0.43472,
           (3, 1e2): 0.24229, (3, 1e4): 0.32963, (3, 1e6): 0.37557,
           (4, 1e2): 0.17868, (4, 1e4): 0.26779}
    print("  --- 求積値との突き合わせ (実装の検証) ---")
    print("  k  nβ      | MC                  | 求積      | 差")
    print("  " + "-" * 62)
    for (k, nb), ref in sorted(REF.items()):
        v, se = lam_hat_mc(k, nb, a.gamma, n_samples=a.samples,
                           batches=a.batches)
        flag = "o" if abs(v - ref) < max(5 * se, 2e-4) else "**ずれ**"
        print(f"  {k}  {nb:<7.0e} | {v:.6f} ± {se:.6f} | {ref:.5f}   "
              f"| {v - ref:+.6f}  {flag}")

    print("\n  --- 本測定 ---")
    hdr = "  nβ_eff   | log    | " + " | ".join(
        f"k={k} stat (目標 {k-1})" for k in a.ks)
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    table = {}
    for nb in a.nbetas:
        eff = nb / a.gamma ** 1  # γ=1 を既定にしているので nβ_eff = nβ
        cells = []
        for k in a.ks:
            eff_k = nb / a.gamma ** k
            v, se = lam_hat_mc(k, nb, a.gamma, n_samples=a.samples,
                               batches=a.batches)
            stat = (LAM - v) * np.log(eff_k)
            se_stat = se * np.log(eff_k)
            table[(k, nb)] = (v, stat, se_stat)
            cells.append(f"{stat:6.3f} ± {se_stat:.3f}")
        print(f"  {nb:<8.0e} | {np.log(nb):6.2f} | " + " | ".join(cells))

    print("\n  --- 目標との比 (1 に近づけば法則が成立) ---")
    print("  nβ      | " + " | ".join(f"k={k}" for k in a.ks))
    print("  " + "-" * (12 + 9 * len(a.ks)))
    for nb in a.nbetas:
        cells = [f"{table[(k, nb)][1] / (k - 1):.4f}" for k in a.ks]
        print(f"  {nb:<7.0e} | " + " | ".join(f"{c:>6}" for c in cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
