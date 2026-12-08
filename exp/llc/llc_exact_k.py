r"""llc_exact_k.py — 一般の単項イデアル `<x_1...x_k>` で λ̂ の定義を厳密に計算

狙い
----
`λ̂ ≈ λ − (m−1)/log(nβ)` が k = 2, 3 (m = 2, 3) で成立することは
`llc_exact.py` で確認した。DLN 側 (SGLD) では確認できなかったが、
そちらは精度が足りていない。そこで**厳密に計算できる側を広げる**。

k = 4 (m = 4) で統計量が 3 に向かえば、法則が λ=1/2 や m<=3 の偶然ではない。

縮約
----
K = (x_1 ... x_k)²、w* = 0、事後は

    post ∝ exp( −nβ K/2 − (γ/2) Σ x_i² )

x_k について積分はガウス。P = Π_{i<k} x_i、c = nβ P² + γ と置くと

    ∫ dx_k exp(−c x_k²/2)        = √(2π/c)
    ∫ dx_k x_k² exp(−c x_k²/2)   = √(2π/c) / c

よって

    λ̂ = (nβ/2) · ∫ dV e^{−γΣ'/2} P² √(2π/c)/c
                 ────────────────────────────────
                      ∫ dV e^{−γΣ'/2} √(2π/c)

(dV は x_1..x_{k−1}、Σ' = Σ_{i<k} x_i²)。被積分関数は各変数について偶なので
第 1 象限だけ積分すればよい (2^{k−1} の因子が分子分母で消える)。

厳密な値: λ = k/(2k) = 1/2、m = k (原点で交わる成分の本数)。
"""
from __future__ import annotations
import argparse
import numpy as np
from scipy import integrate


def lam_hat_monomial(k: int, nbeta: float, gamma: float,
                     *, rtol: float = 1e-9, limit: int = 300) -> float:
    """`<x_1...x_k>` の λ̂ を (k−1) 次元の数値積分で。"""
    R = 12.0 / np.sqrt(gamma)

    def c_of(P2):
        return nbeta * P2 + gamma

    if k == 1:
        # K = x², 2 次なので λ̂ = (1/2)·nβ/(nβ+γ)
        return 0.5 * nbeta / (nbeta + gamma)

    def num(*xs):
        P2 = float(np.prod(xs)) ** 2
        c = c_of(P2)
        return (np.exp(-gamma * float(np.dot(xs, xs)) / 2) * P2
                * np.sqrt(2 * np.pi / c) / c)

    def den(*xs):
        P2 = float(np.prod(xs)) ** 2
        c = c_of(P2)
        return np.exp(-gamma * float(np.dot(xs, xs)) / 2) * np.sqrt(2 * np.pi / c)

    ranges = [(0.0, R)] * (k - 1)
    opts = dict(limit=limit, epsabs=1e-13, epsrel=rtol)
    n, _ = integrate.nquad(num, ranges, opts=opts)
    z, _ = integrate.nquad(den, ranges, opts=opts)
    return float(nbeta / 2 * n / z)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--nbetas", type=float, nargs="+",
                    default=[1e2, 1e3, 1e4, 1e5, 1e6])
    a = ap.parse_args()

    LAM = 0.5
    print("=== λ̂ ≈ λ − (m−1)/log(nβ) を単項イデアルで (定義を厳密に積分) ===")
    print(f"  K = (x_1...x_k)²、λ = 1/2、m = k、λ_reg = 0、λ_core = 1/2、γ = {a.gamma}")
    print()
    hdr = "  nβ      | log nβ | " + " | ".join(
        f"k={k} (m−1={k-1})        " for k in a.ks)
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    table = {}
    for nb in a.nbetas:
        cells = []
        for k in a.ks:
            try:
                v = lam_hat_monomial(k, nb, a.gamma)
                stat = (LAM - v) * np.log(nb)
                table[(k, nb)] = (v, stat)
                cells.append(f"λ̂={v:.5f} stat={stat:6.3f}")
            except Exception as e:                            # noqa: BLE001
                cells.append(f"({type(e).__name__})        ")
        print(f"  {nb:<7.0e} | {np.log(nb):6.2f} | " + " | ".join(cells))

    print("\n=== stat は (m−1) = k−1 に向かうか ===")
    print("  k | 目標 (k−1) | 最大 nβ での stat | 目標との比")
    print("  " + "-" * 56)
    nb_max = max(a.nbetas)
    for k in a.ks:
        if (k, nb_max) in table:
            _, s = table[(k, nb_max)]
            print(f"  {k} | {k-1:>10} | {s:17.4f} | {s/(k-1):10.4f}")

    print("\n=== 隣接する k の stat の比 (目標 (k)/(k−1)) ===")
    print("  これは収束が速い。法則が成り立てば比は早く目標に乗る。")
    for i in range(1, len(a.ks)):
        k0, k1 = a.ks[i - 1], a.ks[i]
        tgt = (k1 - 1) / (k0 - 1)
        print(f"  k={k1}/k={k0}: 目標 {tgt:.4f}")
        for nb in a.nbetas:
            if (k0, nb) in table and (k1, nb) in table:
                r = table[(k1, nb)][1] / table[(k0, nb)][1]
                print(f"    nβ={nb:<8.0e} 比 = {r:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
