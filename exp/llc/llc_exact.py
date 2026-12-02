r"""llc_exact.py — λ̂ を「定義どおり」厳密に数値積分する (サンプラ誤差ゼロ)

目的
----
λ̂ の定義は

    λ̂(nβ, γ) = nβ ( E_posterior[L_n] − L_n(w*) ),
    posterior ∝ exp( −nβ L_n(w) − (γ/2)‖w − w*‖² ).

裸の単項イデアルならこれを厳密に計算できる。SGLD の混合不足と
推定量の定義を**分離**するのが狙い。

`<ab>`: L_n = (ab)²/2、w* = 0。b について積分はガウスなので 1 次元に落ちる。

    Z    = ∫da e^{-γa²/2} √(2π/c(a)),              c(a) = nβ a² + γ
    分子 = (nβ/2) ∫da e^{-γa²/2} a² √(2π/c(a)) / c(a)
    λ̂   = 分子 / Z

`<abc>`: L_n = (abc)²/2。c について積分して 2 次元。

厳密な λ は両方 1/2 (k 変数 2k 次の斉次式: λ = k/(2k) = 1/2)、
m = k、λ_reg = 0、λ_core = 1/2。
"""
from __future__ import annotations
import argparse
import numpy as np
from scipy import integrate


def lam_hat_ab(nbeta: float, gamma: float) -> float:
    """`<ab>` の λ̂ を 1 次元積分で厳密に。"""
    def c(a):
        return nbeta * a * a + gamma

    def num(a):
        return (np.exp(-gamma * a * a / 2) * a * a
                * np.sqrt(2 * np.pi / c(a)) / c(a))

    def den(a):
        return np.exp(-gamma * a * a / 2) * np.sqrt(2 * np.pi / c(a))

    # a は e^{-γa²/2} で抑えられるので [0, R] で十分 (偶関数)
    R = 12.0 / np.sqrt(gamma)
    n, _ = integrate.quad(num, 0, R, limit=400, epsabs=1e-14, epsrel=1e-12)
    z, _ = integrate.quad(den, 0, R, limit=400, epsabs=1e-14, epsrel=1e-12)
    return float(nbeta / 2 * n / z)


def lam_hat_abc(nbeta: float, gamma: float) -> float:
    """`<abc>` の λ̂ を 2 次元積分で厳密に。"""
    def c(a, b):
        return nbeta * (a * b) ** 2 + gamma

    def num(b, a):
        return (np.exp(-gamma * (a * a + b * b) / 2) * (a * b) ** 2
                * np.sqrt(2 * np.pi / c(a, b)) / c(a, b))

    def den(b, a):
        return (np.exp(-gamma * (a * a + b * b) / 2)
                * np.sqrt(2 * np.pi / c(a, b)))

    R = 10.0 / np.sqrt(gamma)
    n, _ = integrate.dblquad(num, 0, R, 0, R, epsabs=1e-13, epsrel=1e-10)
    z, _ = integrate.dblquad(den, 0, R, 0, R, epsabs=1e-13, epsrel=1e-10)
    return float(nbeta / 2 * n / z)


def lam_hat_regular(nbeta: float, gamma: float, f) -> float:
    """比較用: K が 2 次 (固有値 f) のときの解析式 (★)。λ = d/2 が真値。"""
    f = np.asarray(f, dtype=float)
    return 0.5 * float(np.sum(nbeta * f / (nbeta * f + gamma)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gammas", type=float, nargs="+", default=[1.0, 0.01])
    a = ap.parse_args()

    NB = [1e1, 1e2, 1e3, 1e4, 1e6, 1e8, 1e10, 1e12]
    print("=== λ̂ を定義どおり厳密に計算 (サンプラ誤差なし) ===")
    print("  厳密な λ は両方 1/2。λ_reg = 0、λ_core = 1/2。")
    print("  「λ̂ は λ_core を取りこぼす」が正しければ λ̂ → 0、")
    print("  誤りなら λ̂ → 1/2 に向かうはず。")
    for gamma in a.gammas:
        print(f"\n  γ = {gamma}")
        print("  nβ        | λ̂ <ab> (厳密 λ=1/2, m=2) | λ̂ <abc> (厳密 λ=1/2, m=3)")
        print("  " + "-" * 72)
        for nb in NB:
            v2 = lam_hat_ab(nb, gamma)
            try:
                v3 = lam_hat_abc(nb, gamma)
                s3 = f"{v3:.5f}"
            except Exception as e:                            # noqa: BLE001
                s3 = f"({type(e).__name__})"
            print(f"  {nb:<9.0e} | {v2:24.5f} | {s3:>26}")

    print("\n=== サンプラの健全性確認: K が 2 次なら λ̂ → d/2 ===")
    print("  固有値 f = (1,1,1,1) (d=4) での (★)")
    for nb in [1e1, 1e2, 1e3, 1e4, 1e6]:
        print(f"    nβ={nb:<8.0e} λ̂ = "
              f"{lam_hat_regular(nb, 1.0, [1, 1, 1, 1]):.5f}   (真値 2.0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
