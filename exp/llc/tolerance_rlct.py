r"""tolerance_rlct.py — 「公差 δ での RLCT」と LLC の有限スケール性を測る

主張したい絵
------------
  * λ(θ) は θ の不連続関数。層 (厳密な階数落ち) の上でだけ小さくなり、
    そこから少しでも外れると正則値に跳ぶ。
  * λ̂_LLC は極限 ε → 0 を取らず、ε₀ ≈ γ/(nβ) のスケールで体積の指数を
    測っている。だから連続で安定。
  * したがって λ̂ は「公差 δ ~ 1/√(nβ) で見たときの λ」、すなわち
        λ⁻_δ(θ*) = inf_{θ' ∈ B_δ(θ*)} λ_local(θ')
    に対応するはずで、交差は  nβ·t² ~ γ  で起きる (t = 層からの距離)。

測り方
------
自己教師を使うので、θ_t における K のヘッセ行列は 2 JᵀJ (J は出力の
パラメータ微分)。よって K の固有値は f_i = 2 s_i(J)²。λ̂ は解析式

    E[nβ (L_n − L_n*)] = (1/2) Σ_i  nβ f_i / (nβ f_i + γ)          (★)

で出る (SGLD を回さずに済む)。厳密に階数 1 の DLN 点 θ₀ から距離 t だけ
離して、t を振る。
"""
from __future__ import annotations
import numpy as np


def exact_rank1_dln(H=(3, 3, 3), seed=3):
    """各因子を整数ベクトルの外積にして厳密に階数 1 にする。"""
    rng = np.random.default_rng(seed)
    while True:
        Ws = []
        for i in range(len(H) - 1):
            p = rng.integers(-3, 4, size=H[i]).astype(float)
            q = rng.integers(-3, 4, size=H[i + 1]).astype(float)
            if not np.any(p) or not np.any(q):
                break
            Ws.append(np.outer(p, q))
        if len(Ws) != len(H) - 1:
            continue
        P = Ws[0]
        for W in Ws[1:]:
            P = P @ W
        if np.linalg.matrix_rank(P, tol=1e-12) == 1:
            return Ws


def flat(Ws):
    return np.concatenate([W.ravel() for W in Ws])


def unflat(v, shapes):
    out, o = [], 0
    for s in shapes:
        n = s[0] * s[1]
        out.append(v[o:o + n].reshape(s)); o += n
    return out


def jac(Ws, X, eps=1e-7):
    """出力のパラメータ微分 (中心差分)。自己教師なので J がそのまま dg/dw。"""
    shapes = [W.shape for W in Ws]
    f0 = flat(Ws)

    def fwd(v):
        Ms = unflat(v, shapes)
        P = Ms[0]
        for M in Ms[1:]:
            P = P @ M
        return (P @ X.T).ravel()

    J = np.empty((fwd(f0).size, f0.size))
    for j in range(f0.size):
        a, b = f0.copy(), f0.copy()
        a[j] += eps; b[j] -= eps
        J[:, j] = (fwd(a) - fwd(b)) / (2 * eps)
    return J


def lam_hat(f, nbeta, gamma):
    """(★)。f は K のヘッセ行列の固有値。"""
    f = np.asarray(f, dtype=float)
    f = f[f > 0]
    return 0.5 * float(np.sum(nbeta * f / (nbeta * f + gamma)))


def main() -> int:
    H, n_data = (3, 3, 3), 24
    Ws0 = exact_rank1_dln(H)
    rng = np.random.default_rng(0)
    X = rng.integers(-4, 5, size=(n_data, H[-1])).astype(float)
    shapes = [W.shape for W in Ws0]
    d = sum(W.size for W in Ws0)

    u = rng.standard_normal(d)
    u /= np.linalg.norm(u)                       # 層から外れる方向 (一般)

    GAMMA = 1.0
    NBETAS = [1e1, 1e3, 1e5, 1e7, 1e9]

    print("=== λ の不連続性と λ̂ の有限スケール性 (DLN (3,3,3)、厳密な階数 1 の点から距離 t) ===")
    print(f"  d = {d}、データ {n_data} 点、γ = {GAMMA}")
    print("  厳密な階数 1 の点: rank J = 5 (測定済み)、参照 λ_DLN = 4、"
          "一般の点: rank J = 9、λ = 9/2")
    print()
    hdr = "  t        | rank J (公差 1e-6) | 小さい固有値 f (上位3)      | " + \
          " | ".join(f"λ̂ (nβ=1e{int(np.log10(nb))})" for nb in NBETAS)
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    for t in [0.0, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]:
        Ws = unflat(flat(Ws0) + t * u, shapes)
        J = jac(Ws, X)
        s = np.linalg.svd(J, compute_uv=False)
        f = 2.0 * s ** 2                          # K = sum g^2 のヘッセ行列
        rank = int((s > 1e-6 * s[0]).sum())
        small = " ".join(f"{x:.2e}" for x in sorted(f)[:3])
        lams = " | ".join(f"{lam_hat(f, nb, GAMMA):>14.3f}" for nb in NBETAS)
        print(f"  {t:<8.0e} | {rank:>18} | {small:>26} | {lams}")

    print()
    print("  読み方:")
    print("   * t = 0 では rank J = 5。少しでも外れると 9 に跳ぶ "
          "(λ は不連続、公差では捉えられない)。")
    print("   * λ̂ は t ではなく nβ·t²/γ で決まる。nβ·t² << γ なら層の値 "
          "(rank 5 → 5/2) を、>> γ なら一般の値 (rank 9 → 9/2) を返す。")
    print("   * つまり λ̂ は「公差 δ ~ √(γ/nβ) で見た λ」であり、"
          "極限 ε→0 の λ ではない。これが安定性の出どころ。")
    print("   * 層の真の λ は 4 で rank/2 = 5/2 ではないので、λ̂ は層の上でも "
          "3/2 だけ低く出る。§6.1 の負の誤差と整合する。")

    print()
    print("=== 交差点の確認: λ̂ が中間値 (5/2+9/2)/2 = 7/2 になる nβ ===")
    for t in [1e-4, 1e-3, 1e-2, 1e-1]:
        Ws = unflat(flat(Ws0) + t * u, shapes)
        s = np.linalg.svd(jac(Ws, X), compute_uv=False)
        f = 2.0 * s ** 2
        lo, hi, target = 1e0, 1e18, 3.5
        for _ in range(200):
            mid = np.sqrt(lo * hi)
            if lam_hat(f, mid, GAMMA) < target:
                lo = mid
            else:
                hi = mid
        nb = np.sqrt(lo * hi)
        print(f"  t = {t:.0e}: 交差 nβ ≈ {nb:.3e}、  nβ·t² = {nb*t*t:.3e}"
              f"  (γ = {GAMMA} と同程度なら予想どおり)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
