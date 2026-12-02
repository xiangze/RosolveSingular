r"""jac_rank.py — minimal=True の DLN 点でファイバー生成元のヤコビアン階数を測る

cap_soundness.py の _worker と**同じ**点を作り、
  g_{i,c}(w) = f_c(x_i; w) - f_c(x_i; theta)
のヤコビアン J(theta) の階数を数値で測る。

λ_reg = r/2 は「正則変数を r 本消した」の意味なので、
rank J(theta) < r なら λ_reg は過大。
"""
from __future__ import annotations
import numpy as np
from exp._harness_paths import stage_dln
from exp._harness_paths import lambda_dln


def build(H, k, seed=0, n_data=24):
    rng = np.random.default_rng(seed)
    Ws = [rng.standard_normal((H[i], H[i + 1])) for i in range(len(H) - 1)]
    Ws, diag = stage_dln.project_to_stratum(Ws, k)
    X = stage_dln.make_data(n_data, H[-1], seed=seed + 7)
    return Ws, diag, np.asarray(X)


def prod(Ws):
    M = Ws[0]
    for W in Ws[1:]:
        M = M @ W
    return M


def jac(Ws, X, eps=1e-6):
    """数値ヤコビアン: 行 = (データ点 i, 出力 c)、列 = 全パラメータ。"""
    shapes = [W.shape for W in Ws]
    flat0 = np.concatenate([W.ravel() for W in Ws])
    d = flat0.size

    def fwd(flat):
        out, o = [], 0
        for s in shapes:
            n = s[0] * s[1]
            out.append(flat[o:o + n].reshape(s)); o += n
        return (prod(out) @ X.T).ravel()          # (H0 * n_data,)

    y0 = fwd(flat0)
    J = np.empty((y0.size, d))
    for j in range(d):
        f = flat0.copy(); f[j] += eps
        fm = flat0.copy(); fm[j] -= eps
        J[:, j] = (fwd(f) - fwd(fm)) / (2 * eps)
    return J


def main() -> int:
    SHAPES = [((3, 3, 3), 1), ((3, 3, 3), 2), ((3, 2, 3), 1), ((3, 2, 3), 2),
              ((2, 2, 2), 1), ((2, 2, 2), 2), ((2, 3, 2), 1), ((2, 3, 2), 2)]
    # 解消器が報告した λ_reg / λ / core の本数 (cap_soundness.json より)
    REPORTED = {((3, 3, 3), 1): ("9/2", "9/2", 0), ((3, 3, 3), 2): ("9/2", "9/2", 0),
                ((3, 2, 3), 1): ("7/2", "5", 5), ((3, 2, 3), 2): ("7/2", "5", 5),
                ((2, 2, 2), 1): ("2", "2", 0), ((2, 2, 2), 2): ("2", "2", 0),
                ((2, 3, 2), 1): ("2", "2", 0), ((2, 3, 2), 2): ("2", "2", 0)}
    print("=== minimal=True の DLN 点での rank J(theta) ===")
    print("  rank J = r なら正則部分で消せるのは高々 r 本 => lam_reg <= r/2")
    print()
    print("  形状        k | d  | 生成元 | rank J | rank J / 2 | lam_reg(報告) "
          "| core | lam(報告) | lam_dln | 判定")
    print("  " + "-" * 118)
    for H, k in SHAPES:
        Ws, diag, X = build(list(H), k)
        J = jac(Ws, X)
        sv = np.linalg.svd(J, compute_uv=False)
        tol = max(J.shape) * np.finfo(float).eps * sv[0]
        r = int((sv > max(tol, 1e-7 * sv[0])).sum())
        d = sum(W.size for W in Ws)
        lam_x, th_x = lambda_dln(list(H), k)
        lr, lam_rep, ncore = REPORTED[(H, k)]
        import sympy as sp
        over = sp.Rational(lr) > sp.Rational(r, 2)
        print(f"  {str(H):<11} {k} | {d:<2} | {J.shape[0]:>6} | {r:>6} | "
              f"{sp.Rational(r,2)!s:>10} | {lr:>13} | {ncore:>4} | "
              f"{lam_rep:>9} | {str(lam_x):>7} | "
              f"{'**lam_reg が不可能**' if over else 'ok'}"
              f"{'' if diag['minimal'] else '  (minimal=False!)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
