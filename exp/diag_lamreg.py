r"""diag_lamreg.py — lam_reg の出どころを一つのプロセスで突き合わせる

測るもの
--------
(a) パイプラインが報告する内訳: 自由 / ゲージ / 正則 / core の各本数と
    lam_regular, lam_core, lam。
(b) 同じ theta* における**パラメータに関する**出力ヤコビアン
      J[(i,c), p] = d f_c(x_i; w) / d w_p   at w = theta*
    の階数。ファイバーイデアルの生成元は g_{i,c}(w) = f_c(x_i;w) - f_c(x_i;theta*)
    なので、この J がそのままイデアルの原点でのヤコビアンである。

主張したい不等式
----------------
`_eliminate_regular` は「d g / d v が原点で非零」な生成元 1 本で変数 1 本を
消し、代入は A(0) != 0 ゆえ原点近傍の解析的座標変換である。座標変換は
イデアルのヤコビアンの階数を変えず、消去 1 回で階数はちょうど 1 減る。
よって

    (消去した正則変数の本数)  <=  rank J(0),   つまり  lam_reg <= rank J(0)/2.

自由方向は J の零列、ゲージ方向は J の核に入るので、どちらも階数を変えない。
この不等式が破れていれば `_eliminate_regular` かその上流の欠陥である。
"""
from __future__ import annotations
import sys
import numpy as np

REPO = "/home/claude/repo/rs"
sys.path.insert(0, REPO)


def param_jacobian_rank(model, X):
    """theta* における出力のパラメータ微分の階数 (autograd、厳密な微分)。"""
    import torch
    names = [n for n, _ in model.named_parameters()]
    params = [p for _, p in model.named_parameters()]
    rows = []
    y = model(X).reshape(-1)                      # (n_data * out,)
    for j in range(y.numel()):
        gs = torch.autograd.grad(y[j], params, retain_graph=True,
                                 allow_unused=True)
        row = []
        for p, g in zip(params, gs):
            row.append(np.zeros(p.numel()) if g is None
                       else g.detach().reshape(-1).numpy())
        rows.append(np.concatenate(row))
    J = np.asarray(rows)
    sv = np.linalg.svd(J, compute_uv=False)
    tol = max(J.shape) * np.finfo(float).eps * sv[0]
    rank = int((sv > max(tol, 1e-9 * sv[0])).sum())
    return J, rank, names


def main() -> int:
    import torch
    import sympy as sp
    from exp._harness_paths import disable_broken_pulp
    from exp._harness_paths import lambda_dln
    disable_broken_pulp()
    from exp._harness_paths import stage_dln
    from exp._harness_paths import torch_local_rlct

    SHAPES = [((2, 2, 2), 1), ((2, 3, 2), 1), ((3, 3, 3), 1)]
    SEED, N_DATA = 0, 24

    print("=== lam_reg の出どころ (DLN, minimal=True の点) ===")
    print("  不等式: 消去した正則変数の本数 <= rank J(0)、"
          "すなわち lam_reg <= rank J(0)/2")
    print()
    print("  形状        k | d  | 生成元 | rank J(0) | 自由 ゲージ 正則 core | "
          "lam_reg | rank/2 | 判定            | lam   | 参照")
    print("  " + "-" * 128)

    for H, k in SHAPES:
        rng = np.random.default_rng(SEED)
        Ws = [rng.standard_normal((H[i], H[i + 1])) for i in range(len(H) - 1)]
        Ws, diag = stage_dln.project_to_stratum(Ws, k)
        model = stage_dln._torch_model(Ws)
        X = torch.tensor(stage_dln.make_data(N_DATA, H[-1], seed=SEED + 7))

        J, rank, names = param_jacobian_rank(model, X)
        rep = torch_local_rlct(model, X, loss="regression", params=names,
                               max_vars=64, max_depth=12)
        L = rep.local
        n_reg = len(L.regular_vars)
        d = sum(p.numel() for p in model.parameters())
        lam_ref, th_ref = lambda_dln(list(H), k)

        ok = n_reg <= rank
        print(f"  {str(H):<11} {k} | {d:<2} | {J.shape[0]:>6} | {rank:>9} | "
              f"{len(L.free_vars):>4} {len(L.gauge_fixed):>5} {n_reg:>4} "
              f"{len(L.core_vars):>4} | {str(L.lam_regular):>7} | "
              f"{str(sp.Rational(rank, 2)):>6} | "
              f"{'ok' if ok else '**不等式が破れている**':<15} | "
              f"{str(L.rlct):>5} | {str(lam_ref):>4}"
              + ("" if diag["minimal"] else "  (minimal=False!)"))
        if not ok:
            print(f"      -> 消去 {n_reg} 本 > rank {rank}。"
                  f"消去された変数: {[str(v) for v in L.regular_vars]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
