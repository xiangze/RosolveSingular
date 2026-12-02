r"""fix_f32.py — _torch_model の float32 汚染を直した点で解き直す。

`nn.Linear` は float32 で作られ、`copy_` が float64 を黙って落とし、
そのあとの `.double()` が丸め済みの値を昇格させる。結果、階数 k に射影した
因子が厳密には満階数になり (特異値 ~1e-8)、点が目的の層から外れる。

ここでは **先に .double() してから copy_ する**ビルダーで同じ点を作り、
lambda を比べる。
"""
from __future__ import annotations
import numpy as np
import torch                                                   # noqa: E402
import torch.nn as nn                                          # noqa: E402
from exp._harness_paths import stage_dln
from exp._harness_paths import lambda_dln
from exp._harness_paths import torch_local_rlct
from exp._harness_paths import disable_broken_pulp


def torch_model_f64(Ws):
    """float64 を保つビルダー: 先に dtype を上げてから重みを入れる。"""
    mods = []
    for W in reversed(Ws):
        lin = nn.Linear(W.shape[1], W.shape[0], bias=False).double()
        with torch.no_grad():
            lin.weight.copy_(torch.tensor(W, dtype=torch.float64))
        mods.append(lin)
    return nn.Sequential(*mods).double()


def factor_ranks(model):
    return [int(np.linalg.matrix_rank(p.detach().numpy(), tol=1e-12))
            for _, p in model.named_parameters()]


def solve(model, X):
    rep = torch_local_rlct(model, X, loss="regression",
                           params=[n for n, _ in model.named_parameters()],
                           max_vars=64, max_depth=12)
    L = rep.local
    return L


def main() -> int:
    disable_broken_pulp()
    SHAPES = [((2, 2, 2), 1), ((2, 3, 2), 1), ((3, 3, 3), 1), ((3, 2, 3), 1)]
    print("=== _torch_model の float32 汚染を直した効果 ===")
    print("  形状        k | 参照 lam | ビルダー | 因子の階数 | 正則 core | lam    | 判定")
    print("  " + "-" * 96)
    for H, k in SHAPES:
        rng = np.random.default_rng(0)
        Ws = [rng.standard_normal((H[i], H[i + 1])) for i in range(len(H) - 1)]
        Ws, diag = stage_dln.project_to_stratum(Ws, k)
        X = torch.tensor(stage_dln.make_data(24, H[-1], seed=7))
        lam_ref, th = lambda_dln(list(H), k)
        want = [k] * len(Ws)
        for nm, build in (("現状(f32)", stage_dln._torch_model),
                          ("修正(f64)", torch_model_f64)):
            model = build(Ws)
            fr = factor_ranks(model)
            try:
                L = solve(model, X)
                got = str(L.rlct)
                extra = f"{len(L.regular_vars):>4} {len(L.core_vars):>4}"
            except Exception as e:                            # noqa: BLE001
                got, extra = f"{type(e).__name__}", "   -    -"
            ok = (got == str(lam_ref))
            print(f"  {str(H):<11} {k} | {str(lam_ref):>8} | {nm} | "
                  f"{str(fr):>10} | {extra} | {got:>6} | "
                  f"{'**一致**' if ok else '不一致'}"
                  f"{'' if fr == want else '  <- 層から外れている'}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
