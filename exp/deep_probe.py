r"""deep_probe.py — 厳密な DLN 点で max_depth を下げて解消を通す

なぜ健全か
----------
λ = min over 全チャート min_j (h_j+1)/k_j。`max_depth` を下げると解ける
チャートが減るが、**解けた部分集合の最小は全体の最小以上**なので

    λ <= (解けたチャートでの最小)

が成り立つ。つまり打ち切った解消は**健全な上界**を与える。

既知の数値 (H=(3,3,3), k=1、厳密に階数 1 の θ*)
-----------------------------------------------
    λ_reg = 5/2 (= rank J(0)/2、確定)
    core 13 変数 / 生成元 4 本、rank J(0) = 0、generic rank = 4
    健全な上界: Krull g/2 = 2、codim/2 = 2、Newton/τ = 3 (緩い)
    解消器が max_depth=12 で返した λ_core = 3  (上界 2 を超えるので棄却済み)
    参照から逆算した真値 λ_core = 3/2  (λ = 4)
"""
from __future__ import annotations
import argparse
import time
import numpy as np
import sympy as sp



def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", default="3-3-3")
    ap.add_argument("--n-data", type=int, default=24)
    ap.add_argument("--max-depth", type=int, required=True)
    ap.add_argument("--max-vars", type=int, default=64)
    a = ap.parse_args()

    import torch
    import torch.nn as nn
    from exp.core_probe import build_exact_dln
    from exp._harness_paths import torch_local_rlct
    from exp._harness_paths import lambda_dln
    from exp._harness_paths import disable_broken_pulp
    disable_broken_pulp()

    H = tuple(int(x) for x in a.H.split("-"))
    Ws, Xn = build_exact_dln(H, a.n_data)
    mods = []
    for W in reversed(Ws):
        lin = nn.Linear(W.shape[1], W.shape[0], bias=False).double()
        with torch.no_grad():
            lin.weight.copy_(torch.tensor(np.asarray(W, dtype=float)))
        mods.append(lin)
    model = nn.Sequential(*mods).double()
    X = torch.tensor(Xn, dtype=torch.float64)
    lam_ref, th = lambda_dln(list(H), 1)

    t0 = time.time()
    rep = torch_local_rlct(model, X, loss="regression",
                           params=[n for n, _ in model.named_parameters()],
                           max_vars=a.max_vars, max_depth=a.max_depth)
    L = rep.local
    el = time.time() - t0
    print(f"max_depth={a.max_depth}  {el:.1f}s  "
          f"λ={L.rlct} (λ_reg {L.lam_regular} + λ_core {L.lam_core})  "
          f"m={L.multiplicity}  core {len(L.core_vars)}変数/"
          f"{len(L.core_gens)}生成元  参照 {lam_ref}")
    res = L.resolution
    if res is not None:
        ch = getattr(res, "charts", None) or getattr(res, "nodes", None) or {}
        ch = list(ch.values()) if isinstance(ch, dict) else list(ch)
        done = [c for c in ch if c.closed is not None]
        print(f"  チャート {len(ch)} 個、うち閉じた {len(done)} 個")
        vals = []
        for c in done:
            cand = [sp.Rational(h + 1, k)
                    for k, h in zip(c.k, c.h) if k > 0]
            if cand:
                vals.append(min(cand))
        if vals:
            print(f"  閉じたチャートでの最小 = {min(vals)} "
                  f"-> 健全な上界 λ_core <= {min(vals)}、"
                  f"λ <= {sp.Rational(L.lam_regular) + min(vals)}")
        sts = {}
        for c in ch:
            k = getattr(c, "status", None) or (
                "closed" if c.closed is not None else "open")
            sts[k] = sts.get(k, 0) + 1
        print(f"  チャートの状態: {sts}")
    else:
        print("  解消データなし")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
