r"""dln_weights.py — 解消データ (k_j, h_j, φ) から nβ_eff の指数を構成する

理屈
----
チャート内で K = Π y_j^{2k_j} × 単元、|det Dφ| = |v| Π y_j^{h_j}。
一方 γ による局所化は**元の座標**での `γ‖w − w*‖²/2` なので、チャートでは
`γ‖φ(y)‖²/2`。一様スケール y → y/γ^{1/D_γ} を当てると

    D_K = Σ_j k_j                (K の一様次数。k_j は K 自身の指数)
    D_γ = 2 min_i deg φ_i        (γ 項の最低次数; 原点近傍で支配的)

    γ 項 -> O(1)、  nβ K -> (nβ / γ^{D_K/D_γ}) K

よって

    nβ_eff = nβ / γ^e,     e = D_K/D_γ = Σ_j k_j / (2 min_i deg φ_i)

検算: 単項イデアル `<x_1...x_k>` は φ = 恒等 (min deg = 1)、k_j = 1 が k 本で
k_j = 2 が k 本で Σk_j = 2k、よって e = 2k/2 = k。実測の `λ̂ = f(nβ/γ^k)` と一致する。

出力
----
最小を達成するチャートについて (k_j, h_j, φ の最低次数, e) を出す。
複数のチャートが最小を達成する場合 (m > 1) は全部出す。
"""
from __future__ import annotations
import argparse
import numpy as np
import sympy as sp



def min_phi_degree(chart) -> int:
    """φ の成分の最低全次数。原点近傍で γ 項を支配する。"""
    degs = []
    for _w, expr in (chart.phi or {}).items():
        e = sp.expand(expr)
        if e == 0:
            continue
        p = sp.Poly(e, *sorted(e.free_symbols, key=str)) if e.free_symbols \
            else None
        if p is None:
            continue
        degs.append(min(sum(mon) for mon in p.monoms()))
    return min(degs) if degs else 1


def chart_lambda(chart):
    """min_j (h_j+1)/(2k_j) と達成する添字。"""
    # 規約: コード (resolve_singularity.py:26) は λ = min_j (h_j+1)/k_j。
    # k_j は K 自身の指数 (K = Π y^{k_j} × 単元)。単項イデアル
    # K = (Πx)² では k_j = 2、h_j = 0 で λ = 1/2 となり整合する。
    cands = [(sp.Rational(h + 1, k), j)
             for j, (k, h) in enumerate(zip(chart.k, chart.h)) if k > 0]
    if not cands:
        return None, []
    lam = min(c[0] for c in cands)
    return lam, [j for v, j in cands if v == lam]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", default="2-2-2")
    ap.add_argument("--n-data", type=int, default=16)
    ap.add_argument("--max-depth", type=int, default=10)
    a = ap.parse_args()

    import torch
    from exp.llc.llc_batched import rank1_pm1_teacher, tight_frame_data
    from exp._harness_paths import torch_local_rlct
    from exp._harness_paths import lambda_dln
    from exp._harness_paths import disable_broken_pulp
    disable_broken_pulp()

    H = tuple(int(x) for x in a.H.split("-"))
    Ws = rank1_pm1_teacher(H)
    Xn = tight_frame_data(H[-1], a.n_data)
    import torch.nn as nn
    mods = []
    for W in reversed(Ws):
        lin = nn.Linear(W.shape[1], W.shape[0], bias=False).double()
        with torch.no_grad():
            lin.weight.copy_(torch.tensor(np.asarray(W, dtype=float)))
        mods.append(lin)
    model = nn.Sequential(*mods).double()
    X = torch.tensor(Xn, dtype=torch.float64)

    lam_ref, th_ref = lambda_dln(list(H), 1)
    print(f"=== H={H}, k=1, 厳密に階数 1 の点 ===")
    print(f"  参照 λ_DLN = {lam_ref}, θ = {th_ref}")

    rep = torch_local_rlct(model, X, loss="regression",
                           params=[n for n, _ in model.named_parameters()],
                           max_vars=64, max_depth=a.max_depth)
    L = rep.local
    print(f"  λ = {L.rlct} (λ_reg {L.lam_regular} + λ_core {L.lam_core}), "
          f"m = {L.multiplicity} (m_core {L.m_core})")
    print(f"  自由 {len(L.free_vars)} ゲージ {len(L.gauge_fixed)} "
          f"正則 {len(L.regular_vars)} core {len(L.core_vars)}")

    res = L.resolution
    if res is None:
        print("\n  **解消データが無い** (core が空か、fast path で確定した)。")
        print("  この場合 K は正則方向だけなので D_K/D_γ = 1、nβ_eff = nβ/γ。")
        return 0

    charts = getattr(res, "charts", None) or getattr(res, "nodes", None) or {}
    if isinstance(charts, dict):
        charts = list(charts.values())
    print(f"\n  チャート {len(charts)} 個")

    rows = []
    for c in charts:
        if getattr(c, "status", "") not in ("resolved",) and \
           not getattr(c, "resolved", False) and c.closed is None:
            continue
        lam_c, J = chart_lambda(c)
        if lam_c is None:
            continue
        sk = sum(c.k)
        md = min_phi_degree(c)
        e = sp.Rational(sk, 2 * md)   # e = Σk_j / (2 min deg φ)
        rows.append((getattr(c, "name", "?"), lam_c, J, list(c.k), list(c.h),
                     sk, md, e))

    if not rows:
        print("  解消済みチャートが取れなかった。status を確認:")
        for c in charts[:10]:
            print(f"    {getattr(c,'name','?')}: status="
                  f"{getattr(c,'status','?')} resolved="
                  f"{getattr(c,'resolved','?')} closed={c.closed}")
        return 1

    lam_min = min(r[1] for r in rows)
    print(f"\n  チャートごとの λ の最小 = {lam_min} "
          f"(core の λ として {L.lam_core} と比較)")
    print("  名前            | λ_chart | 達成 j | k_j        | h_j        | "
          "Σk_j | min deg φ | e = Σk/(2·mindeg)")
    print("  " + "-" * 110)
    for name, lam_c, J, k, h, sk, md, e in sorted(rows, key=lambda r: r[1]):
        mark = " <-- 最小" if lam_c == lam_min else ""
        print(f"  {str(name)[:15]:<15} | {str(lam_c):>7} | {str(J):>6} | "
              f"{str(k)[:10]:>10} | {str(h)[:10]:>10} | {sk:>4} | "
              f"{md:>9} | {str(e):>13}{mark}")

    es = sorted({r[7] for r in rows if r[1] == lam_min})
    print(f"\n  最小を達成するチャートの e = {[str(x) for x in es]}")
    if len(es) == 1:
        print(f"  => core の有効標本数は  nβ_eff = nβ / γ^{es[0]}")
        print(f"     (正則部分は (★) で別に扱う: nβ_eff,reg = nβ/γ)")
    else:
        print("  => 最小を達成するチャートで e が一致しない。"
              "単一の nβ_eff は存在せず、項ごとに違う指数を持つ。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
