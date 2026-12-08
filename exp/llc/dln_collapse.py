r"""dln_collapse.py — 解消データから作った nβ_eff = nβ/γ^e でデータ崩落を見る

主張
----
`dln_weights.py` が解消データ (k_j, h_j, φ) から core の指数

    e = Σ_j k_j / (2 min_i deg φ_i)

を与える。H=(2,2,2), k=1 の厳密な階数 1 の点では **e = 2**。
一方、正則方向は 2 次なので (★) で厳密に扱える:

    λ̂_reg(nβ, γ) = (1/2) Σ_i nβ f_i / (nβ f_i + γ)

したがって予測は

    λ̂_total(nβ, γ) − λ̂_reg(nβ, γ)  =  (nβ/γ^e だけの関数)

これは**データ崩落の検定**なので、漸近値に届いていなくても判定できる。
さらに指数 e をデータから当てはめて、解消が与える 2 と比べられる。

比較のため e = 1 (単純に nβ/γ) と e = 3 も評価する。

注意
----
γ を小さくすると事後分布の幅 1/√γ が大きくなり、局所解析の前提
(θ* の近傍) を外れる。平均 ‖w−w*‖ を診断として出す。
"""
from __future__ import annotations
import argparse
import json
import time
import numpy as np
import torch


from exp.llc.llc_batched import (param_jac, rank1_pm1_teacher,          # noqa: E402
                         tight_frame_data)


def lam_reg_star(f, nbeta, gamma):
    """(★): K が 2 次の方向からの寄与。f は正規化後の非ゼロ固有値。"""
    f = np.asarray(f, dtype=float)
    return 0.5 * float(np.sum(nbeta * f / (nbeta * f + gamma)))


def run_grid(Ws0, Xn, grid, *, stab, steps, burnin, chains, seed=0,
             device="cpu", progress=False):
    """grid = [(nbeta, gamma), ...] を 1 バッチで回す。"""
    dev = torch.device(device)
    shapes = [W.shape for W in Ws0]
    X = torch.tensor(Xn, dtype=torch.float64, device=dev)

    s0 = np.linalg.svd(param_jac(Ws0, Xn), compute_uv=False)
    cnorm = float(2.0 * s0[0] ** 2)
    f_nz = (2.0 * s0 ** 2 / cnorm)[s0 > 1e-9 * s0[0]]

    C = len(grid) * chains
    params = [torch.tensor(np.stack([Ws0[li]] * C, axis=0),
                           dtype=torch.float64, device=dev,
                           requires_grad=True)
              for li in range(len(shapes))]
    w0 = [p.detach().clone() for p in params]
    nb = torch.tensor([grid[i // chains][0] for i in range(C)],
                      dtype=torch.float64, device=dev).view(C, 1, 1)
    gm = torch.tensor([grid[i // chains][1] for i in range(C)],
                      dtype=torch.float64, device=dev).view(C, 1, 1)
    lr = stab * 2.0 / (nb + gm)          # f_max は正規化後 1.0

    def forward(ps):
        P = ps[0]
        for W in ps[1:]:
            P = torch.bmm(P, W)
        return torch.einsum("cij,nj->cni", P, X)

    with torch.no_grad():
        Y = forward(w0).clone()

    def loss_per_chain(ps):
        r = forward(ps) - Y
        return 0.5 * (r ** 2).sum(dim=2).mean(dim=1) / cnorm

    torch.manual_seed(seed)
    acc = torch.zeros(C, dtype=torch.float64, device=dev)
    dist = torch.zeros(C, dtype=torch.float64, device=dev)
    n_acc = 0
    t0 = time.time()
    for step in range(burnin + steps):
        L = loss_per_chain(params)
        grads = torch.autograd.grad(L.sum(), params)
        with torch.no_grad():
            for p, g, w in zip(params, grads, w0):
                p.add_(-0.5 * lr * (nb * g + gm * (p - w))
                       + torch.sqrt(lr) * torch.randn_like(p))
        if step >= burnin:
            acc += L.detach()
            with torch.no_grad():
                d2 = sum(((p - w) ** 2).sum(dim=(1, 2))
                         for p, w in zip(params, w0))
                dist += torch.sqrt(d2)
            n_acc += 1
        if progress and step % max(1, (burnin + steps) // 5) == 0:
            print(f"      step {step}/{burnin + steps} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    nbarr = np.array([grid[i // chains][0] for i in range(C)])
    lam = (nbarr * (acc / max(1, n_acc)).cpu().numpy()).reshape(len(grid),
                                                               chains)
    dd = (dist / max(1, n_acc)).cpu().numpy().reshape(len(grid), chains)
    return lam, dd, f_nz, cnorm, time.time() - t0


def collapse_rms(xs, ys, deg: int = 3) -> float:
    """崩落の良さ: deg 次多項式で当てはめた残差の RMS。小さいほど良い。

    **自由な補間を使ってはいけない。** 一般の e では x が重複しないので
    補間が全点を通り、どんな e でも RMS = 0 になる (一度やって誤った)。
    制限したモデルで当てはめることで、e がばらつかせる点を罰する。
    単項イデアル (真の e = k が既知、λ̂ は厳密) で検証済み:
    k=2 -> 当てはめ 1.98、k=3 -> 2.95。
    """
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    # 点が少ないときは次数を落とす (ただし 1 次未満にはしない)。
    deg = min(deg, len(xs) - 2)
    if deg < 1:
        return np.inf
    V = np.vander(xs, deg + 1)
    c, *_ = np.linalg.lstsq(V, ys, rcond=None)
    return float(np.sqrt(np.mean((ys - V @ c) ** 2)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", default="2-2-2")
    ap.add_argument("--n-data", type=int, default=16)
    ap.add_argument("--gammas", type=float, nargs="+",
                    default=[1.0, 2.0, 4.0, 8.0, 16.0],
                    help="局所性を保つには γ を**上げる**。下げると事後分布の"
                         "幅 1/√γ が ‖w*‖ を超えて他の層に当たる")
    ap.add_argument("--locality", type=float, default=0.5,
                    help="平均‖w−w*‖/‖w*‖ がこれを超える点は局所でないので除く")
    ap.add_argument("--effs", type=float, nargs="+",
                    default=[1e2, 1e3, 1e4, 1e5])
    ap.add_argument("--e-true", type=float, default=2.0,
                    help="解消データが与える指数 (dln_weights.py の出力)")
    ap.add_argument("--stab", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=2000000)
    ap.add_argument("--burnin", type=int, default=500000)
    ap.add_argument("--chains", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0,
                    help="独立な再現のため。誤差棒の検証には"
                         "seed を変えて同じ値が出るかを見る")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--out", default="dln_collapse.json")
    a = ap.parse_args()
    if a.device == "cpu":
        torch.set_num_threads(2)

    H = tuple(int(x) for x in a.H.split("-"))
    Ws0 = rank1_pm1_teacher(H)
    Xn = tight_frame_data(H[-1], a.n_data)

    # nβ = nβ_eff · γ^e で格子を作る (e は解消データの値)
    grid = [(eff * g ** a.e_true, g) for g in a.gammas for eff in a.effs]
    grid = [(nb, g) for nb, g in grid if nb > 1e-6]

    print("=== 解消データから作った nβ_eff = nβ/γ^e でのデータ崩落 ===")
    print(f"  H={H}, データ {a.n_data} 点、解消が与える e = {a.e_true}")
    print(f"  格子 {len(grid)} 点 × チェーン {a.chains}、{a.steps} 歩")
    need = max(nb / (4 * a.stab * g) for nb, g in grid)
    print(f"  必要歩数の目安 max nβ/(4·stab·γ) = {need:.1e}"
          f"{'  **不足**' if a.steps < need else ''}")

    lam, dd, f_nz, cnorm, el = run_grid(
        Ws0, Xn, grid, stab=a.stab, steps=a.steps, burnin=a.burnin,
        chains=a.chains, seed=a.seed, device=a.device,
        progress=a.progress)
    print(f"  正規化 f_max={cnorm:.1f}、非ゼロ固有値 {len(f_nz)} 本 "
          f"-> λ_reg(漸近) = {len(f_nz) / 2}、{el:.0f} 秒\n")

    rows = []
    w_norm = float(np.sqrt(sum((W ** 2).sum() for W in Ws0)))
    print(f"  ‖w*‖ = {w_norm:.3f}、局所性の閾値 "
          f"平均‖w−w*‖/‖w*‖ <= {a.locality}\n")
    print("  γ      | nβ        | nβ_eff   | λ̂ (±sd)          | λ̂_reg(★) | "
          "残差 = λ̂−λ̂_reg | ‖w−w*‖/‖w*‖ | 局所")
    print("  " + "-" * 116)
    for i, (nb, g) in enumerate(grid):
        v = lam[i]; ok = np.isfinite(v)
        if not ok.any():
            print(f"  {g:<6g} | {nb:<9.2e} | 発散")
            continue
        mu, sd = float(v[ok].mean()), float(v[ok].std(ddof=1))
        lr_ = lam_reg_star(f_nz, nb, g)
        eff = nb / g ** a.e_true
        res = mu - lr_
        rel = float(dd[i][ok].mean()) / w_norm
        loc = rel <= a.locality
        rows.append(dict(gamma=g, nbeta=nb, eff=eff, lam_hat=mu, sd=sd,
                         lam_reg=lr_, resid=res, rel_dist=rel, local=loc))
        print(f"  {g:<6g} | {nb:<9.2e} | {eff:<8.1e} | "
              f"{mu:7.4f} ± {sd:6.4f} | {lr_:8.4f} | {res:15.4f} | "
              f"{rel:12.3f} | {'o' if loc else '**外**'}")

    use = [r for r in rows if r["local"]]
    print(f"\n=== 指数 e を当てはめる (局所な {len(use)}/{len(rows)} 点のみ) ===")
    if len({r["gamma"] for r in use}) < 2:
        print("  **局所な γ が 1 種類しかないので崩落の検定ができない。**")
        print("  γ を上げる (事後分布を狭くする) か、‖w*‖ を大きくすること。")
        best_e, best = float("nan"), float("nan")
    else:
        deg_used = min(3, len(use) - 2)
        print(f"  e     | 崩落の残差 RMS ({deg_used} 次多項式で当てはめ、"
              f"{len(use)} 点)")
        print("  " + "-" * 48)
        xs_of = lambda e: [np.log10(r["nbeta"]) - e * np.log10(r["gamma"])
                           for r in use]
        ys = [r["resid"] for r in use]
        for e in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
            mark = "  <- 解消データの値" if abs(e - a.e_true) < 1e-9 else ""
            print(f"  {e:<5.2f} | {collapse_rms(xs_of(e), ys):.5f}{mark}")
        best, best_e = min(((collapse_rms(xs_of(e), ys), e)
                            for e in np.arange(0.25, 4.001, 0.01)),
                           key=lambda t: t[0])
        print(f"\n  当てはめた e = {best_e:.2f} (RMS {best:.5f})、"
              f"解消データの値 = {a.e_true}")
        print(f"  => {'**一致**' if abs(best_e - a.e_true) <= 0.25 else '不一致'}")

    if a.out:
        with open(a.out, "w") as fh:
            json.dump(dict(H=list(H), e_true=a.e_true, e_fit=float(best_e),
                           rms=float(best), stab=a.stab, steps=a.steps,
                           burnin=a.burnin, chains=a.chains,
                           f_nz=[float(x) for x in f_nz], rows=rows), fh,
                      ensure_ascii=False, indent=2)
        print(f"\n  -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
