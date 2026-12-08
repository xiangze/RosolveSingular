r"""dln_mlaw.py — λ̂ ≈ λ − (m−1)/log(nβ) を DLN 族で検証する

狙い
----
`llc_exact.py` で裸の単項イデアル `<x_1...x_k>` について、λ̂ の**定義**が

    λ̂(nβ) ≈ λ − (m−1)/log(nβ)

に従うことを確認した ((λ−λ̂)·log(nβ) が m=2 で 0.925、m=3 で 1.795、
比が 1.941 → 2)。これが DLN 族でも立つかを SGLD で見る。

DLN には**同じ λ で m だけ違う対**がある:

    (2,2,2)   k=1 :  λ = 2, θ = 2   -> (m−1) = 1
    (2,2,2,2) k=1 :  λ = 2, θ = 3   -> (m−1) = 2
    (3,3,3)   k=1 :  λ = 4, θ = 1   -> (m−1) = 0   (対照)

上二つが λ を固定して m だけ変える対。三つ目は補正ゼロの対照で、
しかも λ_reg = 5/2 < λ = 4 なので「λ̂ が λ_core を拾うか」も同時に見える。

θ\* は厳密に階数 1 (±1 ベクトルの外積)、データは tight frame
(X^T X = c I) にして条件数を詰める。t = 0、つまり層のちょうど上で測る。

歩数予算
--------
最遅方向の緩和は T ≈ nβ/(4·stab·γ)。stab=0.05, γ=1 なら T ≈ 5·nβ。
"""
from __future__ import annotations
import argparse
import json
import time
import numpy as np
import torch


from exp.llc.llc_batched import (param_jac, rank1_pm1_teacher,          # noqa: E402
                         tight_frame_data)
from exp._harness_paths import lambda_dln

SHAPES = [((2, 2, 2), 16), ((2, 2, 2, 2), 16), ((3, 3, 3), 24)]


def batched_sgld(Ws0, Xn, nbetas, *, gamma, stab, steps, burnin, chains,
                 seed=0, device="cpu", progress=False):
    """nβ ごとに chains 本のチェーンを 1 バッチで回し、λ̂ を返す。"""
    dev = torch.device(device)
    shapes = [W.shape for W in Ws0]
    X = torch.tensor(Xn, dtype=torch.float64, device=dev)

    J0 = param_jac(Ws0, Xn)
    s0 = np.linalg.svd(J0, compute_uv=False)
    cnorm = float(2.0 * s0[0] ** 2)
    nz0 = int((s0 > 1e-9 * s0[0]).sum())

    C = len(nbetas) * chains
    params = []
    for li, s in enumerate(shapes):
        params.append(torch.tensor(np.stack([Ws0[li]] * C, axis=0),
                                   dtype=torch.float64, device=dev,
                                   requires_grad=True))
    w0 = [p.detach().clone() for p in params]
    nb_vec = torch.tensor([nbetas[i // chains] for i in range(C)],
                          dtype=torch.float64, device=dev).view(C, 1, 1)
    # f_max は正規化後 1.0 なので ε = stab·2/(nβ + γ)
    lr_vec = (stab * 2.0 / (nb_vec + gamma))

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
    acc1 = torch.zeros(C, dtype=torch.float64, device=dev)
    acc2 = torch.zeros(C, dtype=torch.float64, device=dev)
    n_acc = n1 = n2 = 0
    half = burnin + steps // 2
    t0 = time.time()
    for step in range(burnin + steps):
        L = loss_per_chain(params)
        grads = torch.autograd.grad(L.sum(), params)
        with torch.no_grad():
            for p, g, w in zip(params, grads, w0):
                drift = nb_vec * g + gamma * (p - w)
                p.add_(-0.5 * lr_vec * drift
                       + torch.sqrt(lr_vec) * torch.randn_like(p))
        if step >= burnin:
            acc += L.detach(); n_acc += 1
            if step < half:
                acc1 += L.detach(); n1 += 1
            else:
                acc2 += L.detach(); n2 += 1
        if progress and step % max(1, (burnin + steps) // 5) == 0:
            print(f"      step {step}/{burnin + steps} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    nbarr = np.array([nbetas[i // chains] for i in range(C)])
    lam = (nbarr * (acc / max(1, n_acc)).cpu().numpy()).reshape(len(nbetas),
                                                               chains)
    h1 = (nbarr * (acc1 / max(1, n1)).cpu().numpy()).reshape(len(nbetas),
                                                             chains)
    h2 = (nbarr * (acc2 / max(1, n2)).cpu().numpy()).reshape(len(nbetas),
                                                             chains)
    return lam, h1.mean(axis=1), h2.mean(axis=1), cnorm, nz0, \
        time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nbetas", type=float, nargs="+",
                    default=[1e2, 1e3, 1e4, 1e5])
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--stab", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=1500000)
    ap.add_argument("--burnin", type=int, default=500000)
    ap.add_argument("--chains", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--shapes", default="",
                    help="'2-2-2-2' の形で形状を絞る (既定は 3 つ全部)")
    ap.add_argument("--out", default="dln_mlaw.json")
    a = ap.parse_args()
    if a.device == "cpu":
        torch.set_num_threads(2)

    need = max(a.nbetas) / (4 * a.stab * a.gamma)
    print("=== λ̂ ≈ λ − (m−1)/log(nβ) を DLN 族で検証 (t=0、層のちょうど上) ===")
    print(f"  γ={a.gamma}, stab={a.stab}, チェーン {a.chains}, "
          f"{a.steps} 歩 (burnin {a.burnin})")
    print(f"  必要歩数の目安 T ≈ nβ_max/(4·stab·γ) = {need:.1e}"
          f"{'  **不足**' if a.steps < need else ''}")
    print()

    shapes = SHAPES
    if a.shapes:
        want = {tuple(int(x) for x in tok.split("-"))
                for tok in a.shapes.split(",")}
        shapes = [(H, n) for H, n in SHAPES if H in want]
        if not shapes:
            print(f"  形状 {want} は SHAPES に無い")
            return 1

    out = []
    for H, n_data in shapes:
        lam_ref, th_ref = lambda_dln(list(H), 1)
        Ws0 = rank1_pm1_teacher(H)
        Xn = tight_frame_data(H[-1], n_data)
        d = sum(W.size for W in Ws0)
        print(f"--- H={H}, k=1, d={d}, データ {n_data} 点: "
              f"参照 λ={lam_ref}, θ={th_ref} -> (m−1)={th_ref - 1}")
        lam, h1, h2, cnorm, nz0, el = batched_sgld(
            Ws0, Xn, a.nbetas, gamma=a.gamma, stab=a.stab, steps=a.steps,
            burnin=a.burnin, chains=a.chains, device=a.device,
            progress=a.progress)
        print(f"    正規化 f_max={cnorm:.1f} (物理 nβ は表の {cnorm:.0f} 倍)、"
              f"rank J(0)={nz0} -> λ_reg={nz0 / 2}、{el:.0f} 秒")
        print(f"    nβ      | log nβ | λ̂ (平均 ± sd)     | 前半→後半 | "
              f"(λ−λ̂)·log nβ  [目標 {th_ref - 1}]")
        print("    " + "-" * 92)
        for i, nb in enumerate(a.nbetas):
            v = lam[i]; ok = np.isfinite(v)
            if not ok.any():
                print(f"    {nb:<7.0e} | 発散")
                continue
            mu = float(v[ok].mean())
            sd = float(v[ok].std(ddof=1)) if ok.sum() > 1 else 0.0
            stat = (float(lam_ref) - mu) * np.log(nb)
            print(f"    {nb:<7.0e} | {np.log(nb):6.2f} | {mu:8.4f} ± {sd:6.4f} "
                  f"| {h1[i]:6.3f}→{h2[i]:6.3f} | {stat:14.4f}")
            out.append(dict(H=list(H), lam_ref=str(lam_ref), theta=int(th_ref),
                            nbeta=nb, lam_hat=mu, sd=sd,
                            stat=float(stat), lam_reg=nz0 / 2,
                            cnorm=cnorm, half1=float(h1[i]),
                            half2=float(h2[i])))
        print()

    print("=== 読み方 ===")
    print("  (2,2,2) と (2,2,2,2) は λ=2 が共通で m だけ 2→3。")
    print("  (λ−λ̂)·log nβ がそれぞれ 1 と 2 に向かえば法則が DLN でも成立。")
    print("  (3,3,3) は (m−1)=0 かつ λ_reg=5/2 < λ=4 なので、"
          "λ̂ が 4 に向かえば λ_core を拾っている証拠になる。")
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(dict(gamma=a.gamma, stab=a.stab, steps=a.steps,
                           burnin=a.burnin, chains=a.chains, rows=out), fh,
                      ensure_ascii=False, indent=2)
        print(f"\n  -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
