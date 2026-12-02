r"""llc_sgld.py — λ̂ を実測し、分解能則と λ_core の扱いを点検する

何を測るか
----------
(A) 裸のイデアル `<ab>`, `<abc>`: λ = 1/2、λ_reg = 0、λ_core = 1/2。
    `K` は斉次なので全スケールで指数が 1/2。したがって
    **λ̂ ≈ 1/2 なら「λ̂ は λ_core を取りこぼす」という予想は誤り**。
    (昨日 (★) が層の上で rank/2 を返したのは (★) が K を 2 次と仮定する
     ためで、SGLD は高次方向も見る。)

(B) 分解能則: 厳密に階数 1 の DLN 点から距離 t の点で
        λ̂(nβ, γ) ≈ λ⁻_δ,   δ ~ √(γ/(nβ))
    すなわち交差が nβ·t² ~ γ で起きるか。解析式 (★) では
    nβ·t² = 3.23e-2 が t の 4 桁にわたって一定だった。SGLD でも同じか。

実装
----
SGLD は devinterp (Lau et al. の参照実装) の optimizer をそのまま使う。
更新式は

    Δw = (ε/2)[ (βn/m) Σ ∇log p + γ(w₀ − w) ] + N(0, ε σ²)

λ̂ = nβ ( E_posterior[L_n] − L_n(w*) )、自己教師なので L_n(w*) = 0。
"""
from __future__ import annotations
import argparse
import time
import numpy as np
import torch
import torch.nn as nn

from devinterp.optim import SGLD                                # noqa: E402


# ----------------------------------------------------------------------
# サンプラ
# ----------------------------------------------------------------------
def sgld_lambda_hat(model, loss_fn, *, nbeta, gamma, lr,
                    num_draws=2000, burnin=2000, chains=4, seed=0,
                    use_devinterp=True):
    """λ̂ とチェーン間の標準偏差を返す。

    loss_fn(model) は **バッチ平均の** L_n を返すこと (devinterp の SGLD が
    nbeta を掛けるので、勾配は平均であるべき)。
    """
    w0 = [p.detach().clone() for p in model.parameters()]
    L_star = float(loss_fn(model).detach())
    per_chain = []
    for c in range(chains):
        torch.manual_seed(seed * 1000 + c)
        with torch.no_grad():
            for p, w in zip(model.parameters(), w0):
                p.copy_(w)
        if use_devinterp:
            opt = SGLD(list(model.parameters()), lr=lr, localization=gamma,
                       nbeta=nbeta)
        else:
            opt = _HandSGLD(list(model.parameters()), lr=lr, gamma=gamma,
                            nbeta=nbeta, w0=w0)
        acc, n_acc = 0.0, 0
        for step in range(burnin + num_draws):
            opt.zero_grad()
            loss = loss_fn(model)
            loss.backward()
            opt.step()
            if step >= burnin:
                acc += float(loss.detach()); n_acc += 1
        per_chain.append(nbeta * (acc / n_acc - L_star))
    with torch.no_grad():                           # 後片付け
        for p, w in zip(model.parameters(), w0):
            p.copy_(w)
    a = np.asarray(per_chain)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0, a


class _HandSGLD(torch.optim.Optimizer):
    """交差検証用の最小実装 (devinterp と同じ更新式)。"""

    def __init__(self, params, *, lr, gamma, nbeta, w0):
        super().__init__(params, dict(lr=lr))
        self.gamma, self.nbeta, self.lr = gamma, nbeta, lr
        self.w0 = [w.clone() for w in w0]

    @torch.no_grad()
    def step(self):                                  # noqa: D102
        for group in self.param_groups:
            for p, w0 in zip(group["params"], self.w0):
                if p.grad is None:
                    continue
                drift = self.nbeta * p.grad + self.gamma * (p - w0)
                p.add_(-0.5 * self.lr * drift
                       + np.sqrt(self.lr) * torch.randn_like(p))


# ----------------------------------------------------------------------
# (A) 裸のイデアル
# ----------------------------------------------------------------------
class Monomial(nn.Module):
    """L_n(w) = (w_1 w_2 ... w_k)^2 / 2。λ = k / (2k) = 1/2、m = k。"""

    def __init__(self, k, init=0.0):
        super().__init__()
        self.w = nn.Parameter(torch.full((k,), float(init), dtype=torch.float64))

    def forward(self):
        return 0.5 * torch.prod(self.w) ** 2


def run_bare(args):
    print("=== (A) 裸のイデアル: λ̂ は λ_core を取りこぼすか ===")
    print("  K = (w_1...w_k)^2。厳密に λ = 1/2、m = k、λ_reg = 0、λ_core = 1/2。")
    print("  予想が正しければ λ̂ ≈ 0 (λ_reg)、誤りなら λ̂ ≈ 1/2 (λ 全体)。")
    print()
    print("  イデアル | λ 厳密 | m | λ_reg | λ_core | nβ      | γ    | "
          "λ̂ (devinterp)   | λ̂ (自前)        | 秒")
    print("  " + "-" * 112)
    for k, name in ((2, "<ab>"), (3, "<abc>")):
        for nbeta in args.nbetas:
            model = Monomial(k)
            t0 = time.time()
            m1, s1, _ = sgld_lambda_hat(model, lambda mo: mo(), nbeta=nbeta,
                                        gamma=args.gamma, lr=args.lr,
                                        num_draws=args.draws,
                                        burnin=args.burnin,
                                        chains=args.chains, seed=1)
            m2, s2, _ = sgld_lambda_hat(model, lambda mo: mo(), nbeta=nbeta,
                                        gamma=args.gamma, lr=args.lr,
                                        num_draws=args.draws,
                                        burnin=args.burnin,
                                        chains=args.chains, seed=1,
                                        use_devinterp=False)
            print(f"  {name:<8} | {'1/2':>6} | {k} | {'0':>5} | {'1/2':>6} | "
                  f"{nbeta:<8.0f} | {args.gamma:<4g} | "
                  f"{m1:7.4f} ± {s1:6.4f} | {m2:7.4f} ± {s2:6.4f} | "
                  f"{time.time()-t0:5.1f}")
    print()


# ----------------------------------------------------------------------
# (B) DLN、層からの距離 t
# ----------------------------------------------------------------------
def exact_rank1_dln(H=(3, 3, 3), seed=3):
    rng = np.random.default_rng(seed)
    while True:
        Ws, ok = [], True
        for i in range(len(H) - 1):
            p = rng.integers(-3, 4, size=H[i]).astype(float)
            q = rng.integers(-3, 4, size=H[i + 1]).astype(float)
            if not np.any(p) or not np.any(q):
                ok = False; break
            Ws.append(np.outer(p, q))
        if not ok:
            continue
        P = Ws[0]
        for W in Ws[1:]:
            P = P @ W
        if np.linalg.matrix_rank(P, tol=1e-12) == 1:
            return Ws


def dln_model(Ws):
    mods = []
    for W in reversed(Ws):
        lin = nn.Linear(W.shape[1], W.shape[0], bias=False).double()
        with torch.no_grad():
            lin.weight.copy_(torch.tensor(np.asarray(W, dtype=float)))
        mods.append(lin)
    return nn.Sequential(*mods).double()


def run_dln(args):
    H, n_data = (3, 3, 3), 24
    Ws0 = exact_rank1_dln(H)
    rng = np.random.default_rng(0)
    X = torch.tensor(rng.integers(-4, 5, size=(n_data, H[-1])).astype(float))
    d = sum(W.size for W in Ws0)
    u = rng.standard_normal(d); u /= np.linalg.norm(u)
    shapes = [W.shape for W in Ws0]
    flat0 = np.concatenate([W.ravel() for W in Ws0])

    def at(t):
        v, out, o = flat0 + t * u, [], 0
        for s in shapes:
            n = s[0] * s[1]
            out.append(v[o:o + n].reshape(s)); o += n
        return dln_model(out)

    print("=== (B) 分解能則: 厳密に階数 1 の DLN 点から距離 t ===")
    print(f"  H={H}, d={d}, データ {n_data} 点、γ = {args.gamma}")
    print("  厳密な点: rank J = 5、λ_reg = 5/2、λ_core = 3/2、参照 λ_DLN = 4")
    print("  一般の点: rank J = 9、λ = 9/2")
    print("  予想: 交差が nβ·t² ~ γ。(★) では nβ·t² = 3.23e-2 で一定だった。")
    print()
    hdr = ("  t        | " + " | ".join(f"λ̂ (nβ=1e{int(np.log10(nb))})"
                                        for nb in args.nbetas) + " | 秒")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for t in args.ts:
        model = at(t)
        Y = model(X).detach().clone()               # 自己教師

        def loss_fn(mo, X=X, Y=Y):
            return 0.5 * ((mo(X) - Y) ** 2).sum(dim=1).mean()

        cells, t0 = [], time.time()
        for nbeta in args.nbetas:
            m, s, _ = sgld_lambda_hat(model, loss_fn, nbeta=nbeta,
                                      gamma=args.gamma, lr=args.lr,
                                      num_draws=args.draws,
                                      burnin=args.burnin,
                                      chains=args.chains, seed=2)
            cells.append(f"{m:8.4f}±{s:5.3f}")
        print(f"  {t:<8.0e} | " + " | ".join(cells) +
              f" | {time.time()-t0:5.1f}")
    print()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="bare,dln")
    ap.add_argument("--nbetas", type=float, nargs="+",
                    default=[1e1, 1e3, 1e5, 1e7])
    ap.add_argument("--ts", type=float, nargs="+",
                    default=[0.0, 1e-3, 1e-2, 1e-1])
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--burnin", type=int, default=2000)
    ap.add_argument("--chains", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(2)
    which = a.which.split(",")
    if "bare" in which:
        run_bare(a)
    if "dln" in which:
        run_dln(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
