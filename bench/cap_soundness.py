r"""cap_soundness.py — core_cap が既に正しい答えを壊さないかを深層線形網で検査

深層線形網は λ が Aoyagi の閉形式 (`dln.lambda_dln`) で厳密に分かる唯一の
大きな族なので、ここで「cap を当てても答えが変わらない」ことを確かめれば
cap の健全性の証拠になる。見たいのは次の三つ。

  壊した    : cap 前は λ_dln と一致していたのに、cap 後に外れた  -> 0 件であるべき
  直した    : cap 前は外れていたが、cap 後に λ_dln と一致した
  据え置き  : どちらも同じ

さらに、cap が `exact` と言い切った点では、位数 m = 1 が λ_dln の θ と
一致しているかも見る (θ > 1 の点で exact と言ったら cap が間違い)。
"""
from __future__ import annotations

import json
import sys
import time
from typing import Dict, List

import numpy as np
import sympy as sp
REPO = "/home/claude/repo/rs"
sys.path.insert(0, REPO)

from exp._harness_paths import apply_cap, core_cap


def disable_broken_pulp() -> None:
    try:
        import resolve_singularity as rs
        rs._HAS_PULP = False
    except Exception:                                         # noqa: BLE001
        pass


def _worker(payload, q):
    sys.path.insert(0, REPO)
    t0 = time.time()
    try:
        import numpy as _np
        import torch
        disable_broken_pulp()
        from exp._harness_paths import stage_dln
        from exp._harness_paths import torch_local_rlct

        H, k = payload["H"], payload["k"]
        A = stage_dln.make_teacher(H[0], H[-1], [1.0] * min(H), seed=0)
        # 層ごとに作って階数 k に射影する
        rng = _np.random.default_rng(payload["seed"])
        Ws = [rng.standard_normal((H[i], H[i + 1])) for i in range(len(H) - 1)]
        Ws, diag = stage_dln.project_to_stratum(Ws, k)
        model = stage_dln._torch_model(Ws)
        X = torch.tensor(stage_dln.make_data(payload["n_data"], H[-1],
                                             seed=payload["seed"] + 7))
        rep = torch_local_rlct(
            model, X, loss="regression",
            params=[n for n, _ in model.named_parameters()],
            max_vars=64, max_depth=12)
        L = rep.local
        q.put(dict(status="ok", lam=str(L.rlct), m=int(L.multiplicity),
                   lam_reg=str(L.lam_regular), lam_core=str(L.lam_core),
                   n_core=len(L.core_vars), minimal=bool(diag["minimal"]),
                   core_vars=[str(v) for v in L.core_vars],
                   core_gens=[sp.srepr(g) for g in L.core_gens],
                   t=round(time.time() - t0, 1)))
    except Exception as e:                                    # noqa: BLE001
        q.put(dict(status="error", note=f"{type(e).__name__}: {str(e)[:200]}",
                   t=round(time.time() - t0, 1)))


def run_one(H, k, n_data, seed, timeout) -> Dict:
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_worker,
                    args=(dict(H=list(H), k=k, n_data=n_data, seed=seed), q))
    p.start()
    try:
        res = q.get(timeout=timeout)
    except Exception:                                         # noqa: BLE001
        res = {"status": "timeout", "t": timeout}
    if p.is_alive():
        p.terminate()
    p.join(10)
    return res


def revive(gens_srepr, var_names):
    ns = {"Symbol": sp.Symbol, "Integer": sp.Integer, "Rational": sp.Rational,
          "Float": sp.Float, "Add": sp.Add, "Mul": sp.Mul, "Pow": sp.Pow}
    G = [sp.expand(sp.sympify(g, locals=ns)) for g in gens_srepr]
    if not G:
        return [], []
    V = sorted(set().union(*[g.free_symbols for g in G]), key=lambda s: s.name)
    return G, V


_DEFAULT_SHAPES = [((2, 2, 2), 1), ((2, 2, 2), 2),
                   ((3, 2, 3), 1), ((3, 2, 3), 2),
                   ((2, 3, 2), 1), ((2, 3, 2), 2),
                   ((3, 3, 3), 1), ((3, 3, 3), 2),
                   ((4, 2, 4), 1), ((4, 2, 4), 2),
                   ((2, 2, 2, 2), 1), ((3, 2, 3, 3), 1),
                   ((3, 2, 2, 3), 1)]


def main() -> int:
    import argparse
    from exp._harness_paths import lambda_dln

    ap = argparse.ArgumentParser()
    ap.add_argument("--n-data", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--out", default="cap_soundness.json")
    ap.add_argument("--shapes", default="",
                    help="'2-3-5:1,2-1-5:1' の形で形状を指定する")
    a = ap.parse_args()

    if a.shapes:
        SHAPES = []
        for tok in a.shapes.split(","):
            hs, ks = tok.split(":")
            SHAPES.append((tuple(int(x) for x in hs.split("-")), int(ks)))
        print(f"  (形状を指定: {SHAPES})")
    else:
        SHAPES = _DEFAULT_SHAPES

    print("=== core_cap の健全性: 深層線形網 (λ は Aoyagi 閉形式で厳密) ===")
    print("  形状          k | λ_dln  θ | 解消器 λ  m | core | cap 後 λ  m | "
          "status      | 判定")
    print("  " + "-" * 100)
    recs: List[Dict] = []
    for H, k in SHAPES:
        lam_x, th_x = lambda_dln(list(H), k)
        r = run_one(H, k, a.n_data, a.seed, a.timeout)
        if r.get("status") != "ok":
            print(f"  {str(H):<13} {k} | {str(lam_x):>5} {th_x:>2} | "
                  f"{r['status']}")
            recs.append(dict(H=H, k=k, lam_dln=str(lam_x), theta=th_x, **r))
            continue
        G, V = revive(r["core_gens"], r["core_vars"])
        cp = apply_cap(r["lam"], r["lam_reg"], r["lam_core"], r["m"], G, V)
        before = sp.Rational(r["lam"]) == sp.Rational(lam_x)
        after = sp.Rational(cp["lam"]) == sp.Rational(lam_x)
        tag = ("据え置き(一致)" if before and after else
               "**壊した**" if before and not after else
               "**直した**" if after and not before else "据え置き(不一致)")
        print(f"  {str(H):<13} {k} | {str(lam_x):>5} {th_x:>2} | "
              f"{str(r['lam']):>8} {r['m']:>2} | {r['n_core']:>4} | "
              f"{str(cp['lam']):>8} {str(cp['m']):>2} | "
              f"{cp['status']:<11} | {tag}  [{r['t']}s]", flush=True)
        recs.append(dict(H=H, k=k, lam_dln=str(lam_x), theta=th_x,
                         lam_capped=str(cp["lam"]), m_capped=cp["m"],
                         cap_status=cp["status"], cap_note=cp["note"],
                         tag=tag, **{kk: vv for kk, vv in r.items()
                                     if kk != "core_gens"}))
        json.dump(recs, open(a.out, "w"), default=str)

    ok = [r for r in recs if r.get("status") == "ok"]
    print("\n=== まとめ ===")
    print(f"  解けた        : {len(ok)}/{len(recs)}")
    for t in ["据え置き(一致)", "**直した**", "**壊した**", "据え置き(不一致)"]:
        print(f"  {t:<14}: {sum(1 for r in ok if r['tag'] == t)}")
    bad = [r for r in ok if r["cap_status"] == "exact" and r["theta"] > 1]
    print(f"  exact と言ったのに θ > 1 (cap の誤り): {len(bad)}")
    for r in bad:
        print(f"    {r['H']} k={r['k']}: θ={r['theta']}  {r['cap_note'][:90]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
