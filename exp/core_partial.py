"""実コアに部分解消の機構を当てる。**一度も完走していない対象が本番。**

これまで実コアの解消は 5 回とも環境の再起動かタイムアウトで中断し、そのたびに
何も残らなかった。予算切れを `PartialResult` に変換したので、同じ中断が
「健全な上界 + 効いていた上限 + 依存している仮定」として残るはずである。

予算を 3 段階で振り、**上界が単調に締まるか**と**どの上限が効いたか**を見る。
"""
import sys, time
sys.path.insert(0, '/home/claude/real/RosolveSingular')
sys.path.insert(0, '/home/claude/real/RosolveSingular/exp')
from _common import setup_path, pick_stratum, make_exact_data
setup_path()
import sympy as sp, torch, torch.nn as nn                      # noqa: E402
from rlct.models.torch_rlct import fiber_ideal_from_torch      # noqa: E402
import rlct.models.nn_rlct as NN                               # noqa: E402

orb, cod, oI, Ws, ranks = pick_stratum([3, 3, 3], 1, -1)
X = make_exact_data(3, 3, seed=1)
mods = []
for W in reversed(Ws):
    l = nn.Linear(W.shape[1], W.shape[0], bias=False).double()
    with torch.no_grad():
        l.weight.copy_(torch.tensor(W))
    mods.append(l)
m = nn.Sequential(*mods).double()
out = fiber_ideal_from_torch(m, torch.tensor(X, dtype=torch.float64),
                            loss="regression",
                            params=[n for n, _ in m.named_parameters()])

BUDGETS = [
    ("絞る",  dict(max_charts=20,  max_depth=3)),
    ("中",    dict(max_charts=120, max_depth=5)),
    ("広げる", dict(max_charts=600, max_depth=7)),
]

print("=" * 72, flush=True)
print("実コア (3-3-3, codim 1) に予算を振る", flush=True)
print("=" * 72, flush=True)

prev_up = None
rows = []
for tag, kw in BUDGETS:
    t0 = time.time()
    try:
        L = NN.local_rlct_from_ideal(out["generators"], out["variables"],
                                     symmetry_vectors=out["symmetry_vectors"],
                                     **kw)
    except Exception as e:                                     # noqa: BLE001
        print(f"\n--- {tag} --- **例外** {type(e).__name__}: {str(e)[:120]}",
              flush=True)
        rows.append((tag, None, None, f"例外 {type(e).__name__}"))
        continue
    dt = time.time() - t0
    pr = getattr(L, "partial", None)
    print(f"\n--- {tag} {kw} --- [{dt:.1f}s]", flush=True)
    print(f"  lambda = {L.rlct}   route = {L.core_route}", flush=True)
    print(f"  lambda_regular = {L.lam_regular}, lambda_core = {L.lam_core}",
          flush=True)
    if pr is not None:
        print("\n".join("  " + x for x in pr.report().splitlines()), flush=True)
        up, lo = pr.upper, pr.lower
    else:
        print("  (完走したので部分解消の記録はありません)", flush=True)
        # **完走 != 厳密。** resolve 経路は _EXACT_ROUTES に入れていないので
        # 下界として使ってよいかは est / status を見ないと決まらない。
        up = L.lam_core
        lo = None
        if getattr(L, "est", None) is not None:
            iv = L.est
            ev = getattr(iv, "exact_value", None)
            if callable(ev) and ev() is not None:
                lo = ev()
        print(f"  status = {getattr(L, 'status', None)}  est = {L.est}",
              flush=True)
    rows.append((tag, lo, up, L.core_route))
    # **単調性**: 予算を増やして上界が緩んだら不健全
    if prev_up is not None and up is not None and up > prev_up:
        print(f"  ** 不健全: 上界が緩んだ {prev_up} -> {up}", flush=True)
    if up is not None:
        prev_up = up

print("\n" + "=" * 72, flush=True)
print(f"{'予算':8s} {'下界(無条件)':>14s} {'上界':>14s}  経路", flush=True)
for tag, lo, up, rt in rows:
    print(f"{tag:8s} {str(lo) if lo is not None else '-':>14s} "
          f"{str(up) if up is not None else '-':>14s}  {rt}", flush=True)
print("\n**例外が一つも出ていなければ本機構の目的は達成**: 中断が値として残る",
      flush=True)
