"""実コアを `recenter=True` で回す。**時間制限のあるマシン向けではない。**

    python exp/recenter_core.py                      # 既定 (charts=2000, depth=8)
    python exp/recenter_core.py --charts 8000 --depth 10
    python exp/recenter_core.py --discharge          # z3 で零点の非存在も試す
    python exp/recenter_core.py --stratum 3,3,3 --codim 1

### なぜこれを回すのか

実コア (3-3-3, codim 1) は `recenter=False` では 101 チャートで完走し
`lambda = 9/2` を出すが、`recenter=False` は「例外因子上の原点以外に
非正規交差点が残らない」という**未検査の仮定**を伴う。この仮定は lambda を
**過大評価しうる**ので上界としては健全だが下界には使えず、
`demote_lower_if_unsound()` が無条件の下界を降格する。

`recenter=True` で完走すれば、その仮定が外れて

    lambda = 9/2 が**厳密**

になる (現状は `lambda in [3, 9/2]`、下端は L5)。12 変数で recenter を
有効にすると `recenter_max_vars` の既定の門を超えるので重く、こちらの
サンドボックスでは 55 分で完走しなかった。

### 途中で落ちても何か残る

予算切れ・例外はすべて `PartialResult` に変換されるので、打ち切られても
**上界 + 効いていた上限 + 依存している仮定**が出る。Ctrl-C でも同じ。
進捗は 1 行ずつ `--log` のファイルに追記される (sympy の長い演算は
signal で割り込めないので、途中経過はファイルでしか見えない)。
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import setup_path, pick_stratum, make_exact_data   # noqa: E402
setup_path()
import sympy as sp                                              # noqa: E402
import torch                                                    # noqa: E402
import torch.nn as nn                                           # noqa: E402
from rlct.models.torch_rlct import fiber_ideal_from_torch       # noqa: E402
import rlct.models.nn_rlct as NN                                # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stratum", default="3,3,3",
                    help="層の幅 (既定 3,3,3)")
    ap.add_argument("--codim", type=int, default=1)
    ap.add_argument("--charts", type=int, default=2000)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-recenter", action="store_true",
                    help="比較用に recenter を切る")
    ap.add_argument("--discharge", action="store_true",
                    help="z3 で残差の零点の非存在を証明しにいく")
    ap.add_argument("--z3-ms", type=int, default=60000)
    ap.add_argument("--keep-symbolic", action="store_true",
                    help="sp.solve の記号解も試す (12 変数では返らない)")
    ap.add_argument("--starts", type=int, default=160)
    ap.add_argument("--rec-depth", type=int, default=2,
                    help="付け替えの系列ごとの上限 (素朴な付け替えは終わらない)")
    ap.add_argument("--log", default="recenter_core.log")
    args = ap.parse_args()

    H = [int(x) for x in args.stratum.split(",")]
    logf = open(args.log, "a", buffering=1)

    def P(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")

    P(f"=== 実コア {H} codim {args.codim} / recenter="
      f"{not args.no_recenter} charts={args.charts} depth={args.depth} ===")

    orb, cod, oI, Ws, ranks = pick_stratum(H, args.codim, -1)
    X = make_exact_data(H[0], H[-1], seed=args.seed)
    mods = []
    for W in reversed(Ws):
        l = nn.Linear(W.shape[1], W.shape[0], bias=False).double()
        with torch.no_grad():
            l.weight.copy_(torch.tensor(W))
        mods.append(l)
    m = nn.Sequential(*mods).double()
    out = fiber_ideal_from_torch(
        m, torch.tensor(X, dtype=torch.float64), loss="regression",
        params=[n for n, _ in m.named_parameters()])
    P(f"生成元 {len(out['generators'])} 本、変数 {len(out['variables'])} 個")

    kw = dict(max_charts=args.charts, max_depth=args.depth,
              lojasiewicz=True, lojasiewicz_discharge=args.discharge,
              lojasiewicz_timeout_ms=args.z3_ms)
    if not args.no_recenter:
        # **既定の門を開ける。** 12 変数では recenter が既定で切られている。
        kw["recenter_max_vars"] = max(40, len(out["variables"]) + 4)

    # **ここが肝心。** recenter を有効にしただけでは
    # `resolve_singularity._offorigin_centers()` の 11 変数の `sp.solve` に
    # 落ちて返ってこない (offorigin_search.py の冒頭に書いてある通り、これが
    # recenter_max_vars=4 の実質的な理由)。数値で探して厳密に検証する
    # hybrid を**明示的に差し込む**。local_rlct_from_ideal は差し込まない。
    orig = None
    if not args.no_recenter:
        from rlct.core import offorigin_search as OS
        orig = OS.install(starts=args.starts,
                          keep_symbolic=args.keep_symbolic,
                          max_recenter_depth=args.rec_depth,
                          verbose=False)
        P(f"offorigin_search.install(starts={args.starts}, "
          f"keep_symbolic={args.keep_symbolic}, "
          f"max_recenter_depth={args.rec_depth}) を差し込みました")

    t0 = time.time()
    try:
        L = NN.local_rlct_from_ideal(out["generators"], out["variables"],
                                     symmetry_vectors=out["symmetry_vectors"],
                                     **kw)
    except KeyboardInterrupt:
        P(f"中断 ({time.time()-t0:.0f}s)。部分解消の記録は "
          "ResolutionFailure 経由でしか出ないので、ここでは何も残りません。"
          "--charts を下げて再実行すると予算切れ経路に入り証明書が出ます。")
        return 130
    dt = time.time() - t0

    P(f"[{dt:.1f}s] lambda = {L.rlct}   route = {L.core_route}")
    P(f"  lambda_regular = {L.lam_regular}   lambda_core = {L.lam_core}")
    if getattr(L, "est", None) is not None:
        e = L.est
        P(f"  est: {e.low.kind} {e.low.value} .. {e.high.kind} {e.high.value}")
        ev = e.exact_value()
        P(f"  厳密値: {ev if ev is not None else '**出ていない**'}")
    pr = getattr(L, "partial", None)
    if pr is not None:
        for line in pr.report().splitlines():
            P("  " + line)
        dem = [x for x in pr.notes if x.startswith("無条件の下界は降格")]
        if not dem and pr.lower is not None:
            P("  ** 降格されていない = recenter の仮定が外れた。"
              f"無条件の下界 {pr.lower} が有効です。**")
    else:
        P("  (部分解消の記録なし)")
    if orig is not None:
        from rlct.core import offorigin_search as OS
        st = getattr(OS._offorigin_centers_hybrid_stats, "__call__", None) \
            if False else None
        hy = getattr(__import__("rlct.core.resolve_singularity",
                                fromlist=["x"]), "_offorigin_centers", None)
        stats = getattr(hy, "stats", None)
        if stats:
            P(f"  中心探索: 呼出 {stats['calls']}、記号 {stats['symbolic']}、"
              f"数値 {stats['numeric']}、発見 {stats['found']}、"
              f"打ち切り {stats['capped']}")
            P(f"  完備 (原点以外に中心なし): {stats['all_complete']}"
              + (f" / 不完備なチャート {len(stats['incomplete_charts'])} 個"
                 if stats['incomplete_charts'] else ""))
            if stats["invariant_violations"]:
                P(f"  ** 不変量の違反 {len(stats['invariant_violations'])} 件")
        OS.restore(orig)
    P(f"ログ: {os.path.abspath(args.log)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
