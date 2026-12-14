"""上界・下界・証明書をまとめて表示する。

    python exp/show_bounds.py            # 既定のスイート
    python exp/show_bounds.py --full     # 証明書を全部出す

各例について、予算を絞った実行と十分な実行の両方を出し、
**打ち切っても何が残るか**を並べて見られるようにする。
"""
import sys
import time

sys.path.insert(0, '/home/claude/real/RosolveSingular')
import sympy as sp                                             # noqa: E402
from rlct.models.nn_rlct import local_rlct_from_ideal           # noqa: E402

FULL = "--full" in sys.argv

a, b, c = sp.symbols("a b c", real=True)

# 注: K = Σ g² なので、生成元 [a, b] は K = a²+b² であって (a²+b²)² ではない。
# 真値は lambda(a²+b²) = 1 (∫(a²+b²)^{-s} が 2s < 2 で収束)。
SUITE = [
    ("K=(ab)²",       [a * b],            [a, b],    sp.Rational(1, 2)),
    ("K=a²+b²",       [a, b],             [a, b],    sp.Integer(1)),
    ("K=(a²+b²)²",    [a**2 + b**2],      [a, b],    sp.Rational(1, 2)),
    ("K=(a²−b³)² cusp", [a**2 - b**3],    [a, b],    sp.Rational(5, 12)),
    ("K=(a³−b⁴)²",    [a**3 - b**4],      [a, b],    sp.Rational(7, 24)),
    ("K=(ab−c²)²",    [a * b - c**2],     [a, b, c], sp.Rational(1, 2)),
    ("K=a²+b²+c²",    [a, b, c],          [a, b, c], sp.Rational(3, 2)),
    ("K=(a²+b²+c²)²", [a**2 + b**2 + c**2], [a, b, c], sp.Rational(3, 4)),
    ("K=(ab+c²)²",    [a * b + c**2],     [a, b, c], sp.Rational(1, 2)),
]

BUDGETS = [("絞る", dict(max_charts=3, max_depth=2)),
           ("十分", dict())]


def one(name, G, V, truth, tag, kw):
    t0 = time.time()
    try:
        L = local_rlct_from_ideal(G, V, **kw)
    except Exception as e:                                     # noqa: BLE001
        print(f"  {tag:4s} **例外** {type(e).__name__}: {str(e)[:70]}")
        return None
    dt = time.time() - t0
    pr = getattr(L, "partial", None)
    est = getattr(L, "est", None)
    lo = hi = None
    if est is not None:
        lo = f"{est.low.kind[:5]} {est.low.value}"
        hi = f"{est.high.kind[:5]} {est.high.value}"
    exact = est.exact_value() if est is not None else None
    print(f"  {tag:4s} [{dt:5.1f}s] lambda={str(L.rlct):>7s}  "
          f"est: {str(lo):>14s} .. {str(hi):>14s}  "
          f"厳密={'はい' if exact is not None else 'いいえ'}  "
          f"route={L.core_route}")
    if pr is not None:
        unc = pr.lower
        cond = pr.lower_conditional
        lj = pr.lojasiewicz
        print(f"       部分解消: 上界 {pr.upper}  下界(無条件) "
              f"{unc if unc is not None else 'なし'}  "
              f"下界(条件つき) {cond if cond is not None else 'なし'}  "
              f"葉 {pr.n_resolved}/{pr.n_charts}")
        if lj:
            print(f"       Łojasiewicz: 未解消 {lj['n_open']}  "
                  f"theta 検証 {lj['n_verified']}  仮定 {lj['n_assumed']}  "
                  f"(A)={lj['lower_conditional']}  (B)={lj['lower_deepseek']}")
            if lj["warn"]:
                print(f"       ! {lj['warn'][:110]}")
        for asmp in pr.assumptions:
            mark = {True: "確定", False: "**破れている**",
                    None: "**未検査**"}[asmp.holds]
            print(f"         [{mark}] {asmp.name}")
        if FULL and lj:
            for nm, ct in lj["certs"]:
                print(f"         {nm}: {ct.report()}")
    # **健全性の検査**: 無条件の括弧が真値を挟むか
    bad = False
    if pr is not None:
        if pr.upper is not None and pr.upper < truth:
            print(f"       ** 不健全: 上界 {pr.upper} < 真値 {truth}")
            bad = True
        if pr.lower is not None and pr.lower > truth:
            print(f"       ** 不健全: 下界 {pr.lower} > 真値 {truth}")
            bad = True
    if est is not None:
        if est.high.value is not None and est.high.value < truth:
            print(f"       ** 不健全: est 上界 {est.high.value} < {truth}")
            bad = True
        if est.low.value is not None and est.low.value > truth:
            print(f"       ** 不健全: est 下界 {est.low.value} > {truth}")
            bad = True
    return bad


def main() -> int:
    print("=" * 78)
    print("上界・下界・証明書  (真値と照合。**不健全** が一つも出なければ合格)")
    print("=" * 78)
    bad = 0
    for name, G, V, truth in SUITE:
        print(f"\n### {name}   真値 lambda = {truth}")
        for tag, kw in BUDGETS:
            r = one(name, G, V, truth, tag, kw)
            if r:
                bad += 1
    print("\n" + "=" * 78)
    print("**不健全 0 件**" if bad == 0 else f"** 不健全 {bad} 件")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
