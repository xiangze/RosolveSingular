r"""core_cap.py — core イデアルに対する O(1) の健全な上界と厳密パス

`nn_rlct.local_rlct_from_ideal` が core に落とす生成元に対して、
**解消を一切回さずに**言えることだけを使う。

  (1) 健全な上界     λ_core <= codim/2 <= g/2     (g = 生成元の本数)
      Krull の高さ定理より codim <= g。Watanabe の λ <= codim/2 と合わせる。

  (2) 厳密パス       rank J(0) = g  =>  λ_core = g/2, m = 1
      生成元の微分が原点で独立なら、局所解析的な座標変換で
      K = y_1^2 + ... + y_g^2 に直る (滑らかな完全交叉)。
      この場合 λ は厳密に g/2、位数は 1。

  (3) 健全な下界     λ_core >= rank J(0) / 2 は**成り立たない**ので使わない。
      (正則方向を消去した後の残りが更に退化しうる。) 下界は使わない。

(2) は解消器の分枝限定がまだ探索中の段階で答えを確定させるので、
過大評価を構造的に防ぐ。(1) は (2) が効かないときの保険で、
解消器が返した値がこれを超えていたら**その値は誤り**である。

なぜこれが要るのか
------------------
3 層 ReLU 網 (Aoyagi Thm 6 の設定、H=4, M=2, 分割 3+1) では core が
「変数 6 本・生成元 2 本・rank J(0) = 2」になる。生成元の 1 本は
a x^2 + b x の形で x について 2 次なので `_eliminate_regular` は
(正しく) 落とせないが、滑らかな完全交叉なので λ_core = 1 が厳密である。
解消器はここで 2 を返していた。(1) だけでも検出できる。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import sympy as sp

__all__ = ["core_cap", "apply_cap", "CoreCap"]


class CoreCap:
    """core の判定結果。"""

    def __init__(self, n_gens: int, n_vars: int, rank: int,
                 hi: sp.Rational, exact: Optional[sp.Rational],
                 m_exact: Optional[int], note: str):
        self.n_gens, self.n_vars, self.rank = n_gens, n_vars, rank
        self.hi, self.exact, self.m_exact, self.note = hi, exact, m_exact, note

    def __repr__(self) -> str:
        return (f"CoreCap(g={self.n_gens}, n={self.n_vars}, "
                f"rank={self.rank}, hi={self.hi}, exact={self.exact}, "
                f"m={self.m_exact})")


def core_cap(gens: Sequence, variables: Sequence) -> CoreCap:
    """core 生成元から、解消を回さずに言える上界と (あれば) 厳密値。"""
    gens = [sp.expand(g) for g in gens]
    gens = [g for g in gens if g != 0]
    V = list(variables)
    at0 = {v: 0 for v in V}
    if not gens:
        return CoreCap(0, len(V), 0, sp.Integer(0), sp.Integer(0), 1,
                       "core は空。")

    bad = [i for i, g in enumerate(gens) if sp.simplify(g.subs(at0)) != 0]
    if bad:
        return CoreCap(len(gens), len(V), -1, sp.oo, None, None,
                       f"生成元 {bad} が原点で消えていない。"
                       "この点は特異点ではなく、core の λ は意味を持たない。")

    g = len(gens)
    hi = sp.Rational(g, 2)
    rank = sp.Matrix(gens).jacobian(V).subs(at0).rank()
    if rank == g:
        return CoreCap(g, len(V), rank, hi, hi, 1,
                       f"rank J(0) = 生成元の本数 = {g}: 滑らかな完全交叉。"
                       f"局所座標変換で K = Σy_i^2 に直るので "
                       f"λ_core = {hi} (厳密)、m = 1。")
    return CoreCap(g, len(V), rank, hi, None, None,
                   f"rank J(0) = {rank} < 生成元 {g} 本: 退化。"
                   f"健全な上界 λ_core <= {hi} のみ。")


def apply_cap(lam_total, lam_reg, lam_core, m, gens, variables) -> Dict:
    """解消器が返した値に上界/厳密値を当て、必要なら差し替える。

    **status は λ_core についての判定であって、総和 λ = λ_reg + λ_core
    についての判定ではない。** cap は core しか見ないので λ_reg を検証
    できない。総和が厳密だと言えるのは λ_reg 側にも別の保証があるときだけ。

      'core_exact'  λ_core は厳密。総和は λ_reg が未検証なので未確定
      'unknown'     λ_core も未確定 (健全な上界 λ_core <= g/2 のみ)
      'refuted'     解消器の λ_core が健全な上界を超えていた -> 差し替え

    位数 m は cap では**一切確定できない**。core が空なら m は正則部分の
    チャート構造で決まり、core が滑らかな完全交叉でも λ_reg 側の分岐が
    m に寄与しうる。よって `m` は常に None を返し、解消器の値は
    `m_reported` に置く。

    反例 (`cap_soundness.py`)
    ------------------------
      (2,2,2) k=1   : core 空、λ = 2 は参照と一致するが m は 1 ではなく 2
      (2,2,2,2) k=1 : core 空、λ = 2 は一致するが m は 1 ではなく 3
      (2,3,5) k=1   : core 空、λ_reg = 5 だが参照は 4  (λ_reg が過大)
    いずれも旧実装は 'exact' と m=1 を名乗っていた。
    """
    cap = core_cap(gens, variables)
    lam_reg = sp.Rational(lam_reg)
    lc = sp.Rational(lam_core) if lam_core is not None else sp.Integer(0)
    out = {"cap": cap, "lam_core_reported": lc, "m_reported": m,
           "lam_total_reported": sp.Rational(lam_total), "m": None}

    if cap.exact is not None:
        status = "core_exact" if lc == cap.exact else "refuted"
        out.update(status=status, lam_core=cap.exact,
                   lam=lam_reg + cap.exact, lam_certified=False,
                   note=cap.note
                   + ("" if status == "core_exact" else f" 解消器の {lc} は誤り。")
                   + f" λ_reg = {lam_reg} は cap の守備範囲の外なので"
                     " 総和は未確定。")
        return out
    if cap.hi is not sp.oo and lc > cap.hi:
        out.update(status="refuted", lam_core=cap.hi,
                   lam=lam_reg + cap.hi, lam_certified=False,
                   note=f"解消器の λ_core = {lc} が健全な上界 {cap.hi} を"
                        f"超えている。上界に差し替えた (厳密値ではない)。"
                        f" λ_reg = {lam_reg} は未検証。")
        return out
    out.update(status="unknown", lam_core=lc, lam=lam_reg + lc,
               lam_certified=False, note=cap.note)
    return out


if __name__ == "__main__":
    x, y, z, w = sp.symbols("x y z w")
    print("=== 自己検査 ===")
    cases = [
        ("空", [], [x, y], sp.Integer(0), 1),
        ("滑らかな完全交叉 2 本", [x, y], [x, y, z, w], sp.Integer(1), 1),
        ("2 次の滑らかな生成元 (D s0 の gen 0 と同型)",
         [x ** 2 + 3 * x, y + x * z], [x, y, z, w], sp.Integer(1), 1),
        ("退化 (x^2 のみ)", [x ** 2], [x, y], None, None),
        ("退化 (x^2, y^2)", [x ** 2, y ** 2], [x, y], None, None),
        ("原点で消えない", [x + 1], [x, y], None, None),
    ]
    ok = 0
    for name, gens, V, want_exact, want_m in cases:
        c = core_cap(gens, V)
        good = (c.exact == want_exact and c.m_exact == want_m)
        ok += good
        print(f"  {'o' if good else 'X'} {name:<42} "
              f"g={c.n_gens} rank={c.rank} hi={c.hi} exact={c.exact}")
        print(f"      {c.note}")
    print(f"  {ok}/{len(cases)} 通過")

    print("\n=== 退化例の上界が本当に健全か (既知の真値と突き合わせ) ===")
    # x^2 の λ = 1/2 (1 変数、k=2 -> 1/2)、上界 g/2 = 1/2 でタイト
    # x^2+y^2 を生成元 (x^2, y^2) で与えると λ = 1/2 で、上界 1 は緩い
    for gens, V, truth in [([x ** 2], [x], sp.Rational(1, 2)),
                           ([x ** 2, y ** 2], [x, y], sp.Rational(1, 2)),
                           ([x * y], [x, y], sp.Rational(1, 2))]:
        c = core_cap(gens, V)
        print(f"  gens={gens}  真値 {truth}  上界 {c.hi}  "
              f"{'健全' if truth <= c.hi else '**不健全**'}")

    print("\n=== apply_cap の意味論 (m を名乗らない / 総和を exact と言わない) ===")
    checks = []
    # core が空: λ_core = 0 は厳密だが総和は未確定、m は不明
    r = apply_cap("2", "2", "0", 1, [], [x, y])
    checks.append(("core 空 -> core_exact", r["status"] == "core_exact"))
    checks.append(("core 空 -> m は None", r["m"] is None))
    checks.append(("core 空 -> m_reported は残る", r["m_reported"] == 1))
    checks.append(("総和を certified と言わない", r["lam_certified"] is False))
    checks.append(("'exact' という status を使わない", r["status"] != "exact"))
    # 滑らかな完全交叉の core: λ_core は厳密、それでも m は不明
    r = apply_cap("5", "4", "1", 1, [x, y], [x, y, z, w])
    checks.append(("完全交叉 -> core_exact", r["status"] == "core_exact"))
    checks.append(("完全交叉 -> m は None", r["m"] is None))
    checks.append(("完全交叉 -> λ_core = 1", r["lam_core"] == 1))
    # 上界超過: 差し替えて refuted
    r = apply_cap("5", "4", "3/2", 1, [x ** 2, y ** 2], [x, y])
    checks.append(("上界超過 -> refuted", r["status"] == "refuted"))
    checks.append(("上界超過 -> λ_core = 1 に差し替え", r["lam_core"] == 1))
    checks.append(("上界超過 -> m は None", r["m"] is None))
    # 退化だが上界内: unknown
    r = apply_cap("9/2", "4", "1/2", 1, [x ** 2, y ** 2], [x, y])
    checks.append(("退化・上界内 -> unknown", r["status"] == "unknown"))
    n = sum(1 for _, g in checks if g)
    for name, g in checks:
        print(f"  {'o' if g else 'X'} {name}")
    print(f"  {n}/{len(checks)} 通過")
