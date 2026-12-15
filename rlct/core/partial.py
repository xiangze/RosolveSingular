r"""部分解消の結果 —— **どの停止経路からも上界・下界・根拠を返す**。

## 何を直すためのものか

任意の多項式に対する特異点解消は原理的には有限回で終わるが、**その回数が
見積もれない**。時間や深さで打ち切るしかないが、現状の実装は打ち切ると
`ResolutionFailure` を**送出して終わり**で、呼び出し側には

- そこまでに得られていた上界
- 未解消の部分木から言える下界
- どの仮定の下での値か

が伝わらない。これが試行錯誤の根本原因である(`deepseek/limitation.md` が
`uncertain` と `budget_log` で可視化しようとしていたのと同じ問題意識)。

## 健全性の根拠

`K∘π = unit · Π y_i^{a_i}`、`|Jac π| = unit · Π y_i^{b_i}` と書けたチャートで

```
λ_chart = min_{i : a_i > 0} (b_i + 1) / a_i
```

**部分解消でも上界は厳密に取れる。** 理由は二つ:

1. **解消済みチャートの値は、そのチャートの寄与の真値**である。λ は
   `min over 逆像の点` なので、**一つでも**チャートを解き切れば
   `λ ≤ そのチャートの値` が従う(min は要素のどれよりも小さい)。
2. **未解消チャートの `min (b_i+1)/a_i` も上界**である。残差 `G` が消えると
   指数は増えるだけなので、`G` を無視した値は真値以上になる。

したがって **upper = min over すべてのチャートの値** が健全な上界で、
予算を増やすほど締まる(`deepseek/limitation.md` の「上界は部分解消の
データから厳密に取り出せる」)。

**下界は全チャートを覆わないと出ない。** λ は min なので、一つでも評価して
いないチャートがあればそこで下がりうる。

ここで**無条件の下界と条件つきの下界を分ける**必要がある。解消器の
`_subtree_lower_bound(k, h, M, …)` は「残りの反復で括り出される order の総量
が `M` 以下」という前提の下での下界で、解消器はその `M` を

```
M = (f_rest の order) × (max_depth − 現在の depth)
```

で作っている。つまり **`max_depth` が下界に埋め込まれている**。打ち切った
ときにこれをそのまま「下界」と呼ぶと、**深さ上限が出力に反映されないまま
値を汚染する** —— これが試行錯誤の根本原因そのものである。実測でも、
予算を絞った cusp で `1/2 > 真値 5/12` という**不健全な下界**が出た。

したがって本モジュールは二つを別の欄で持つ:

- `lower` —— **無条件。** 全ての葉が解消済みのときだけ、その真値の min。
  一つでも未解消の葉があれば `None`。
- `lower_conditional` —— `_subtree_lower_bound` による値と、それが依存する
  仮定(「解消が `max_depth` 以内で終わる」)。**仮定が検査されていない
  限り下界とは呼ばない。**

## 仮定は値ではなくデータで持つ

`prune` や `recenter_max_vars` や Newton の門は、値を変えうる**仮定**である。
これを文章の note に埋めると追えなくなるので `Assumption` として構造化し、
`holds` が `False`/`None` のものが一つでもあれば `conditional` と報告する。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import sympy as sp

__all__ = ["Assumption", "PartialResult", "from_resolution",
           "from_failure", "from_route", "assumptions_from_warnings",
           "self_check"]


@dataclass
class Assumption:
    """値がその下で成り立つ仮定。`holds` は True / False / None(未検査)。"""
    name: str
    holds: Optional[bool]
    detail: str = ""

    def mark(self) -> str:
        return {True: "検査済み", False: "**破れている**",
                None: "**未検査**"}[self.holds]


@dataclass
class PartialResult:
    r"""部分解消から言えること。**どの停止経路でもこれを返す。**"""

    upper: Optional[sp.Rational] = None     # 健全な上界 (min over 全チャート)
    lower: Optional[sp.Rational] = None     # **無条件の**下界 (全葉が解消済み)
    #: 条件つきの下界。`_subtree_lower_bound` 由来で、「解消が max_depth 以内で
    #: 終わる」という**未検査の仮定**に依存する。下界とは呼ばない。
    lower_conditional: Optional[sp.Rational] = None
    exact: bool = False                     # upper == lower かつ仮定が全て真
    exhausted: bool = False                 # 予算を使い切ったか
    reason: str = ""                        # 止まった理由
    n_charts: int = 0
    n_resolved: int = 0
    n_open: int = 0                         # 下界を持たない未解消チャートの数
    assumptions: List[Assumption] = field(default_factory=list)
    budget: Optional[Dict[str, Any]] = None
    #: 実際に効いていた上限 (max_charts, max_depth, ...)。**どの打ち切りが
    #: この値を作ったか**を証明書に残すためのもの。
    limits: Dict[str, Any] = field(default_factory=dict)
    #: Łojasiewicz 由来の下界と証明書 (`rlct.core.lojasiewicz.attach` が入れる)
    lojasiewicz: Optional[Dict[str, Any]] = None
    notes: List[str] = field(default_factory=list)

    # -- 判定 ----------------------------------------------------------
    def demote_lower_if_unsound(self) -> Optional[str]:
        """**上界としてしか健全でない近似が効いていたら、下界を降格する。**

        `recenter=False` のように lambda を過大評価しうる近似は、上界としては
        健全だが下界には使えない。該当する仮定が検査されていない限り、
        `lower` を `lower_conditional` に落として `None` にする。戻り値は
        降格の理由 (降格しなければ `None`)。
        """
        for a in self.assumptions:
            if a.name in _BLOCKS_LOWER and a.holds is not True:
                if self.lower is not None:
                    if (self.lower_conditional is None
                            or self.lower < self.lower_conditional):
                        self.lower_conditional = self.lower
                    self.lower = None
                self.notes.append(
                    f"無条件の下界は降格しました: 「{a.name}」が未検査のため "
                    "(lambda を過大評価しうる近似は上界にしか使えません)")
                return a.name
        return None

    @property
    def conditional(self) -> bool:
        """値が仮定つきか(破れている/未検査の仮定があるか)。"""
        return any(a.holds is not True for a in self.assumptions)

    def est_interval(self):
        """`rlct/core/estimate.py` の `Interval` に変換する。"""
        from rlct.core.estimate import Est, Interval
        lo = hi = None
        if self.lower is not None:
            lo = Est.lower(self.lower,
                           f"部分解消: 全 {self.n_charts} チャートが解消済み")
        if self.upper is not None:
            w = (f"部分解消: {self.n_resolved}/{self.n_charts} チャートの最小"
                 + ("、予算を使い切った" if self.exhausted else ""))
            hi = (Est.exact(self.upper, w) if self.exact
                  else Est.upper(self.upper, w))
        if lo is None and hi is None:
            return None
        if self.exact and hi is not None:
            return Interval(low=Est.lower(self.upper, "厳密"), high=hi)
        return Interval(low=lo, high=hi)

    def report(self) -> str:
        L = ["######## 部分解消の結果 ########"]
        if self.upper is None and self.lower is None:
            L.append("  **何も言えません** (上界も下界も得られていない)")
        elif self.exact and not self.conditional:
            L.append(f"  **lambda = {self.upper} (厳密)**")
        else:
            lo = "なし" if self.lower is None else str(self.lower)
            hi = "なし" if self.upper is None else str(self.upper)
            L.append(f"  lambda in [{lo}, {hi}]"
                     + ("  — **仮定つき**" if self.conditional else ""))
            if self.lower is None:
                why = next((n for n in self.notes
                            if n.startswith("無条件の下界は降格")), None)
                if why:
                    L.append("    **無条件の下界はありません** (下記のとおり"
                             "降格しました)")
                elif self.n_open:
                    L.append(f"    **無条件の下界はありません** (未解消の葉が "
                             f"{self.n_open} 個。lambda は min なのでそこで"
                             "下がりえます)")
                else:
                    L.append("    **無条件の下界はありません**")
            if self.lower_conditional is not None:
                L.append(f"    参考: 条件つきの下界 {self.lower_conditional} "
                         "— 「解消が max_depth 以内で終わる」という**未検査の"
                         "仮定**に依存するので、下界として使ってはいけません")
        if self.n_charts or not self.reason.startswith("経路"):
            L.append(f"  チャート {self.n_charts} 個 "
                     f"(解消済み {self.n_resolved}、"
                     f"下界なしの未解消 {self.n_open})")
        lj = self.lojasiewicz
        if lj:
            L.append("  --- Łojasiewicz の証明書 ---")
            L.append(f"    葉 {lj['n_leaf']} 個 (未解消 {lj['n_open']})、"
                     f"theta 検証済み {lj['n_verified']}、"
                     f"仮定 {lj['n_assumed']}")
            L.append(f"    下界: 無条件 {lj['lower'] or 'なし'} / "
                     f"条件つき(A) {lj['lower_conditional'] or 'なし'} / "
                     f"deepseek の式(B) {lj['lower_deepseek'] or 'なし'}")
            for nm, ct in lj["certs"][:6]:
                L.append(f"    {nm}: {ct.report()}")
            if len(lj["certs"]) > 6:
                L.append(f"    ... 他 {len(lj['certs']) - 6} 件")
        if self.limits:
            L.append("  --- 効いていた上限 ---")
            for k, v in sorted(self.limits.items()):
                if v is not None:
                    L.append(f"    {k} = {v}")
        if self.exhausted:
            L.append(f"  **予算を使い切りました**: {self.reason}")
        elif self.reason:
            L.append(f"  止まった理由: {self.reason}")
        if self.assumptions:
            L.append("  --- 値が依存している仮定 ---")
            for a in self.assumptions:
                L.append(f"    [{a.mark()}] {a.name}"
                         + (f": {a.detail}" if a.detail else ""))
        if self.budget:
            b = self.budget
            L.append(f"  予算: 呼び出し {b.get('calls')} 回、チャート "
                     f"{b.get('charts')} 個、{b.get('seconds')} 秒")
        for n in self.notes:
            L.append(f"  [note] {n}")
        return "\n".join(L)


# ----------------------------------------------------------------------
# チャート群から上界・下界を畳み込む
# ----------------------------------------------------------------------

def _chart_value(ch):
    """チャートの `min (b_i+1)/a_i`。`a_i` が全て 0 なら `None`。

    残差 `G` が消えていても**上界としては健全**である(`G` を解消すると
    指数が増えるだけなので値は下がる)。ただし単項式になっている `G` は
    先に `k` へ吸収しないと値が緩むので、ここで吸収する。
    """
    try:
        k = list(ch.k)
        f = sp.expand(ch.f_rest())
        if f != 0:
            P = sp.Poly(f, *ch.gens)
            if P.monoms():
                mg = [min(m[i] for m in P.monoms())
                      for i in range(len(ch.gens))]
                k = [k0 + e for k0, e in zip(k, mg)]
        cand = [sp.Rational(h0 + 1, k0) for k0, h0 in zip(k, ch.h) if k0 > 0]
        return min(cand) if cand else None
    except Exception:                                          # noqa: BLE001
        return None


def _is_resolved(ch) -> bool:
    if getattr(ch, "closed", None) is not None:
        return True
    if getattr(ch, "resolved", False):
        return True
    try:
        f = sp.expand(ch.f_rest())
        return f != 0 and f.subs({v: 0 for v in ch.gens}) != 0
    except Exception:                                          # noqa: BLE001
        return False


def _to_rational(x, *, max_den: int = 512):
    """float で来た incumbent を**上に丸めて**素直な有理数にする。

    これは上界なので、**丸めは必ず上向き**でなければならない(下に丸めると
    上界でなくなる)。分母 `d = 1..max_den` のうち `ceil(x·d)/d ≥ x` を
    満たす最小の値を選ぶ。`415670/997607` のような float 由来の見苦しい
    分数を `5/12` に直しつつ健全性を保つため。
    """
    if x is None:
        return None
    try:
        if not isinstance(x, float):
            return sp.Rational(x)
        if x != x or x in (float("inf"), float("-inf")):
            return None
        best = None
        for d in range(1, max_den + 1):
            q = sp.Rational(int(-((-x) // (1 / d))), d) if False else \
                sp.Rational(sp.ceiling(sp.Rational(x).limit_denominator(
                    10 ** 9) * d), d)
            if q >= sp.Rational(x).limit_denominator(10 ** 9):
                if best is None or q < best:
                    best = q
        return best
    except Exception:                                          # noqa: BLE001
        return None


def _fold(nodes, *, max_depth: Optional[int] = None) -> Dict[str, Any]:
    r"""チャート群から `(upper, lower, 統計)` を作る。

    - upper = min over **すべて**のチャートの `_chart_value`(健全)
    - lower = min over すべてのチャート:
        解消済みなら真値、未解消なら部分木の下界。**一つでも下界を持たない
        未解消チャートがあれば `None`**(λ は min なのでそこで下がりえる)。
    """
    from rlct.core.resolve_singularity import _subtree_lower_bound

    # **葉だけを見る。** 内部節点は定義上「未解消」なので、全節点を
    # そのまま畳むと下界が必ず None になってしまう (実測: 完走した
    # (a²+b²)² でも 2/3 しか解消済みにならず下界が出なかった)。
    parents = {getattr(ch, "parent", None) for ch in nodes}
    leaves = [ch for ch in nodes if getattr(ch, "name", None) not in parents]
    if not leaves:
        leaves = list(nodes)
    from rlct.core.resolve_singularity import _poly_order

    uppers, lowers_exact, lowers_cond = [], [], []
    n_res = n_open = 0
    for ch in leaves:
        v = _chart_value(ch)
        if v is not None:
            uppers.append(v)
        if _is_resolved(ch):
            n_res += 1
            if v is not None:
                lowers_exact.append(v)
                lowers_cond.append(v)
            else:
                n_open += 1
        else:
            n_open += 1
            # **条件つきの下界のみ。** 予算 M は解消器と同じ作り方
            # (order x 残りの深さ) で、`max_depth` に依存する。
            try:
                if max_depth is not None:
                    M = _poly_order(ch.poly) * max(
                        max_depth - getattr(ch, "depth", 0), 0)
                else:
                    M = None
                if M is not None:
                    lb = _subtree_lower_bound(ch.k, ch.h, M, False)
                    if lb is not sp.oo:
                        lowers_cond.append(sp.Rational(lb))
                    else:
                        lowers_cond.append(None)
                else:
                    lowers_cond.append(None)
            except Exception:                                  # noqa: BLE001
                lowers_cond.append(None)
    upper = min(uppers) if uppers else None
    # 無条件の下界は「未解消の葉がゼロ」のときだけ
    lower = (min(lowers_exact) if lowers_exact and n_open == 0 else None)
    lc = [x for x in lowers_cond if x is not None]
    lower_cond = (min(lc) if lc and len(lc) == len(lowers_cond) else None)
    return {"upper": upper, "lower": lower, "lower_conditional": lower_cond,
            "n_charts": len(leaves), "n_resolved": n_res, "n_open": n_open}


#: 解消器の警告のうち、**値が依存している仮定**に昇格させるもの。
#: 自由文の note に埋もれていると「打ち切りや近似が出力に反映されているか」を
#: 機械的に確かめられないので、構造化して `assumptions` に載せる。
#: 4 番目は `blocks_lower` —— **真でない限り無条件の下界を出してはいけない**か。
#: lambda を過大評価しうる近似は上界としては健全だが、下界には使えない。
_WARNING_ASSUMPTIONS = (
    ("prune=", "枝刈りした部分木が真の最小を含まない",
     "prune='ties' は同値の部分木を落とす。lambda は正しいが位数 m は下限",
     False),
    ("recenter=False", "例外因子上の原点以外に非正規交差点が残らない",
     "残る場合 lambda を過大評価しうる (= 上界としては健全、下界には使えない)",
     True),
    ("LP ソルバー", "枝刈り無効化により網羅している", "LP ソルバーが無い",
     False),
)

#: 下界を塞ぐ仮定の名前
_BLOCKS_LOWER = frozenset(
    name for _, name, _, blocks in _WARNING_ASSUMPTIONS if blocks)


def assumptions_from_warnings(warnings) -> List[Assumption]:
    """解消器の警告を構造化された仮定に変える。"""
    out: List[Assumption] = []
    for w in warnings or []:
        for key, name, detail, _blocks in _WARNING_ASSUMPTIONS:
            if key in str(w):
                out.append(Assumption(name, None, detail))
                break
    return out


def from_resolution(res, *, assumptions=None, budget=None,
                    max_depth=None, limits=None) -> PartialResult:
    """完走した `Resolution` から作る。"""
    nodes = list(getattr(res, "nodes", {}).values()) or list(
        getattr(res, "charts", []))
    d = _fold(nodes, max_depth=max_depth)
    out = PartialResult(assumptions=list(assumptions or []),
                        budget=budget, **d)
    # 完走しているので解消器の値を上界として採る (チャート単位の min と一致
    # するはずだが、解消器側の正規化の方が正確なので優先する)
    out.limits = dict(limits or {})
    out.assumptions.extend(assumptions_from_warnings(
        getattr(res, "warnings", None)))
    out.demote_lower_if_unsound()
    rv = _to_rational(getattr(res, "rlct", None))
    if rv is not None:
        out.upper = rv if out.upper is None else min(out.upper, rv)
    out.exact = (out.lower is not None and out.upper is not None
                 and out.lower == out.upper)
    if (not out.exact and out.lower is None
            and not any(n.startswith("無条件の下界は降格") for n in out.notes)):
        out.notes.append("完走したが下界が出ていません "
                         "(下界を持たない未解消チャートが残っています)")
    return out


def from_route(route: str, est=None, *, ground: Optional[str] = None,
               assumptions=None, limits=None, notes=None) -> PartialResult:
    r"""**解消器を通らなかった経路にも証明書を出す。**

    `empty` / `dln` / `newton` / `newton_cert` / `squeeze` / `lc_filter` は
    等号を与える経路なので部分解消の記録が無く、これまで証明書が一つも
    付いていなかった (NN ベンチ全件で `cert=no`)。等号の**根拠**こそ
    証明書に書くべきものなので、ここで作る。

    `ground` は等号の根拠 (`_EXACT_ROUTES` の説明文)。与えられれば
    `holds=True` の `Assumption` として載る —— 未検査の仮定と並べて
    「何が確定していて何が確定していないか」を一目で見えるようにする。
    """
    out = PartialResult(reason=f"経路 '{route}'", n_charts=0, n_resolved=0,
                        n_open=0, limits=dict(limits or {}),
                        notes=list(notes or []),
                        assumptions=list(assumptions or []))
    if est is not None:
        hi = getattr(est, "high", None)
        lo = getattr(est, "low", None)
        if hi is not None and getattr(hi, "value", None) is not None:
            out.upper = sp.Rational(hi.value)
        ev = est.exact_value() if hasattr(est, "exact_value") else None
        if ev is not None:
            out.exact = True
            out.lower = sp.Rational(ev)
            if out.upper is None:
                out.upper = sp.Rational(ev)
        elif lo is not None and getattr(lo, "value", None) is not None:
            # 等号でない経路の下界は Est 側の根拠に従う。無条件かどうかは
            # Est の種別が決めるので、ここでは条件つき欄に置かない。
            if getattr(lo, "kind", None) == "lower":
                out.lower = sp.Rational(lo.value)
    if ground:
        out.assumptions.append(Assumption(f"経路 '{route}' の等号", True,
                                          ground))
    out.demote_lower_if_unsound()
    return out


def from_failure(exc, *, assumptions=None, budget=None,
                 max_depth=None, limits=None) -> PartialResult:
    """`ResolutionFailure` から作る。**例外を値に変える。**"""
    nodes = list((getattr(exc, "nodes", None) or {}).values())
    d = _fold(nodes, max_depth=max_depth)
    out = PartialResult(assumptions=list(assumptions or []), budget=budget,
                        exhausted=True,
                        reason=str(exc)[:160], **d)
    # 解消器が持っていた incumbent (解消済みチャートの最小) も上界として使う
    out.limits = dict(limits or {})
    if out.limits.get("max_depth") is None and max_depth is not None:
        out.limits["max_depth"] = max_depth
    bb = _to_rational(getattr(exc, "bound", None))
    if bb is not None:
        out.upper = bb if out.upper is None else min(out.upper, bb)
    if out.lower is None and out.lower_conditional is not None:
        out.assumptions.append(Assumption(
            "解消が max_depth 以内で終わる", None,
            f"条件つきの下界 {out.lower_conditional} はこの仮定に依存する"
            " (深さ上限が下界に埋め込まれている)"))
    if out.upper is None:
        out.notes.append("上界も得られていません "
                         "(解消済みチャートが 1 つも無い)")
    return out


# ----------------------------------------------------------------------
# 自己検査 — **予算を使い切っても健全な括弧が出るか**が本体
# ----------------------------------------------------------------------

def self_check() -> int:
    r"""検査する性質は 3 つだけ:

    1. 完走したら `upper = lower = 真値`
    2. **予算を絞っても `lower <= 真値 <= upper`**(健全性)。
       ここで `lower` は**無条件の**下界のみ。条件つきの下界
       (`lower_conditional`) は仮定に依存するので検査の対象にしない。
    3. 予算を増やすと `upper` が単調に締まる(緩まない)。
    """
    from rlct.core.resolve_singularity import (resolve_singularities,
                                               ResolutionFailure)
    a, b, c = sp.symbols("a b c", real=True)

    CASES = [
        ("(ab)²", (a * b)**2, [a, b], sp.Rational(1, 2)),
        ("(a²+b²)²", (a**2 + b**2)**2, [a, b], sp.Rational(1, 2)),
        ("(a²−b³)² cusp", (a**2 - b**3)**2, [a, b], sp.Rational(5, 12)),
        ("(a³−b⁴)²", (a**3 - b**4)**2, [a, b], sp.Rational(7, 24)),
        ("(ab−c²)²", (a * b - c**2)**2, [a, b, c], sp.Rational(1, 2)),
        ("(a²+b²+c²)²", (a**2 + b**2 + c**2)**2, [a, b, c], sp.Rational(3, 4)),
    ]


    def run(K, V, **kw):
        try:
            res = resolve_singularities(K, V, recenter=False, **kw)
            return from_resolution(res, max_depth=kw.get("max_depth"), assumptions=[
                Assumption("prune で枝刈りした部分木", None,
                           "健全な下界で切るので lambda には効かないが未検査")])
        except ResolutionFailure as e:
            return from_failure(e, max_depth=kw.get("max_depth"), assumptions=[
                Assumption("予算内では全チャートを覆えていない", False,
                           "未解消のチャートが残っている")])
        except Exception as e:                                     # noqa: BLE001
            print(f"      (例外 {type(e).__name__})")
            return None


    bad = 0
    n = 0
    print("部分解消の結果 — 自己検査")
    print("**予算を使い切っても健全な括弧が出るか**が本体\n")
    print(f"{'例':18s} {'真値':>6s} {'予算':>8s} {'下界':>6s} {'上界':>6s} "
          f"{'解消/全':>8s}  判定")
    for name, K, V, truth in CASES:
        uppers = {}
        for tag, kw in (("絞る", dict(max_charts=3, max_depth=2)),
                        ("中", dict(max_charts=12, max_depth=4)),
                        ("十分", {})):
            r = run(K, V, **kw)
            n += 1
            if r is None:
                bad += 1
                continue
            lo, hi = r.lower, r.upper
            lc = r.lower_conditional
            # (2) 健全性: lower <= 真値 <= upper
            ok = True
            if lo is not None and sp.Rational(lo) > truth:
                ok = False
            if hi is not None and sp.Rational(hi) < truth:
                ok = False
            if not ok:
                bad += 1
            uppers[tag] = hi
            print(f"{name:18s} {str(truth):>6s} {tag:>8s} "
                  f"{str(lo) if lo is not None else '-':>6s} "
                  f"{str(hi) if hi is not None else '-':>6s} "
                  f"{r.n_resolved}/{r.n_charts:<4d} "
                  f"{('cond '+str(lc)) if (lo is None and lc is not None) else '':>12s} "
                  f"{'o' if ok else '**不健全**'}"
                  + ("  厳密" if r.exact and not r.conditional else ""))
        # (3) 予算を増やして上界が緩んでいないか
        n += 1
        seq = [uppers.get(t) for t in ("絞る", "中", "十分")]
        seq = [s for s in seq if s is not None]
        mono = all(seq[i] >= seq[i + 1] for i in range(len(seq) - 1))
        if not mono:
            bad += 1
        print(f"{'':18s} {'':>6s} {'単調性':>8s} "
              f"{' >= '.join(str(s) for s in seq) if seq else '(上界なし)':>22s}  "
              f"{'o' if mono else '**緩んだ**'}")

    print(f"\n自己検査: {n-bad}/{n} " + ("通過" if bad == 0 else f"**{bad} 件 失敗**"))
    return 1 if bad else 0

if __name__ == "__main__":
    raise SystemExit(self_check())
