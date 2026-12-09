r"""estimate.py — λ の推定値に**種別**(上界 / 下界 / 等号)を付ける型

なぜ要るか
----------
この案件で犯した 6 回目の誤りは、前の 5 回と**種類が違う**。

> `λ_core = 2` を「解消器・τ の LP・層の公式の三経路が一致する真値」と書いた。
> **三つとも上界だった。**

上界をいくつ並べても下界にはならない。原因は λ を素の `Rational` で持ち回り、
その値が「上界なのか下界なのか等号なのか」が型に現れていなかったことである。
この型はそれをコードに強制する。

規則
----
======================  ==========================================
演算                    種別
======================  ==========================================
``min(upper, upper)``   upper   ← **今回の誤りはここ**
``max(lower, lower)``   lower
``min(lower, lower)``   lower(ただし弱くなる。警告する)
``upper + exact``       upper
``lower + exact``       lower
``exact + exact``       exact
``upper + lower``       **エラー**(意味を持たない)
``min(upper, lower)``   **エラー**
``upper == lower``      ここで初めて **exact に昇格できる**
======================  ==========================================

最後の行が本質である。**上界と下界が一致したときだけ真値を主張できる。**

使い方
------
    reg  = Est.exact(Rational(5, 2), "正則消去 5 回 (陰関数定理、等号)")
    core = Est.upper(Rational(2),    "解消器 (探索が不完備)")
    tau  = Est.upper(Rational(2),    "tau の LP")
    lo   = Est.lower(Rational(1, 2), "L2 + Singular, k=1")

    best_upper = Est.min_upper(core, tau)        # upper 2
    lam = reg + best_upper                       # upper 9/2
    rng = Interval(reg + lo, lam)                # [3, 9/2]
    rng.exact_value()                            # None (一致していない)

`λ_reg` が `exact` なのは、各 `_eliminate_regular` の一歩が陰関数定理による
消去 (`g = A·v + B`、`A(0) ≠ 0`) で**ちょうど 1/2 を与える等号**だからである。
この案件で唯一の等号の証明書は「core 空 + 正則消去が尽きた」(codim 3 の層で
`λ = 4`)で、それは値の一致ではなく**構造からの等号**だった。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import sympy as sp

__all__ = ["Kind", "Est", "Interval", "EstimateError", "self_check"]

Kind = str          # "upper" | "lower" | "exact"
_KINDS = ("upper", "lower", "exact")


class EstimateError(TypeError):
    """種別の混ぜ方が意味を持たないときに投げる。"""


@dataclass(frozen=True)
class Est:
    """種別つきの推定値。`value` は有理数、`kind` は upper / lower / exact。"""

    value: sp.Rational
    kind: Kind
    witness: str = ""
    notes: tuple = ()

    def __post_init__(self):
        if self.kind not in _KINDS:
            raise EstimateError(f"kind は {_KINDS} のいずれか: {self.kind!r}")
        object.__setattr__(self, "value", sp.Rational(self.value))

    # --- 作る ---------------------------------------------------------
    @staticmethod
    def upper(value, witness: str = "") -> "Est":
        return Est(value, "upper", witness)

    @staticmethod
    def lower(value, witness: str = "") -> "Est":
        return Est(value, "lower", witness)

    @staticmethod
    def exact(value, witness: str = "") -> "Est":
        return Est(value, "exact", witness)

    # --- 足す ---------------------------------------------------------
    def __add__(self, other: "Est") -> "Est":
        if not isinstance(other, Est):
            raise EstimateError("Est 同士でのみ足せます")
        a, b = self.kind, other.kind
        if {a, b} == {"upper", "lower"}:
            raise EstimateError(
                "upper と lower は足せません(意味を持たない)。"
                " 上界どうし / 下界どうしを足してから Interval にすること")
        if a == "exact" and b == "exact":
            k = "exact"
        elif "upper" in (a, b):
            k = "upper"
        else:
            k = "lower"
        w = f"({self.witness}) + ({other.witness})" if (self.witness or
                                                        other.witness) else ""
        return Est(self.value + other.value, k, w,
                   tuple(self.notes) + tuple(other.notes))

    # --- 最良を取る ---------------------------------------------------
    @staticmethod
    def min_upper(*ests: "Est") -> "Est":
        r"""**上界どうしの最小**。これが上界であることを型で明示する。

        `min(upper, upper) = upper`。**ここを「真値」と読んだのが 6 回目の
        誤りだった。** 上界が何個一致しても下界にはならない。
        """
        es = [e for e in ests if e is not None]
        if not es:
            raise EstimateError("空です")
        bad = [e for e in es if e.kind == "lower"]
        if bad:
            raise EstimateError(
                "min_upper に lower を混ぜられません: "
                + ", ".join(e.witness or str(e.value) for e in bad))
        best = min(es, key=lambda e: e.value)
        # exact が最小ならそれは等号のまま (より小さい等号は上界も確定させる)
        k = "exact" if best.kind == "exact" else "upper"
        w = best.witness
        n = tuple(f"他の上界: {e.value} ({e.witness})" for e in es if e is not best)
        return Est(best.value, k, w, n)

    @staticmethod
    def max_lower(*ests: "Est") -> "Est":
        """**下界どうしの最大**。`max(lower, lower) = lower`。"""
        es = [e for e in ests if e is not None]
        if not es:
            raise EstimateError("空です")
        bad = [e for e in es if e.kind == "upper"]
        if bad:
            raise EstimateError(
                "max_lower に upper を混ぜられません: "
                + ", ".join(e.witness or str(e.value) for e in bad))
        best = max(es, key=lambda e: e.value)
        k = "exact" if best.kind == "exact" else "lower"
        n = tuple(f"他の下界: {e.value} ({e.witness})" for e in es if e is not best)
        return Est(best.value, k, best.witness, n)

    def __str__(self) -> str:
        sym = {"upper": "<=", "lower": ">=", "exact": "="}[self.kind]
        return f"lambda {sym} {self.value}" + (f"  [{self.witness}]"
                                               if self.witness else "")


@dataclass
class Interval:
    """`[下界, 上界]`。一致したときだけ等号を主張できる。"""

    low: Optional[Est] = None
    high: Optional[Est] = None
    notes: List[str] = field(default_factory=list)

    def __post_init__(self):
        if self.low is not None and self.low.kind == "upper":
            raise EstimateError("low に upper を置けません")
        if self.high is not None and self.high.kind == "lower":
            raise EstimateError("high に lower を置けません")
        if (self.low is not None and self.high is not None
                and self.low.value > self.high.value):
            raise EstimateError(
                f"下界 {self.low.value} が上界 {self.high.value} を超えています。"
                " どちらかが不健全です(**これは実装のバグの徴候**)")

    def exact_value(self) -> Optional[sp.Rational]:
        r"""**上界と下界が一致したときだけ**値を返す。それ以外は None。

        これがこの型の存在理由である。
        """
        # `exact` は上界と下界を兼ねるので、片側だけでも値が決まる
        # (「core 空 + 正則消去が尽きた」が典型)。先にこれを見る。
        if self.low is not None and self.low.kind == "exact":
            return self.low.value
        if self.high is not None and self.high.kind == "exact":
            return self.high.value
        if self.low is None or self.high is None:
            return None
        if self.low.value == self.high.value:
            return self.low.value
        return None

    def report(self) -> str:
        L = []
        v = self.exact_value()
        if v is not None:
            src = ("下界と上界の一致" if (self.low and self.high and
                                        self.low.kind != "exact" and
                                        self.high.kind != "exact")
                   else "構造からの等号")
            L.append(f"  **lambda = {v} (厳密)**  — 根拠: {src}")
            if self.low:
                L.append(f"    下界: {self.low}")
            if self.high:
                L.append(f"    上界: {self.high}")
        else:
            lo = str(self.low.value) if self.low else "?"
            hi = str(self.high.value) if self.high else "?"
            L.append(f"  lambda in [{lo}, {hi}]  — **厳密ではない**")
            if self.low:
                L.append(f"    下界: {self.low}")
            if self.high:
                L.append(f"    上界: {self.high}")
            L.append("    上界が何個一致しても下界にはなりません。"
                     "等号は下界と上界が一致したときだけです")
        for n in self.notes:
            L.append(f"    - {n}")
        return "\n".join(L)


# ----------------------------------------------------------------------

def self_check(verbose: bool = True) -> int:
    """**混ぜてはいけないものを混ぜたらエラーになるか**が検査の本体。"""
    R = sp.Rational
    bad = 0

    def chk(name, fn, want):
        nonlocal bad
        try:
            got = fn()
            ok = (want != "ERROR" and got == want)
        except EstimateError:
            got, ok = "ERROR", (want == "ERROR")
        except Exception as e:                                 # noqa: BLE001
            got, ok = f"{type(e).__name__}", False
        if not ok:
            bad += 1
        if verbose:
            print(f"  {name:48s} 期待 {str(want):>12s} 得 {str(got):>12s} "
                  + ("o" if ok else "**NG**"))

    u2 = Est.upper(2, "解消器")
    u2b = Est.upper(2, "tau の LP")
    u2c = Est.upper(2, "層の公式")
    l_half = Est.lower(R(1, 2), "L2+Singular")
    e_reg = Est.exact(R(5, 2), "正則消去")

    # **6 回目の誤りの再現**: 三つの上界の一致は upper のままで exact にならない
    chk("min(upper,upper,upper) の種別", lambda: Est.min_upper(u2, u2b, u2c).kind,
        "upper")
    chk("min(upper,upper,upper) の値", lambda: Est.min_upper(u2, u2b, u2c).value,
        R(2))
    chk("min_upper に lower を混ぜる", lambda: Est.min_upper(u2, l_half).kind,
        "ERROR")
    chk("max_lower に upper を混ぜる", lambda: Est.max_lower(l_half, u2).kind,
        "ERROR")
    chk("upper + lower", lambda: (u2 + l_half).kind, "ERROR")
    chk("exact + upper の種別", lambda: (e_reg + u2).kind, "upper")
    chk("exact + lower の種別", lambda: (e_reg + l_half).kind, "lower")
    chk("exact + exact の種別", lambda: (e_reg + Est.exact(1, "x")).kind, "exact")
    chk("exact + upper の値", lambda: (e_reg + u2).value, R(9, 2))

    # Interval
    iv = Interval(low=e_reg + l_half, high=e_reg + u2)
    chk("[3, 9/2] は厳密でない", lambda: iv.exact_value(), None)
    iv2 = Interval(low=Est.lower(4, "下界"), high=Est.upper(4, "上界"))
    chk("下界と上界が一致 -> 厳密", lambda: iv2.exact_value(), R(4))
    iv3 = Interval(low=None, high=Est.exact(4, "core 空 + 消去が尽きた"))
    chk("構造からの等号 -> 厳密", lambda: iv3.exact_value(), R(4))
    chk("下界 > 上界 はエラー",
        lambda: Interval(low=Est.lower(3, "x"), high=Est.upper(2, "y")),
        "ERROR")
    chk("low に upper を置く", lambda: Interval(low=u2, high=u2), "ERROR")

    n = 14
    print(f"\n自己検査: {n-bad}/{n} " + ("通過" if bad == 0 else
                                       f"**{bad} 件 失敗**"))
    if verbose and bad == 0:
        print("\n実例 (この案件の現状):")
        print(Interval(low=e_reg + l_half, high=e_reg + u2,
                       notes=["core に原点以外の中心が 17 個残っている "
                              "(解消が不完備)"]).report())
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(self_check())
