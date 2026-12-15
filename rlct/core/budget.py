r"""計算予算 —— **どこで打ち切ったか**を必ず残す。

## なぜ要るか

任意の多項式に対する特異点解消は、原理的には有限回で終わるが**その回数が
見積もれない**(Bierstone–Milman の不変量は二重指数的になりうる)。そこで
時間や深さで打ち切ることになるが、打ち切ったときに

> 打ち切りが出力の上界・下界・証明書に**厳密に反映されているか**

が分からないと、試行錯誤が止まらない。`deepseek/limitation.md` が
`uncertain` フラグと `budget_log` で可視化しようとしていたのはこの点で、
本モジュールはその考え方を取り入れたものである。

## 方針

- 予算は**ひとつのオブジェクト**にまとめ、呼び出しの度に `check()` を通す。
- 超えたら例外を投げるのではなく、呼び出し側が
  `rlct/core/partial.py` の `PartialResult` に**種別つきの上界・下界**として
  畳み込む。「失敗」ではなく「ここまでは言える」を返す。
- どの段で何秒使ったかを `log` に残す。予算を増やしたとき**どこが伸びたか**
  が分かるようにするため。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

__all__ = ["Budget", "BudgetExhausted"]


class BudgetExhausted(Exception):
    """予算を使い切った。**値を壊さずに**上位へ伝えるための合図。"""

    def __init__(self, label: str, kind: str, detail: str = ""):
        super().__init__(f"予算を使い切りました ({kind}) at '{label}': {detail}")
        self.label = label
        self.kind = kind            # 'calls' | 'seconds' | 'charts' | 'depth'
        self.detail = detail


@dataclass
class Budget:
    r"""計算予算と、その使われ方の記録。

    `max_*` のどれかを超えると、次の `check()` で `BudgetExhausted` を送出する。
    **例外を投げるのは制御のためだけ**で、呼び出し側はこれを捕まえて
    `PartialResult` に変換する責任がある(例外を素通しすると、予算切れが
    「計算できなかった」として伝わってしまい、上界・下界の情報が失われる)。
    """

    max_seconds: Optional[float] = None
    max_calls: Optional[int] = None
    max_charts: Optional[int] = None
    label: str = ""
    calls: int = 0
    charts: int = 0
    start: float = field(default_factory=time.time)
    log: List[Dict[str, Any]] = field(default_factory=list)
    exhausted_at: Optional[Dict[str, Any]] = None

    def elapsed(self) -> float:
        return time.time() - self.start

    def check(self, label: str, *, charts: int = 0) -> None:
        """1 手進むたびに呼ぶ。超えていれば `BudgetExhausted`。"""
        self.calls += 1
        self.charts += charts
        el = self.elapsed()
        rec = {"label": label, "calls": self.calls, "charts": self.charts,
               "elapsed": round(el, 2)}
        # ログは無限には伸ばさない (最後の 200 件 + 先頭の 50 件を残す)
        if len(self.log) < 50 or len(self.log) % 1 == 0:
            self.log.append(rec)
            if len(self.log) > 250:
                del self.log[50:len(self.log) - 200]
        for kind, cur, cap in (("seconds", el, self.max_seconds),
                               ("calls", self.calls, self.max_calls),
                               ("charts", self.charts, self.max_charts)):
            if cap is not None and cur > cap:
                self.exhausted_at = dict(rec, kind=kind, cap=cap)
                raise BudgetExhausted(label, kind, f"{cur} > {cap}")

    def spent(self) -> Dict[str, Any]:
        return {"calls": self.calls, "charts": self.charts,
                "seconds": round(self.elapsed(), 2),
                "exhausted_at": self.exhausted_at}

    def report(self) -> str:
        s = self.spent()
        L = [f"予算: 呼び出し {s['calls']} 回、チャート {s['charts']} 個、"
             f"{s['seconds']} 秒"]
        caps = [f"{k}≤{v}" for k, v in
                (("秒", self.max_seconds), ("呼び出し", self.max_calls),
                 ("チャート", self.max_charts)) if v is not None]
        if caps:
            L.append("  上限: " + ", ".join(caps))
        if self.exhausted_at:
            e = self.exhausted_at
            L.append(f"  **使い切った**: {e['kind']} が上限 {e['cap']} を超過 "
                     f"(段 '{e['label']}'、{e['elapsed']} 秒時点)")
        else:
            L.append("  使い切っていない (予算内で終わった)")
        return "\n".join(L)
