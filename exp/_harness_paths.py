r"""exp/_harness_paths.py — ハーネスが使う本体 API の解決を 1 箇所に集める

なぜこのファイルがあるか
------------------------
ハーネス側のスクリプトは以前 `sys.path.insert(0, "<repo>")` で平坦な
モジュールを直接 import していた。パッケージ化後はそれが使えないので、
import をすべてここに集約する。**置き場所の推測が外れていても直すのは
このファイルだけ**で済むようにしてある。

確定している対応 (頂いた `rlct/` の木から)
------------------------------------------
    rlct.models.torch_rlct      torch_local_rlct
    rlct.models.nn_rlct         local_rlct_from_ideal など
    rlct.closers.core_cap       core_cap, apply_cap
    rlct.closers.strata_closer  lambda_dln_strata
    rlct.closers.lc_filter      lc_bounds
    rlct.core.certify           rlct_certified

**未確定の 2 系統 (ここだけ確認してください)**
----------------------------------------------
1. `lambda_dln` — 旧 `dln.py` (DLN の閉じた式)。候補を順に試す。
2. `project_to_stratum` / `make_data` / `make_teacher` / `_torch_model`
   — 旧 `stage_dln.py`。`rlct/data.py` が最有力だが未確認。

外れていた場合は下の `_CANDIDATES` に正しいモジュール名を 1 行足すだけ。
"""
from __future__ import annotations

import importlib
from typing import Any

# (論理名, [候補モジュール...], [その中の属性名...])
_CANDIDATES: list[tuple[str, list[str], list[str]]] = [
    # --- 確定 ---------------------------------------------------------
    ("torch_local_rlct", ["rlct.models.torch_rlct"], ["torch_local_rlct"]),
    ("fiber_ideal_from_torch", ["rlct.models.torch_rlct"],
     ["fiber_ideal_from_torch"]),
    ("core_cap", ["rlct.closers.core_cap"], ["core_cap"]),
    ("apply_cap", ["rlct.closers.core_cap"], ["apply_cap"]),
    ("lambda_dln_strata", ["rlct.closers.strata_closer"],
     ["lambda_dln_strata"]),
    ("lc_bounds", ["rlct.closers.lc_filter"], ["lc_bounds"]),
    ("rlct_certified", ["rlct.core.certify"], ["rlct_certified"]),
    # --- 未確定: 旧 dln.py -------------------------------------------
    ("lambda_dln", ["rlct.closers.dln_oracle", "rlct.data", "rlct.dln",
                    "bench.dln", "dln"], ["lambda_dln"]),
    # --- 未確定: 旧 stage_dln.py --------------------------------------
    ("project_to_stratum", ["rlct.data", "exp.stage_dln", "stage_dln"],
     ["project_to_stratum"]),
    ("make_data", ["rlct.data", "exp.stage_dln", "stage_dln"], ["make_data"]),
    ("make_teacher", ["rlct.data", "exp.stage_dln", "stage_dln"],
     ["make_teacher"]),
    ("torch_model_from_weights", ["rlct.data", "exp.stage_dln", "stage_dln"],
     ["torch_model_from_weights", "_torch_model"]),
]

_resolved: dict[str, Any] = {}
_errors: dict[str, str] = {}


def _resolve(name: str) -> Any:
    if name in _resolved:
        return _resolved[name]
    for entry in _CANDIDATES:
        if entry[0] != name:
            continue
        _, modules, attrs = entry
        tried = []
        for mod_name in modules:
            try:
                mod = importlib.import_module(mod_name)
            except ImportError as e:
                tried.append(f"{mod_name} (import 失敗: {e})")
                continue
            for attr in attrs:
                if hasattr(mod, attr):
                    obj = getattr(mod, attr)
                    _resolved[name] = obj
                    return obj
            tried.append(f"{mod_name} (属性 {attrs} が無い)")
        _errors[name] = "; ".join(tried)
        raise ImportError(
            f"{name} が見つかりません。試した候補: {'; '.join(tried)}\n"
            f"  -> exp/_harness_paths.py の _CANDIDATES に正しい "
            f"モジュール名を足してください。")
    # モジュール __getattr__ は未知の名前に AttributeError を返さないと
    # import 機構 (__path__, __all__ などの探索) が壊れる。
    raise AttributeError(f"{name} は _CANDIDATES に登録されていません")


def __getattr__(name: str) -> Any:        # PEP 562
    if name.startswith("__"):
        raise AttributeError(name)
    return _resolve(name)


def check(verbose: bool = True) -> bool:
    """全シンボルが解決できるかを確認する。配置を変えたらまずこれを実行。"""
    ok = True
    for entry in _CANDIDATES:
        name = entry[0]
        try:
            obj = _resolve(name)
            if verbose:
                print(f"  o {name:<24} <- {getattr(obj, '__module__', '?')}")
        except ImportError as e:
            ok = False
            print(f"  X {name:<24} {e}")
    return ok


class _LCFilter:
    """旧 `lc_filter` モジュールの名前空間シム (`lc_filter.lc_bounds(...)`)。"""

    def __getattr__(self, name: str) -> Any:
        import importlib
        for mod in ("rlct.closers.lc_filter", "lc_filter"):
            try:
                m = importlib.import_module(mod)
            except ImportError:
                continue
            if hasattr(m, name):
                return getattr(m, name)
        raise ImportError(f"lc_filter.{name} が見つかりません")


lc_filter = _LCFilter()


class _NNRlct:
    """旧 `nn_rlct` モジュールの名前空間シム。

    `core_probe.py` が縮約の内部関数 (`_linear_reduce`, `_gauge_fix`,
    `_eliminate_regular`) を直接呼ぶため。解消の前段だけを走らせて
    core の g と rank J(0) を取るのに使う。
    """

    def __getattr__(self, name: str) -> Any:
        import importlib
        for mod in ("rlct.models.nn_rlct", "nn_rlct"):
            try:
                m = importlib.import_module(mod)
            except ImportError:
                continue
            if hasattr(m, name):
                return getattr(m, name)
        raise ImportError(
            f"nn_rlct.{name} が見つかりません。試した候補: "
            f"rlct.models.nn_rlct, nn_rlct")


nn_rlct = _NNRlct()


class _StageDLN:
    """旧 `stage_dln` モジュールの名前空間シム。

    ハーネスは `stage_dln.project_to_stratum(...)` のように
    モジュール修飾で呼ぶので、同じ書き方を保てるようにする。
    実体は `_CANDIDATES` が解決する (`rlct.data` が最有力)。
    """

    def __getattr__(self, name: str) -> Any:
        alias = {"_torch_model": "torch_model_from_weights"}
        return _resolve(alias.get(name, name))


stage_dln = _StageDLN()


def disable_broken_pulp() -> None:
    """ILP ソルバが壊れている環境で中心選択をフォールバックさせる。

    元は `cap_soundness.py` に置いていたが、複数のハーネスが使うので
    ここへ移した。
    """
    try:
        import pulp                                        # noqa: F401
    except Exception:                                      # noqa: BLE001
        return
    try:
        import pulp
        if not pulp.listSolvers(onlyAvailable=True):
            pulp.LpProblem = None                          # type: ignore
    except Exception:                                      # noqa: BLE001
        pass


if __name__ == "__main__":
    import sys
    print("=== 本体 API の解決確認 ===")
    sys.exit(0 if check() else 1)
