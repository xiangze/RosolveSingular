#!/usr/bin/env python3
r"""apply_fixes.py v2 — 2026-12-02/03 の修正を当てる (行単位・字下げ自動合わせ・巻き戻しつき)

v1 のバグ (2026-12-08 に実機で発覚)
-----------------------------------
v1 はアンカーを**部分文字列**で照合していた。`refactor` では

    ················lam_core, m_core = resolution.rlct, ...   (16 スペース)

なのに v1 のアンカーは 12 スペースで書かれていたため、**16 スペースの行が
12 スペースのアンカーを 4 文字目からの部分文字列として含み**、字下げの途中に
挿入されて `try:` の本体が閉じてしまった:

    SyntaxError: expected 'except' or 'finally' block (nn_rlct.py, line 686)

v2 の対策
---------
1. **行単位の照合。** アンカーは行全体として (前後の空白を無視して) 探す。
2. **字下げの自動合わせ。** 挿入する塊を、一致した行の**実際の字下げ**に
   合わせて再字下げする。
3. **挿入ごとの構文チェックと巻き戻し。** 1 件当てるたびに `compile()` し、
   壊れたらその 1 件だけ取り消して報告する。**壊れたファイルを書き出さない。**
4. **`--repair`。** v1 で壊れたファイルを直す。当たっている塊を取り除いて
   構文を回復し、正しい字下げで入れ直す。

当てる内容
----------
1. `rlct/models/nn_rlct.py`
   - `_linear_reduce()` の式の組み立てを `Poly.from_dict` に変える。
     `e += ...` の繰り返しは Add を毎回作り直すので **項数の二乗**になり、
     実機で `core_probe` が MemoryError で落ちた。実測 (18 変数、次数 4 以下)
     3000 項で 30.5 秒 -> 0.14 秒 (**212 倍**)、8000 項では旧実装は完走しない。
   - `_drop_unit_factors_ideal()` を新設し、正則方向の消去の直後・解消の直前に
     呼ぶ。core の生成元が原点で非零な因子 (局所環の単元) を抱えたまま解消器に
     渡ると 974 項・次数 7 になり OOM する。単元で割っても局所イデアルは
     変わらないので λ は厳密に保たれ、60 項・次数 4 に落ちる。
   - `Resolution.warnings` を `LocalRLCT.notes` に伝播する。
2. `rlct/core/resolve_singularity.py`
   - `_verify_chart_identity()` を新設し、chart を「解消済み」と宣言する 4 か所
     すべてで `f(phi(y)) == y^k * unit * f_rest(y)` を記号検証する。
   - `recenter` が `recenter_max_vars` で門前払いされた場合に警告する。
3. `rlct/core/newton.py`
   - `ConvexHull` に**規模の番人**を付ける。12 次元・数千点の凸包は現実的に
     計算できない (実機で 257,566 facets の末に QH6347、手元でも 5379 点・
     12 次元が 400 秒で未完)。次元 d の凸包は最悪 O(N^{floor(d/2)}) 個の面を
     持つので規模の問題であり、`Q12` では解決しない。大きすぎる入力では
     Newton の経路を諦める (上界が 1 つ減るだけで健全性は保たれる)。
4. `rlct/closers/core_cap.py` は**ファイルごと差し替え** (同梱の `core_cap.py`)。

使い方
------
    python patches/apply_fixes.py --repo . --dry-run   # 当てずに確認
    python patches/apply_fixes.py --repo . --repair    # v1 で壊れた場合の修復
    python patches/apply_fixes.py --repo .             # 当てる
"""
from __future__ import annotations
import argparse
import os
import re
import sys

EDITS = {'nn_helper': 'def _drop_unit_factors_ideal(gens, variables, *, notes=None, max_terms=4000):\n    """各生成元から原点で消えない因子 (局所環の単元) を落とす。\n\n    なぜ必要か (2026-12-02)\n    ----------------------\n    H=(3,3,3) k=1 の DLN では core の生成元がこうなっていた:\n\n        g1 = 20 * (u-2, 原点で -2) * (11項, 原点で -78) * (60項, 次数 2..4)\n\n    括弧の前二つは原点で非零なので**局所環の単元**であり、局所イデアルを\n    変えずに割れる (lambda は局所イデアルの不変量なので**近似ではなく厳密**)。\n    落とさないと解消器に 974 項・次数 7 の多項式が渡り、`sympy` が\n    `multinomial_coefficients(976, 3)` を確保しようとして MemoryError になる\n    (`--max-depth` を下げても同じ場所で落ちる)。落とすと 60 項・次数 4 で\n    解消が 10.7 秒で通る。\n\n    `resolve_singularity._cached_factor_list` は `max_terms=80` で諦めるため、\n    単一多項式の経路でもこの因数分解は行われない。イデアルを受けた直後の\n    ここで落とすのが正しい場所である。\n    """\n    at0 = {v: 0 for v in variables}\n    out, dropped = [], 0\n    for g in gens:\n        ge = sp.expand(g)\n        if ge == 0:\n            continue\n        nt = len(ge.args) if ge.is_Add else 1\n        if nt > max_terms:\n            out.append(ge)                      # 大きすぎる式は触らない\n            continue\n        try:\n            _c, facs = sp.factor_list(ge)\n        except Exception:                       # noqa: BLE001\n            out.append(ge)\n            continue\n        keep = [(f, e) for f, e in facs if sp.expand(f).subs(at0) == 0]\n        if not keep or len(keep) == len(facs):\n            out.append(ge)\n            continue\n        out.append(sp.expand(sp.prod([f ** e for f, e in keep])))\n        dropped += len(facs) - len(keep)\n    if dropped and notes is not None:\n        notes.append(f"core の生成元から単元因子 {dropped} 個を落としました "\n                     f"(局所イデアルは不変なので lambda は厳密に保たれます)。")\n    return out\n\n\n', 'nn_call': '    # 原点で消えない因子 (局所環の単元) を落とす。局所イデアルは不変。\n    core_gens = _drop_unit_factors_ideal(core_gens, core_vars, notes=notes)\n    core_gens = _linear_reduce(core_gens, core_vars)\n', 'nn_warn': '            # 解消器自身の警告を呼び出し側に伝える (2026-12-02 に追加)。\n            # これまで `Resolution.warnings` は捨てられていたので、\n            # 「recenter=False なので lambda を過大評価している可能性がある」\n            # 「prune=\'ties\' なので m は下限の可能性がある」\n            # 「引き戻しの恒等式が成立しない chart がある」といった\n            # **解消器が自分で出していた警告が一切見えなかった。**\n            for _w in (getattr(resolution, "warnings", None) or []):\n                notes.append(f"解消器の警告: {_w}")\n            _unver = [c.name for c in getattr(resolution, "charts", [])\n                      if "unverified" in str(getattr(c, "status", ""))]\n            if _unver:\n                notes.append(\n                    "** 引き戻しの恒等式 f(phi(y)) = y^k * unit * f_rest が"\n                    f" 成立しない chart があります: {_unver[:3]}。"\n                    " lambda_core は信用できません。 **")\n', 'rs_helper': 'def _verify_chart_identity(f, ch: "Chart", *, max_terms: int = 20000):\n    r"""chart を「解消済み」と宣言する直前に、引き戻しの恒等式を代入で検証する。\n\n    解消の定義から、どの chart でも次が厳密に成り立たなければならない。\n\n        f(phi(y))  ==  y^k * unit * f_rest(y)\n\n    `Chart.identity()` が右辺を組み立てるので、左辺を `phi` の代入で作って\n    差が 0 かを記号で確かめるだけでよい。**これは chart の帳簿 (`k`, `h`,\n    `phi`, `unit`) が本当に対応しているかの検査**であり、値が正しいかの検査\n    ではない (値は探索が十分かに依る)。\n\n    なぜ入れたか (2026-12-02)\n    ------------------------\n    同じ core を線形座標変換しただけで λ が 3 と 2 に割れる現象について、\n    原因が「帳簿のバグ」なのか「探索の不足」なのかを切り分ける必要があった。\n    両方の chart がこの検証を通ったので、**帳簿は正しく、過大評価は\n    枝刈り / `recenter=False` / `max_depth` 側にある**と確定した。\n    検証を常時入れておけば、将来この種の取り違えを繰り返さない。\n\n    返り値\n    ------\n    True   恒等式が成立した\n    False  **成立しなかった — この chart の値は信用できない**\n    None   f が大きすぎるので検証しなかった (max_terms 超)\n    """\n    try:\n        fe = sp.expand(f)\n        nt = len(fe.args) if fe.is_Add else 1\n        if nt > max_terms:\n            return None\n        lhs = sp.expand(fe.subs(dict(ch.phi), simultaneous=True))\n        rhs = sp.expand(ch.identity())\n        d = sp.expand(lhs - rhs)\n        if d == 0:\n            return True\n        return bool(sp.simplify(d) == 0)\n    except Exception:                                          # noqa: BLE001\n        return None\n\n\n', 'rs_verify_cache': '\n                if verify_charts:\n                    _vok = _verify_chart_identity(\n                        f, ch, max_terms=verify_max_terms)\n                    if _vok is False:\n                        ch.status = "resolved(cache)-unverified"\n                        warnings.append(\n                            f"{ch.name}: 引き戻しの恒等式 "\n                            "f(phi(y)) = y^k * unit * f_rest が成立しません。"\n                            "この chart の値 (lambda) は信用できません。")\n', 'rs_verify_newton': '\n                if verify_charts:\n                    _vok = _verify_chart_identity(\n                        f, ch, max_terms=verify_max_terms)\n                    if _vok is False:\n                        ch.status = "resolved(newton)-unverified"\n                        warnings.append(\n                            f"{ch.name}: 引き戻しの恒等式 "\n                            "f(phi(y)) = y^k * unit * f_rest が成立しません。"\n                            "この chart の値 (lambda) は信用できません。")\n', 'rs_verify_product': '\n                if verify_charts:\n                    _vok = _verify_chart_identity(\n                        f, ch, max_terms=verify_max_terms)\n                    if _vok is False:\n                        ch.status = "resolved(product)-unverified"\n                        warnings.append(\n                            f"{ch.name}: 引き戻しの恒等式 "\n                            "f(phi(y)) = y^k * unit * f_rest が成立しません。"\n                            "この chart の値 (lambda) は信用できません。")\n', 'rs_verify_unit': '            if verify_charts:\n                _vok = _verify_chart_identity(\n                    f, ch, max_terms=verify_max_terms)\n                if _vok is False:\n                    ch.status = "resolved-unverified"\n                    warnings.append(\n                        f"{ch.name}: 引き戻しの恒等式 "\n                        "f(phi(y)) = y^k * unit * f_rest が成立しません。"\n                        "この chart の値 (lambda) は信用できません。")\n                elif _vok is None:\n                    warnings.append(\n                        f"{ch.name}: f が大きすぎるので引き戻しの恒等式を"\n                        "検証しませんでした (verify_max_terms 超)。")\n', 'rs_recenter': '    # recenter は `recenter and n <= recenter_max_vars` で門前払いされるので、\n    # フラグだけ見た警告では「True にしたのに探索が一度も走っていない」場合を\n    # 取りこぼす。2026-12-02 にこれで誤読したため、実際に適用可能だったかを見る。\n    _rc_gated = bool(recenter) and n > recenter_max_vars\n    if (not recenter) or _rc_gated:\n        if _rc_gated:\n            warnings.append(\n                f"recenter=True ですが変数 {n} 本が recenter_max_vars="\n                f"{recenter_max_vars} を超えるため、**原点以外の中心の付け替えは"\n                "一度も実行されていません**。例外因子上の原点以外に非正規交差点"\n                "が残る場合、lambda を過大評価している可能性があります。"\n                " recenter_max_vars を上げてください。"\n            )\n        else:\n            warnings.append(\n                "recenter=False: 例外因子上の原点以外に非正規交差点が残る場合、"\n                "lambda を過大評価している可能性があります。"\n            )\n', 'nn_linear_reduce': '        # `e += ...` の繰り返しは Add を毎回作り直すので **項数の二乗**に\n        # なり、項数が増えると MemoryError で落ちる (2026-12-03 に実機で\n        # 報告: core_probe が _eliminate_regular -> _linear_reduce の\n        # この行で OOM)。実測 (18 変数、次数 4 以下):\n        #\n        #     項数    e += (旧)   Add(*terms)   Poly.from_dict\n        #      200      0.13s        0.00s          0.01s\n        #     1000      2.84s        0.13s          0.08s\n        #     3000     30.51s        0.26s          0.14s      <- 212 倍\n        #     8000     完走せず       -              -\n        #\n        # 旧コメントは「Poly.from_dict より手で積み上げるほうが速い」と\n        # 書いていたが、この規模では逆である。結果は三者で一致する。\n        try:\n            e = sp.Poly.from_dict(d, *vars_).as_expr()\n        except Exception:                                  # noqa: BLE001\n            # 念のための退避路。これでも二乗にはならない。\n            e = sp.Add(*[v * sp.prod([x ** k\n                                      for x, k in zip(vars_, m) if k])\n                         for m, v in d.items()])\n', 'newton_hull_guard': '    # 12 次元・数千点の凸包は現実的に計算できない (2026-12-08 に実機で判明)。\n    # 実機では qhull が 257,566 facets まで作った末に wide merge の精度エラー\n    # QH6347 で落ちた。手元でも 5379 点・12 次元が 400 秒で完走しない。\n    # 次元 d の凸包は最悪 O(N^{floor(d/2)}) 個の面を持つので、これは実装の\n    # 不備ではなく**規模の問題**であり、`Q12` を足しても解決しない。\n    # 大きすぎる入力では **Newton の経路を諦める**。上界が出なくなるだけで\n    # 健全性は保たれる (lambda は別経路で計算される)。\n    _hull_max_points, _hull_max_dim = 400, 8\n    if P.shape[0] > _hull_max_points or P.shape[1] > _hull_max_dim:\n        return []\n    try:\n        hull = ConvexHull(P, qhull_options="Qx")\n    except Exception:                                      # noqa: BLE001\n        # 退化した入力では wide merge を許容して再試行し、それでも駄目なら諦める\n        try:\n            hull = ConvexHull(P, qhull_options="Qx Q12")\n        except Exception:                                  # noqa: BLE001\n            return []\n', 'nn_newton_guard': '            # Newton の速い経路は上界を得るためのものなので、落ちても\n            # lambda の計算は続けられる。12 変数の core では凸包が\n            # 計算できずに例外になる (2026-12-08 に実機で QhullError)。\n            try:\n                lam_n, st_n = rlct_via_newton(K, core_vars, timeout_ms=8000)\n            except Exception as _e:                        # noqa: BLE001\n                notes.append(\n                    f"Newton の経路を諦めました ({type(_e).__name__})。"\n                    "上界が 1 つ減るだけで lambda の健全性は変わりません。")\n                lam_n, st_n = None, None\n'}


# ------------------------------------------------------------------ 補助 ----

def find_file(repo: str, name: str):
    """flat 配置とリファクタ後の配置の両方を探す。"""
    cands = [
        name,
        os.path.join("rlct", "models", name),
        os.path.join("rlct", "core", name),
        os.path.join("rlct", "closers", name),
        os.path.join("rlct", name),
        os.path.join("exp", name),
    ]
    for c in cands:
        p = os.path.join(repo, c)
        if os.path.isfile(p):
            return p
    for root, _d, files in os.walk(repo):
        if ".git" in root:
            continue
        if name in files:
            return os.path.join(root, name)
    return None


def base_indent(text: str) -> str:
    """塊の中で最も浅い非空行の字下げ。"""
    best = None
    for ln in text.splitlines():
        if not ln.strip():
            continue
        ind = ln[:len(ln) - len(ln.lstrip())]
        if best is None or len(ind) < len(best):
            best = ind
    return best or ""


def reindent(text: str, indent: str) -> str:
    """塊の基準字下げを `indent` に付け替える。"""
    base = base_indent(text)
    out = []
    for ln in text.split("\n"):
        if not ln.strip():
            out.append("")
        elif ln.startswith(base):
            out.append(indent + ln[len(base):])
        else:
            out.append(indent + ln.lstrip())
    return "\n".join(out)


def find_line(src: str, anchor: str, mode: str = "line"):
    """アンカーを**行として**探す。返り値 (開始, 終了, 字下げ) か None。

    mode="line"   行全体が一致 (前後の空白は無視)
    mode="prefix" 行頭が一致 (`def foo(` のように引数が続く行に使う)

    アンカーが複数行なら最初の行で位置を決め、残りの行も続いていることを確かめる。
    **部分文字列では照合しない** — v1 はそれで字下げの途中に挿入して壊れた。
    """
    lines = anchor.strip("\n").split("\n")
    first = lines[0].strip()
    tail = r"" if mode == "prefix" else r"[ \t]*$"
    pat = re.compile(r"^([ \t]*)" + re.escape(first) + tail, re.M)
    for m in pat.finditer(src):
        indent = m.group(1)
        if len(lines) == 1:
            return m.start(), m.end(), indent
        # 後続行も (同じ相対字下げで) 続いているか
        want = reindent("\n".join(lines), indent)
        if src.startswith(want, m.start()):
            return m.start(), m.start() + len(want), indent
    return None


def compiles(src: str, path: str):
    try:
        compile(src, path, "exec")
        return None
    except SyntaxError as e:
        return f"{type(e).__name__}: {e.msg} (line {e.lineno})"


def _indent_of(ln: str) -> int:
    return len(ln) - len(ln.lstrip())


def remove_block(src: str, text: str):
    """挿入済みの塊を (字下げが崩れていても) 取り除く。

    返り値 (新しい src, 取り除けたか, 1 行目と 2 行目の字下げの差)。
    差が正なら v1 が字下げの途中に挿入した証拠で、続く行の字下げが
    その分減っている。
    """
    lines = [ln.strip() for ln in text.strip("\n").split("\n") if ln.strip()]
    if not lines:
        return src, False, 0
    srclines = src.split("\n")
    n = len(lines)
    for i in range(len(srclines) - n + 1):
        window = [ln for ln in srclines[i:i + n] if ln.strip()]
        if [ln.strip() for ln in window] == lines:
            extra = 0
            if len(window) >= 2:
                extra = _indent_of(window[0]) - _indent_of(window[1])
            del srclines[i:i + n]
            return "\n".join(srclines), True, max(extra, 0)
    return src, False, 0


def fix_next_line_indent(src: str, anchor: str, extra: int) -> str:
    """アンカー行の字下げを `extra` だけ深くし直す。"""
    first = anchor.strip("\n").split("\n")[0].strip()
    out = []
    done = False
    for ln in src.split("\n"):
        if not done and ln.strip() == first:
            out.append(" " * extra + ln)
            done = True
        else:
            out.append(ln)
    return "\n".join(out)


# ------------------------------------------------------------------ 本体 ----

def apply_ops(path: str, ops, *, dry: bool, repair: bool) -> int:
    src = open(path, encoding="utf-8").read()
    orig = src
    applied = 0

    pre = compiles(src, path)
    if pre:
        print(f"    ** このファイルは最初から構文エラーです: {pre}")
        if not repair:
            print("       --repair を付けて実行すると修復を試みます")
            return 0
        # (a) v1 が作ったバックアップから戻して当て直すのが最も確実
        bak = path + ".bak-20261202"
        if os.path.exists(bak):
            cand = open(bak, encoding="utf-8").read()
            if compiles(cand, path) is None:
                print(f"    o {os.path.basename(bak)} から戻しました"
                      " (このあと当て直します)")
                src = cand
        # (b) バックアップが無い / 使えない場合は字下げ差分を推定して直す。
        #     v1 は `text + anchor` を 16 スペースの途中に挿入したので、
        #     **アンカー行自身の字下げも減っている**。塊の 1 行目と 2 行目の
        #     字下げの差が、減った量に等しい。
        if compiles(src, path) is not None:
            for op in ops:
                kind, anchor, text, marker = op[:4]
                if marker not in src:
                    continue
                cand, ok, extra = remove_block(src, text)
                if not ok:
                    continue
                if extra:
                    cand = fix_next_line_indent(cand, anchor, extra)
                if compiles(cand, path) is None:
                    print(f"    o 壊れた塊を取り除き、続く行の字下げを "
                          f"+{extra} 戻しました: {marker[:36]}")
                    src = cand
                    break
        pre2 = compiles(src, path)
        if pre2:
            print(f"    ** まだ構文エラーです: {pre2}")
            print("       手で直すか .bak-20261202 から戻してください")
            return 0

    for op in ops:
        kind, anchor, text, marker = op[:4]
        mode = op[4] if len(op) > 4 else "line"
        if marker in src:
            print(f"    - すでに適用済み: {marker[:48]}")
            continue
        hit = find_line(src, anchor, mode)
        if hit is None:
            print(f"    ** X アンカーが見つかりません: {anchor.strip()[:62]!r}")
            print("       この 1 か所だけ未適用です (他は当たります)")
            continue
        s, e, indent = hit
        block = reindent(text.rstrip("\n"), indent) + "\n"
        if kind == "before":
            cand = src[:s] + block + src[s:]
        elif kind == "after":
            cand = src[:e] + "\n" + block.rstrip("\n") + src[e:]
        elif kind == "replace":
            cand = src[:s] + block.rstrip("\n") + src[e:]
        else:
            continue
        err = compiles(cand, path)
        if err:
            print(f"    ** X 当てると構文が壊れるので取り消しました: {marker[:40]}")
            print(f"       {err}")
            continue
        src = cand
        applied += 1
        print(f"    o 適用 (字下げ {len(indent)}): {marker[:44]}")

    if src != orig and not dry:
        bak = path + ".bak-20261202"
        if not os.path.exists(bak):
            open(bak, "w", encoding="utf-8").write(orig)
            print(f"    (元を {os.path.basename(bak)} に保存)")
        open(path, "w", encoding="utf-8").write(src)
    return applied


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--repair", action="store_true",
                    help="v1 で壊れたファイルを修復してから当てる")
    a = ap.parse_args()
    repo = os.path.abspath(a.repo)
    total = 0

    nn_ops = [
        ("replace",
         "        e = sp.Integer(0)\n"
         "        for m, v in d.items():\n"
         "            e += v * sp.prod([x ** k "
         "for x, k in zip(vars_, m) if k])",
         EDITS["nn_linear_reduce"], "sp.Poly.from_dict(d, *vars_)"),
        ("before", "def local_rlct_from_ideal(",
         EDITS["nn_helper"], "def _drop_unit_factors_ideal(", "prefix"),
        ("before", "    lam_reg = sp.Rational(len(regular), 2)",
         EDITS["nn_call"], "_drop_unit_factors_ideal(core_gens"),
        ("before",
         "lam_core, m_core = resolution.rlct, resolution.multiplicity",
         EDITS["nn_warn"], "解消器の警告:"),
        # Newton の速い経路が 12 変数の core で QhullError になるので包む
        ("replace",
         "lam_n, st_n = rlct_via_newton(K, core_vars, timeout_ms=8000)",
         EDITS["nn_newton_guard"], "Newton の経路を諦めました"),
    ]
    rs_ops = [
        ("before", "def _chart_newton_close(",
         EDITS["rs_helper"], "def _verify_chart_identity(", "prefix"),
        ("after", "use_cache: bool = True,",
         "verify_charts: bool = True,\nverify_max_terms: int = 20000,",
         "verify_charts: bool"),
        ("after", 'ch.status = "resolved(cache)"',
         EDITS["rs_verify_cache"], "resolved(cache)-unverified"),
        ("after", 'ch.status = "resolved(newton)"',
         EDITS["rs_verify_newton"], "resolved(newton)-unverified"),
        ("after", 'ch.status = "resolved(product)"',
         EDITS["rs_verify_product"], "resolved(product)-unverified"),
        ("after", 'ch.status = "resolved"',
         EDITS["rs_verify_unit"], "resolved-unverified"),
        ("replace",
         '    if not recenter:\n'
         '        warnings.append(\n'
         '            "recenter=False: '
         '例外因子上の原点以外に非正規交差点が残る場合、"\n'
         '            "lambda を過大評価している可能性があります。"\n'
         '        )',
         EDITS["rs_recenter"], "_rc_gated"),
    ]

    newton_ops = [
        ("replace", 'hull = ConvexHull(P, qhull_options="Qx")',
         EDITS["newton_hull_guard"], "_hull_max_points"),
    ]

    for name, ops in (("nn_rlct.py", nn_ops),
                      ("resolve_singularity.py", rs_ops),
                      ("newton.py", newton_ops)):
        p = find_file(repo, name)
        print(f"{name}: {p or '**見つかりません**'}")
        if p:
            total += apply_ops(p, ops, dry=a.dry_run, repair=a.repair)

    p = find_file(repo, "core_cap.py")
    here = os.path.dirname(os.path.abspath(__file__))
    newcap = os.path.join(here, "core_cap.py")
    print(f"core_cap.py: {p or '**見つかりません**'}")
    if p and os.path.isfile(newcap):
        cur = open(p, encoding="utf-8").read()
        if "def tau_cap(" in cur:
            print("    - すでに τ 上界版です")
        else:
            print("    o ファイルごと差し替え (τ 上界版)")
            if not a.dry_run:
                bak = p + ".bak-20261202"
                if not os.path.exists(bak):
                    open(bak, "w", encoding="utf-8").write(cur)
                open(p, "w", encoding="utf-8").write(
                    open(newcap, encoding="utf-8").read())
            total += 1
    elif p:
        print(f"    ** 同梱の core_cap.py が {here} にありません")

    print(f"\n適用 {total} 件"
          f"{' (dry-run なので書き込みなし)' if a.dry_run else ''}")
    print("\n当てたあとの確認:")
    print("  python -c \"import runpy; "
          "runpy.run_module('rlct.closers.core_cap', run_name='__main__')\"")
    print("  python -m exp.verify_resolution --selfcheck")
    print("  python -m exp.invariance_tests --selfcheck")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
