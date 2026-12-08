r"""nn_rlct.py に「ピボット順序の選択」を足す最小パッチ。

    python pivot_patch.py --repo /path/to/ResolveSingular            # 適用
    python pivot_patch.py --repo /path/to/ResolveSingular --dry-run  # 差分だけ
    python pivot_patch.py --repo /path/to/ResolveSingular --repair   # .bak から復元

### 何を変えるか

`_regular_candidates` の score には膨張指数 `d = deg_v h` が入っていない。
`_pseudo_substitute` は `A^d · h(-B/A)` を作るので、`A` が非定数なら項数は
およそ `na^d` 倍になる。実測では中間式が 38,936 項に達し、
`_eliminate_regular` が全体の 99.8% を占めた。

そこで**選択肢を増やすだけ**にする。既定の挙動は**一切変えない**。

| 追加するもの | 内容 |
|---|---|
| `_estimate_blowup()` | `Σ_h Σ_{m∈h} nb^{e(m)} · na^{d_h − e(m)}` を log で評価 |
| `_regular_candidates(..., order="orig"\|"cheap")` | `"cheap"` のときだけ見積もりで並べ替える |
| `_eliminate_regular(..., pivot="orig"\|"cheap")` | 候補の順序を選ぶ。既定 `"orig"` |
| `local_rlct_from_ideal(..., pivot="orig")` | そのまま `_eliminate_regular` に渡す。既定 `"orig"` |

**`pivot="cheap"` を単体で使ってはいけない。** 速いが λ を悪化させる
((3,3,3) r=1 の層 [1,0] で 4 → 9/2)。厳密消去の回数が経路依存で、安い経路は
早く行き止まりになり、その分を解消器の上界が肩代わりするためである。

正しい使い方は `exp/fix_hybrid.py` の方針:

    1. pivot="cheap" で解く
    2. core が空ならそれで確定 (消去が尽きた ⟹ codim/2 が厳密)
    3. core が残ったときだけ pivot="orig" を予算秒まで走らせる
    4. 両方出たら λ の最小を採る   ← どちらも上界なので健全

実測 ((3,3,3) r=1、全 6 層、n_data=3、予算 60s): **悪化 0/6、451.5s → 96.0s**。
"""
from __future__ import annotations
import argparse
import os
import shutil
import sys
import time

BAK = ".bak-pivot"

EST = '''

def _estimate_blowup(polys, gi, v, idx, na, nb):
    """_pseudo_substitute が作る式の項数の見積もり。

    A^d h(-B/A) = sum_e c_e (-B)^e A^(d-e)   (d = deg_v h)

    なので h の v-次数 e の単項式は ~ nb^e * na^(d-e) 項に膨らむ。A が定数なら
    na = 1 で膨張しない。本体の score はこの指数 d を見ていないので、
    order="cheap" のときだけこれで並べ替える。log で評価して桁溢れを避ける。
    """
    import math
    j = idx[v]
    lna, lnb = math.log(max(na, 1)), math.log(max(nb, 1))
    tot = 0.0
    for hj, P in enumerate(polys):
        if hj == gi or P is None:
            continue
        monoms = P.monoms()
        d = max((m[j] for m in monoms), default=0)
        for m in monoms:
            e = m[j]
            tot += math.exp(min(e * lnb + (d - e) * lna, 60.0))
    return tot


def _reorder_cheap(cands, gens, variables):
    """_regular_candidates の出力を、膨張の見積もりが小さい順に並べ替える。

    候補集合は変えない (= 値の正しさに影響しない)。順序だけを変える。
    """
    idx = {v: i for i, v in enumerate(variables)}
    polys = []
    for g in gens:
        try:
            polys.append(sp.Poly(g, *variables))
        except sp.PolynomialError:
            polys.append(None)
    out = []
    for _score, gi, v, A, B in cands:
        na = 1 if A.is_number else len(sp.Add.make_args(A))
        nb = 1 if B.is_number else len(sp.Add.make_args(B))
        out.append((_estimate_blowup(polys, gi, v, idx, na, nb), gi, v, A, B))
    out.sort(key=lambda t: t[0])
    return out
'''

EDITS = [
    # (種類, アンカー行, 挿入/置換するテキスト, 目印, 照合モード)
    ("before", "def _pseudo_substitute(h, v, A, B, variables):", EST,
     "_estimate_blowup", "prefix"),
    ("replace", "def _regular_candidates(gens, variables):",
     "def _regular_candidates(gens, variables, *, order=\"orig\"):",
     "order=\"orig\"", "prefix"),
    ("replace", "    out.sort(key=lambda t: t[0])\n    return out",
     "    out.sort(key=lambda t: t[0])\n"
     "    if order == \"cheap\":\n"
     "        return _reorder_cheap(out, gens, variables)\n"
     "    return out",
     "order == \"cheap\"", "block"),
    ("replace", "def _eliminate_regular(gens, variables, verbose=False):",
     "def _eliminate_regular(gens, variables, verbose=False, *, pivot=\"orig\"):",
     "pivot=\"orig\"", "prefix"),
    ("replace",
     "        for _score, gi, v, A, B in _regular_candidates(gens, variables):",
     "        for _score, gi, v, A, B in _regular_candidates(\n"
     "                gens, variables, order=pivot):",
     "order=pivot", "line"),
    ("replace", "    dln_hint: Optional[Tuple[Sequence[int], int]] = None,",
     "    dln_hint: Optional[Tuple[Sequence[int], int]] = None,\n"
     "    pivot: str = \"orig\",",
     "pivot: str = \"orig\"", "line"),
    ("replace",
     "        core_gens, core_vars, regular = _eliminate_regular(\n"
     "            gens, variables, verbose=verbose)",
     "        core_gens, core_vars, regular = _eliminate_regular(\n"
     "            gens, variables, verbose=verbose, pivot=pivot)",
     "pivot=pivot", "block"),
]


def find_file(repo: str) -> str:
    for rel in ("rlct/models/nn_rlct.py", "nn_rlct.py", "models/nn_rlct.py"):
        p = os.path.join(repo, rel)
        if os.path.isfile(p):
            return p
    raise SystemExit(f"nn_rlct.py が {repo} の下に見つかりません。")


def locate(lines, anchor: str, mode: str) -> int:
    if mode == "block":
        blk = anchor.split("\n")
        for i in range(len(lines) - len(blk) + 1):
            if all(lines[i + k].rstrip() == blk[k].rstrip()
                   for k in range(len(blk))):
                return i
        return -1
    for i, ln in enumerate(lines):
        if mode == "prefix" and ln.startswith(anchor):
            return i
        if mode == "line" and ln.rstrip() == anchor.rstrip():
            return i
    return -1


def apply(path: str, *, dry: bool) -> int:
    src = open(path, encoding="utf-8").read()
    orig = src
    done, skipped, failed = [], [], []
    for kind, anchor, text, marker, mode in EDITS:
        if marker in src:
            skipped.append(marker)
            continue
        lines = src.split("\n")
        i = locate(lines, anchor, mode)
        if i < 0:
            failed.append((marker, anchor.split("\n")[0][:60]))
            continue
        if kind == "before":
            lines[i:i] = text.strip("\n").split("\n") + [""]
        elif kind == "replace":
            n = len(anchor.split("\n")) if mode == "block" else 1
            lines[i:i + n] = text.split("\n")
        cand = "\n".join(lines)
        try:
            compile(cand, path, "exec")
        except SyntaxError as e:
            failed.append((marker, f"構文エラー 行 {e.lineno}: {e.msg}"))
            continue
        src = cand
        done.append(marker)
    print(f"  適用 {len(done)}: {done}")
    if skipped:
        print(f"  既に入っていたので飛ばした {len(skipped)}: {skipped}")
    if failed:
        print(f"  **失敗 {len(failed)}**:")
        for m, why in failed:
            print(f"    {m}: {why}")
    if src == orig:
        print("  変更なし。")
        return 1 if failed else 0
    if dry:
        import difflib
        for ln in difflib.unified_diff(orig.split("\n"), src.split("\n"),
                                       "変更前", "変更後", lineterm="", n=2):
            print(ln)
        return 0
    shutil.copyfile(path, path + BAK)
    open(path, "w", encoding="utf-8").write(src)
    print(f"  書き込みました (バックアップ {os.path.basename(path)}{BAK})")
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--repair", action="store_true",
                    help="バックアップから復元する")
    a = ap.parse_args()
    path = find_file(a.repo)
    print(f"対象: {path}")
    if a.repair:
        b = path + BAK
        if not os.path.isfile(b):
            raise SystemExit(f"バックアップ {b} がありません。")
        shutil.copyfile(b, path)
        print(f"  {b} から復元しました。")
        return 0
    rc = apply(path, dry=a.dry_run)
    if not a.dry_run and rc == 0:
        print("\n確認:")
        print(f"  python -c \"import sys; sys.path.insert(0,'{a.repo}'); "
              "import rlct.models.nn_rlct as N; "
              "import inspect; "
              "print(inspect.signature(N._eliminate_regular))\"")
        print("  python exp/fix_hybrid.py 3-3-3 1 all 3 60"
              "    # 悪化 0/6 になるはず")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
