r"""audit_struct.py — 既存ハーネスの theta* が記号段階で構造を保っているか。

解かずに判定する。生の float では意図どおり平行な隠れユニットが、
`sp.Rational(float(v)).limit_denominator(10**6)` を通したあとも
厳密に平行かを見る。やり方は「(a_h | b_h) を有理化してから、
厳密な有理数算術で平行類に分割し、その分割を意図した群サイズと比べる」。
"""
from __future__ import annotations
import numpy as np
import sympy as sp
from exp import thm6_check as T

MAX_DEN, ZERO_TOL = 10 ** 6, 1e-8


def rat(v):
    v = float(v)
    return sp.Integer(0) if abs(v) <= ZERO_TOL else \
        sp.Rational(v).limit_denominator(MAX_DEN)


def classes(rows, exact: bool):
    """行を平行類に分割する。exact=True なら有理数で厳密、False なら cos 公差。"""
    out: list[list[int]] = []
    for i, r in enumerate(rows):
        placed = False
        for cl in out:
            j = cl[0]
            if exact:
                M = sp.Matrix([[rat(v) for v in rows[j]],
                               [rat(v) for v in r]])
                par = M.rank() <= 1
            else:
                a, b = np.asarray(rows[j], float), np.asarray(r, float)
                na, nb = np.linalg.norm(a), np.linalg.norm(b)
                par = na > 0 and nb > 0 and abs(np.dot(a, b) / na / nb) > 1 - 1e-6
            if par:
                cl.append(i); placed = True; break
        if not placed:
            out.append([i])
    return out




def main() -> int:
    print("=== 既存ハーネスの theta* は記号段階で群構造を保っているか ===")
    print("  live なユニットの (a_h | b_h) を平行類に分割し、分割の形を比べる。")
    print()
    print("  M case seed | 意図した群 | float 公差での分割 | 有理化後の分割 | 判定")
    print("  " + "-" * 92)
    bad = tot = 0
    for M in (1, 2):
        for case in "ABCDEF":
            for seed in (0, 1, 2):
                try:
                    model, groups, dead = T.build_case(case, 4, 4, M, seed)
                except Exception as e:                            # noqa: BLE001
                    print(f"  {M} {case}    {seed} | build 失敗 "
                          f"{type(e).__name__}: {str(e)[:35]}")
                    continue
                lin = [m for m in model if hasattr(m, "weight")]
                A2 = lin[0].weight.detach().numpy()
                B2 = lin[0].bias.detach().numpy()
                live = [h for h in range(A2.shape[0]) if h not in (dead or [])]
                rows = [np.concatenate([A2[h], [B2[h]]]) for h in live]
                cf = sorted(len(c) for c in classes(rows, exact=False))
                ce = sorted(len(c) for c in classes(rows, exact=True))
                want = sorted(g[0] for g in groups)
                tot += 1
                ok = (ce == cf == want)
                bad += 0 if ok else 1
                print(f"  {M} {case}    {seed} | {str(want):>10} | "
                      f"{str(cf):>18} | {str(ce):>14} | "
                      f"{'保持' if ok else '**壊れている**'}")
    print(f"\n  検査 {tot} 件のうち、記号段階で群構造が壊れていたもの {bad} 件")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
