def _subset_min(divisors):
    """
    min over non-empty subsets J of Σ_{i∈J}(b_i+1) / Σ_{i∈J} a_i
    
    divisors: list of (a_i, b_i)
    """
    n = len(divisors)
    if n == 0:
        return 1.0
    best = float('inf')
    for mask in range(1, 1 << n):
        num = sum(divisors[i][1] + 1 for i in range(n) if mask & (1 << i))
        den = sum(divisors[i][0] for i in range(n) if mask & (1 << i))
        if den > 0:
            best = min(best, num / den)
    return best if best != float('inf') else 1.0


def compute_rlct_candidates(results):
    """
    正しい min 公式:
      λ(f) = min_{y ∈ π^{-1}(0)} min_{∅≠J⊆S(y)}
             (Σ_{i∈J}(b_i+1)) / (Σ_{i∈J} a_i)

    ここで S(y) は点 y を通る因子の集合で、
      - 各ブローアップの例外因子（'outer' から取得）
      - strict transform の零点因子（f_strict の既約因子）
    を含む。返される候補の **最小値** が真の RLCT 候補である。

    処理する点:
      - 原点 (0,0): 全例外因子 + 原点で消える因子
      - 最後の例外因子上の非原点 (0,c): 最後の例外因子 + (0,c) で消える因子

    戻り値: [(候補λ, 説明, uncertainフラグ), ...]
    """
    cands = []
    for r in results:
        if r.get('degenerate'):
            continue
        steps = list(r.get('outer', []))
        flag = r.get('uncertain', False) or any(
            s.get('center_uncertain') for s in steps)

        f_strict = r['f']
        exceptionals = [(s['ord_f'], s['ord_jac']) for s in steps
                        if s.get('ord_f') is not None
                        and s.get('ord_jac') is not None
                        and s['ord_jac'] > 0]

        # ---- ブローアップ無し（滑らか or f(0)≠0）----
        if not exceptionals:
            vars_all = list(f_strict.free_symbols) if f_strict.free_symbols else []
            if not vars_all:
                cands.append((1.0, r.get('note', 'constant'), flag))
                continue
            try:
                val = f_strict
                for v in vars_all:
                    val = val.subs(v, 0)
                if sp.simplify(val) != 0:
                    cands.append((1.0, r.get('note', 'smooth'), flag))
                else:
                    cands.append((1.0, 'singular_no_blowup', True))
            except Exception:
                cands.append((1.0, 'unknown', True))
            continue

        # ---- 最後の例外因子の変数を決定 ----
        # 2D 鎖では f_strict は典型的に "v のみ" の多項式（u 因子は除かれている）
        last_u = r.get('last_u_var')
        last_v = r.get('last_v_var')
        vars_all = sorted(f_strict.free_symbols, key=str) \
                   if f_strict.free_symbols else []
        if last_v is None:
            if len(vars_all) >= 2:
                last_u, last_v = vars_all[0], vars_all[1]
            elif len(vars_all) == 1:
                last_v = vars_all[0]
                last_u = None
                flag = True
            else:
                last_u = last_v = None

        last_a, last_b = exceptionals[0]   # outer[0] が最深＝最後のブローアップ

        # ---- f_strict の因子分解 ----
        try:
            factors = sp.factor_list(f_strict)[1]
        except Exception:
            factors = []
            flag = True

        all_cands = []

        # ==== (1) 原点 (0,0) の解析 ====
        try:
            origin_div = list(exceptionals)
            for g, e in factors:
                val = g
                for v in f_strict.free_symbols:
                    val = val.subs(v, 0)
                if sp.simplify(val) == 0:
                    origin_div.append((e, 0))   # strict transform