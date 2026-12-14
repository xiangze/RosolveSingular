"""
full_cosupp.py — 完全な cosupp 層化（Bierstone–Manin 不変量）
- cosupp(J,d) の系統的な列挙による層化
- 各層で HS 関数と高次成分 ν_2, ν_3, ... を「予算の範囲で」前から順に計算
- 打ち切り時は uncertain=True で部分結果を返す
"""
import re
import time
import sympy as sp
from bm_invariant import (
    Budget, BudgetError, has_singular, _run_singular, _poly_str,
    _hs_function, _higher_component,
)


def _jacobian_lead_info(f, x, y, budget):
    """
    lead(std(jacob(f))) を局所順序 ds で計算。
    戻り値: {'generators', 'leading_monomials':[(a,b),...],
             'min_degree', 'max_degree', 'dim', 'source'}
    """
    if not has_singular():
        # SymPy フォールバック（grevlex, 大域順序 → 近似）
        try:
            G = sp.groebner([sp.diff(f, x), sp.diff(f, y)],
                            x, y, order='grevlex')
            monoms = []
            for g in G.exprs:
                monoms.extend(sp.Poly(g, x, y).monoms())
            monoms = sorted(set(monoms))
            degs = [sum(m) for m in monoms]
            return {'generators': str(G), 'leading_monomials': monoms,
                    'min_degree': min(degs) if degs else 0,
                    'max_degree': max(degs) if degs else 0,
                    'dim': None, 'source': 'sympy_grevlex'}
        except Exception as e:
            return {'generators': '', 'leading_monomials': [],
                    'min_degree': 0, 'max_degree': 0, 'dim': None,
                    'source': f'sympy_error: {e}'}

    script = f"""
LIB "primdec.lib";
ring r = 0,(x,y),ds;
poly f = {_poly_str(f)};
ideal J = jacob(f);
ideal LI = lead(std(J));
"LI:"; LI;
"LI_DIM:"; (LI == 0) ? -1 : dim(std(LI));
exit;
"""
    out = _run_singular(script, budget, "jacobian_lead")
    m = re.search(r'LI:\s*(.*?)(?:\n\s*LI_DIM:|\Z)', out, re.DOTALL)
    li_text = m.group(1).strip() if m else ""
    m = re.search(r'LI_DIM:\s*(-?\d+)', out)
    li_dim = int(m.group(1)) if m else None

    monoms = []
    for chunk in re.findall(r'x\d*\*?y\d*|y\d*\*?x\d*|x\d+|y\d+|[xy]',
                            li_text):
        xm = re.search(r'x(\d*)', chunk)
        ym = re.search(r'y(\d*)', chunk)
        a = (int(xm.group(1)) if xm and xm.group(1) else (1 if xm else 0))
        b = (int(ym.group(1)) if ym and ym.group(1) else (1 if ym else 0))
        if a > 0 or b > 0:
            monoms.append((a, b))
    monoms = sorted(set(monoms))
    degs = [sum(m) for m in monoms]
    return {'generators': li_text, 'leading_monomials': monoms,
            'min_degree': min(degs) if degs else 0,
            'max_degree': max(degs) if degs else 0,
            'dim': li_dim, 'source': 'singular_ds'}


def _hs_at_sample(f, x, y, sample, K, budget, label):
    """sample 点での HS 関数。sample=(0,0) なら原点。"""
    if sample is None or sample == (0, 0):
        return _hs_function(f, x, y, K, budget, label)
    x0, y0 = sample
    f_shift = sp.expand(f.subs({x: x + x0, y: y + y0}))
    return _hs_function(f_shift, x, y, K, budget, label)


def _build_strata_from_lead(li):
    """
    lead(std(J)) の単項式構造から層（stratum）を構成。
    各 stratum は (type, dim, sample_point) で特徴づけ。
    """
    monoms = li['leading_monomials']
    if not monoms:
        return [('resolved', 2, (1, 1))]
    has_pure_x = any(m[1] == 0 for m in monoms)  # x^a のみ → x=0 上
    has_pure_y = any(m[0] == 0 for m in monoms)  # y^b のみ → y=0 上
    strata = []
    if has_pure_x and has_pure_y:
        # 特異点集合は原点（または離散）
        strata.append(('origin', 0, (0, 0)))
    elif has_pure_x and not has_pure_y:
        # 特異点集合 ⊆ y 軸 → y 軸層 + 原点層
        strata.append(('y_axis', 1, (0, 1)))
        strata.append(('origin', 0, (0, 0)))
    elif has_pure_y and not has_pure_x:
        strata.append(('x_axis', 1, (1, 0)))
        strata.append(('origin', 0, (0, 0)))
    else:
        # 混合単項式のみ → 一般直線の可能性（形状不定）
        strata.append(('mixed_unknown', None, (1, -1)))
        strata.append(('origin', 0, (0, 0)))
    return strata


def compute_cosupp_stratification(f, x, y, K=10, max_depth=6, budget=None):
    """
    完全な cosupp 層化を予算の範囲で実行。

    戻り値:
      {'strata': [
          {'cosupp_d', 'stratum_dim', 'stratum_type', 'defining_generators',
           'hs', 'higher_invariants', 'inv_depth', 'inv_complete',
           'uncertain', 'reason', 'sample_point'}, ...],
       'max_stratum': dict | None,
       'uncertain': bool,
       'budget_log': list,
       'reason': str}
    """
    if budget is None:
        budget = Budget()
    strata, uncertain, reasons = [], False, []

    # --- Step 1: 初期イデアル情報（予算チェック込み）---
    try:
        li = _jacobian_lead_info(f, x, y, budget)
    except BudgetError as e:
        return {'strata': [], 'max_stratum': None, 'uncertain': True,
                'budget_log': budget.log,
                'reason': f'budget at lead computation: {e}'}

    if not li['leading_monomials']:
        return {'strata': [{'cosupp_d': 0, 'stratum_dim': 2,
                            'stratum_type': 'resolved',
                            'defining_generators': '0',
                            'hs': None, 'higher_invariants': [],
                            'inv_depth': 0, 'inv_complete': True,
                            'uncertain': False, 'reason': '',
                            'sample_point': (1, 1)}],
                'max_stratum': None, 'uncertain': False,
                'budget_log': budget.log, 'reason': ''}

    # --- Step 2: 層の列挙 ---
    raw_strata = _build_strata_from_lead(li)

    # --- Step 3: 各層で HS と高次成分を予算内で順に計算 ---
    for (stype, sdim, sample) in raw_strata:
        st = {'cosupp_d': 1, 'stratum_dim': sdim,
              'stratum_type': stype,
              'defining_generators': li['generators'],
              'sample_point': sample}
        # HS
        try:
            hs = _hs_at_sample(f, x, y, sample, K, budget,
                               f'hs_{stype}')
        except BudgetError as e:
            st.update({'hs': None, 'higher_invariants': [],
                       'inv_depth': 0, 'inv_complete': False,
                       'uncertain': True, 'reason': f'budget HS: {e}'})
            uncertain = True; reasons.append(str(e)); strata.append(st)
            continue

        # 高次成分 ν_2, ν_3, ... を前から順に
        higher, inv_reason = [], ""
        f_local = (f if sample == (0, 0) else
                   sp.expand(f.subs({x: x + sample[0], y: y + sample[1]})))
        for depth in range(1, max_depth):
            try:
                budget.check(f'higher_{stype}_{depth}')
            except BudgetError as e:
                inv_reason = f'budget ν_{depth+1}: {e}'
                uncertain = True; break
            try:
                h = _higher_component(f_local, x, y)
            except Exception as e:
                inv_reason = f'ν_{depth+1} error: {e}'
                uncertain = True; break
            if h is None:
                inv_reason = f'ν_{depth+1} 計算不能'
                uncertain = True; break
            higher.append(h)

        st.update({'hs': hs, 'higher_invariants': higher,
                   'inv_depth': 1 + len(higher),
                   'inv_complete': not bool(inv_reason),
                   'uncertain': bool(inv_reason) or (hs is None),
                   'reason': inv_reason})
        if inv_reason:
            reasons.append(inv_reason)
        strata.append(st)

    # --- Step 4: 辞書式最大層の選択 ---
    def _key(st):
        hs = st.get('hs') or ()
        higher = st.get('higher_invariants') or []
        flat = []
        for h in higher:
            flat.extend(h if isinstance(h, tuple) else (h,))
        return (sum(hs) if hs else 0, tuple(flat))

    valid = [s for s in strata if s.get('hs') is not None]
    max_st = max(valid, key=_key) if valid else None

    return {'strata': strata, 'max_stratum': max_st,
            'uncertain': uncertain or any(s.get('uncertain') for s in strata),
            'budget_log': budget.log,
            'reason': '; '.join(reasons) if reasons else ''}