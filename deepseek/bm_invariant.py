# bm_invariant.py
# Bierstone-Milman 不変量 (ν_1,s_1; ν_2,s_2; ...; ν_t,s_t) の逐次計算
# - 各成分の計算後に normal flatness をチェック
# - 予算(max_calls, max_seconds)を超えたら打ち切り、uncertain=True で返す
# - Singular が無い環境では SymPy フォールバック + uncertain=True
# - extract_centers_bm_dispatch で default / use_fullcosupp / budget を切替

import subprocess, tempfile, os, re, time
import sympy as sp


# ============ 予算管理 ============
class BudgetError(Exception):
    pass


class Budget:
    def __init__(self, max_singular_calls=12, max_seconds=90.0):
        self.max_calls = max_singular_calls
        self.max_seconds = max_seconds
        self.calls = 0
        self.start = time.time()
        self.log = []

    def check(self, label):
        self.calls += 1
        elapsed = time.time() - self.start
        self.log.append({'label': label, 'calls': self.calls,
                         'elapsed': round(elapsed, 2)})
        if self.calls > self.max_calls:
            raise BudgetError(f"call budget exceeded at '{label}' "
                              f"({self.calls}/{self.max_calls})")
        if elapsed > self.max_seconds:
            raise BudgetError(f"time budget exceeded at '{label}' "
                              f"({elapsed:.1f}/{self.max_seconds}s)")


# ============ Singular 呼び出し ============
_HAS_SINGULAR = None


def has_singular():
    global _HAS_SINGULAR
    if _HAS_SINGULAR is None:
        try:
            subprocess.run(['Singular', '--version'],
                           capture_output=True, text=True, timeout=5)
            _HAS_SINGULAR = True
        except (FileNotFoundError, subprocess.TimeoutExpired):
            _HAS_SINGULAR = False
    return _HAS_SINGULAR


def _run_singular(script, budget, label, timeout=60):
    budget.check(label)
    with tempfile.NamedTemporaryFile(mode='w', suffix='.sing',
                                     delete=False, encoding='utf-8') as fh:
        fh.write(script)
        fname = fh.name
    try:
        r = subprocess.run(['Singular', '-q', fname],
                           capture_output=True, text=True, timeout=timeout)
        return r.stdout
    finally:
        try:
            os.unlink(fname)
        except OSError:
            pass


def _poly_str(f):
    return str(f).replace('**', '^').replace(' ', '')


# ============ ν_1 = Hilbert-Samuel 関数 ============
def _hs_function(f, x, y, K, budget, label):
    """dim_k O/(J + m^k) を k=1..K で計算。0次元でない k はスキップ。"""
    if not has_singular():
        return None
    script = f"""
LIB "primdec.lib";
ring r = 0,(x,y),ds;
poly f = {_poly_str(f)};
ideal J = jacob(f);
int K = {K};
intvec hs;
for (int k = 1; k <= K; k++) {{
    ideal mk = std(maxideal(k));
    ideal Jk = std(J + mk);
    int d = (dim(Jk) == 0) ? degree(Jk) : -1;
    hs = hs, d;
}}
"HS:"; hs;
exit;
"""
    try:
        out = _run_singular(script, budget, label)
    except BudgetError:
        raise
    except Exception:
        return None
    m = re.search(r'HS:\s*([0-9,\-\s]+)', out)
    if not m:
        return None
    vals = [int(v) for v in re.findall(r'-?\d+', m.group(1))]
    seq = tuple(v for v in vals if v >= 0)
    return seq if seq else None


# ============ 初期イデアルと cosupp 形状 ============
def _leading_ideal_info(f, x, y, budget):
    """
    lead(std(jacob(f))) を ds 順序で計算し、
    - 純 x^a / 純 y^b を含むかで cosupp 形状を判定
    戻り値: {'text': str, 'min_a': int|None, 'min_b': int|None,
             'cosupp_dim': 0|1|None, 'source': str}
    """
    if not has_singular():
        # SymPy フォールバック（大域 grevlex。cosupp 形状推定のみ）
        try:
            J = [sp.diff(f, x), sp.diff(f, y)]
            G = sp.groebner(J, x, y, order='grevlex')
            text = str(G)
            a_vals = [int(t) if t else 1
                      for t in re.findall(r'x(\d*)', text)]
            b_vals = [int(t) if t else 1
                      for t in re.findall(r'y(\d*)', text)]
            return {'text': text,
                    'min_a': min(a_vals) if a_vals else None,
                    'min_b': min(b_vals) if b_vals else None,
                    'cosupp_dim': _cosupp_dim_from_text(text),
                    'source': 'sympy_grevlex'}
        except Exception:
            return {'text': '', 'min_a': None, 'min_b': None,
                    'cosupp_dim': None, 'source': 'unavailable'}

    script = f"""
LIB "primdec.lib";
ring r = 0,(x,y),ds;
poly f = {_poly_str(f)};
ideal J = jacob(f);
ideal LI = lead(std(J));
"LI:"; LI;
exit;
"""
    try:
        out = _run_singular(script, budget, "li")
    except BudgetError:
        raise
    except Exception:
        return {'text': '', 'min_a': None, 'min_b': None,
                'cosupp_dim': None, 'source': 'singular_error'}
    m = re.search(r'LI:\s*(.*?)(?:\n\s*(?:LI|exit)|\Z)', out, re.DOTALL)
    text = m.group(1).strip() if m else ""
    a_vals = [int(t) if t else 1 for t in re.findall(r'x(\d*)', text)]
    b_vals = [int(t) if t else 1 for t in re.findall(r'y(\d*)', text)]
    return {'text': text,
            'min_a': min(a_vals) if a_vals else None,
            'min_b': min(b_vals) if b_vals else None,
            'cosupp_dim': _cosupp_dim_from_text(text),
            'source': 'singular_ds'}


def _cosupp_dim_from_text(text):
    """
    初期イデアルの単項式集合から V(LI) の次元を推定。
      純 x^a と純 y^b の両方 → V(LI)={原点}（dim 0）
      どちらか一方のみ       → 座標軸（dim 1）
      どちらも無し           → 原点を通る直線の合併（dim 1, 形状不明）
    空/判定不能             → None
    """
    if not text:
        return None
    has_pure_x = bool(re.search(r'(?:^|[+\-,\s\(])x(?:\d+)?(?:[+\-,\s\)]|$)',
                                text))
    has_pure_y = bool(re.search(r'(?:^|[+\-,\s\(])y(?:\d+)?(?:[+\-,\s\)]|$)',
                                text))
    if has_pure_x and has_pure_y:
        return 0
    if has_pure_x or has_pure_y:
        return 1
    # 混合単項式のみ → 原点を通る直線（cosupp 形状は不明）
    return 1


# ============ normal flatness チェック ============
def _check_normal_flatness(f, x, y, cosupp_dim, lead_info, budget, K=6):
    """
    簡易 normal-flatness プローブ:
      - cosupp_dim == 0 なら True（孤立・Hilbert-Samuel は自明に局所一定）
      - cosupp_dim == 1 なら軸上（または直線上）の非原点サンプル点で
        HS を計算し原点の HS と比較
    戻り値: (True|False|None, reason)
    """
    if cosupp_dim is None:
        return None, "cosupp 形状不明"
    if cosupp_dim == 0:
        return True, "cosupp は原点（孤立）"
    # 軸沿い: 純 x^a のみ → y 軸に沿ってサンプル (0,1)
    #       純 y^b のみ → x 軸に沿ってサンプル (1,0)
    text = lead_info.get('text', '')
    has_pure_x = bool(re.search(r'(?:^|[+\-,\s\(])x(?:\d+)?(?:[+\-,\s\)]|$)',
                                text))
    has_pure_y = bool(re.search(r'(?:^|[+\-,\s\(])y(?:\d+)?(?:[+\-,\s\)]|$)',
                                text))
    if has_pure_x and not has_pure_y:
        sample = (0, 1)     # y 軸上
    elif has_pure_y and not has_pure_x:
        sample = (1, 0)     # x 軸上
    else:
        return None, "cosupp は一般直線；サンプル点未定"

    x0, y0 = sample
    try:
        f_shift = sp.expand(f.subs({x: x + x0, y: y + y0}))
        hs_origin = _hs_function(f, x, y, K, budget, "nf_origin")
        hs_sample = _hs_function(f_shift, x, y, K, budget, "nf_sample")
    except BudgetError:
        raise
    if hs_origin is None or hs_sample is None:
        return None, "HS 計算失敗"
    return (hs_origin == hs_sample), (
        f"sample {sample}: hs_equal={hs_origin == hs_sample}")


# ============ 高次成分 ν_{r+1}（Weierstrass 係数イデアル近似）============
def _higher_component(f, x, y):
    """
    f を y について多項式とみなし、Weierstrass 準備の係数イデアルの
    原点順序列（sorted）を返す。計算不能なら None。
    """
    try:
        P = sp.Poly(f, y)
    except sp.PolynomialError:
        return None
    coeffs = P.all_coeffs()
    if len(coeffs) <= 1:
        return None
    orders = []
    for c in coeffs[1:]:
        if c == 0:
            continue
        if not (c.free_symbols & {x, y}):
            orders.append(0)
            continue
        try:
            pc = sp.Poly(c, x, y)
            orders.append(min(sum(m) for m in pc.monoms()))
        except Exception:
            return None
    return tuple(sorted(orders)) if orders else None


# ============ メイン: 不変量の逐次計算 ============
def compute_invariant_bm(f, x, y, K=10, max_components=4, budget=None):
    """
    Bierstone-Milman 不変量の成分を前から順に計算し、
    各成分ごとに normal flatness を確認。予算超過・計算不能で打ち切り。

    戻り値:
      {'nu': [ν_1, ν_2, ...],        # 計算済みの接頭辞
       's':  [s_1, s_2, ...],        # 対応する age（簡易: 段数）
       'computed_depth': int,
       'normal_flat': True|False|None,
       'uncertain': bool,            # 打ち切り or 未確定を含むか
       'reason': str,
       'budget_log': list,
       'lead_info': dict}
    """
    if budget is None:
        budget = Budget()
    nu, s = [], []
    reason = ""
    normal_flat = None
    uncertain = False
    lead_info = {}

    def _pack():
        return {'nu': nu, 's': s, 'computed_depth': len(nu),
                'normal_flat': normal_flat, 'uncertain': uncertain,
                'reason': reason, 'budget_log': budget.log,
                'lead_info': lead_info}

    try:
        # ---- ν_1 ----
        hs = _hs_function(f, x, y, K, budget, "nu1")
        if hs is None:
            uncertain = True
            reason = "ν_1 (Hilbert-Samuel) 計算不能"
            return _pack()
        nu.append(hs)
        s.append(0)

        # ---- 初期イデアル情報 ----
        lead_info = _leading_ideal_info(f, x, y, budget)
        cosupp_dim = lead_info.get('cosupp_dim')

        # ---- normal flatness（cosupp_dim>=1 のときのみ実質的）----
        nf, nf_reason = _check_normal_flatness(
            f, x, y, cosupp_dim, lead_info, budget, K=6)
        normal_flat = nf
        if nf is False:
            uncertain = True
            reason = f"normal flatness 破綻: {nf_reason}"
            return _pack()
        if nf is None:
            uncertain = True
            reason = f"normal flatness 未確定: {nf_reason}"
            # 打ち切らずに ν_2 以降へ進む（部分情報を残す）

        # ---- cosupp_dim == 0 なら ν_1 で十分 ----
        if cosupp_dim == 0:
            return _pack()

        # ---- cosupp_dim >= 1: ν_2, ν_3, ... を順に計算 ----
        current = f
        depth = 1
        while depth < max_components:
            try:
                budget.check(f"nu{depth+1}")
            except BudgetError as e:
                uncertain = True
                reason = (reason + "; " if reason else "") + str(e)
                break
            orders = _higher_component(current, x, y)
            if orders is None:
                uncertain = True
                reason = (reason + "; " if reason else "") + \
                         f"ν_{depth+1} (係数イデアル順序) 計算不能"
                break
            nu.append(orders)
            s.append(depth)   # 簡易 age: 段数
            depth += 1
            # 必要なら current を strict transform に置換（ここでは据え置き）
        return _pack()

    except BudgetError as e:
        uncertain = True
        reason = (reason + "; " if reason else "") + str(e)
        return _pack()


# ============ 不変量 → 中心候補への変換 ============
def extract_centers_bm_budgeted(f, x, y, budget=None,
                                K=10, max_components=4):
    """
    compute_invariant_bm の結果を重み付きブローアップ中心候補に変換。
    候補 dict: {'weights', 'type', 'uncertain', 'inv', 'reason'}
    """
    if budget is None:
        budget = Budget()
    try:
        inv = compute_invariant_bm(f, x, y, K=K,
                                   max_components=max_components,
                                   budget=budget)
    except Exception as e:
        return [{'weights': (1, 1), 'type': 'bm_fallback',
                 'uncertain': True, 'inv': {},
                 'reason': f'compute_invariant_bm raised: {e}'}]

    li = inv.get('lead_info', {})
    min_a, min_b = li.get('min_a'), li.get('min_b')
    cosupp_dim = li.get('cosupp_dim')

    centers = []
    if cosupp_dim == 0 and min_a and min_b and min_a >= 1 and min_b >= 1:
        for wt in {(min_b, min_a), (min_a, min_b), (1, 1)}:
            if wt[0] >= 1 and wt[1] >= 1:
                centers.append({'weights': wt,
                                'type': 'bm_isolated',
                                'uncertain': inv['uncertain'],
                                'inv': inv, 'reason': inv['reason']})
    else:
        # 非孤立・形状不明: 標準 (1,1) を uncertain=True で返す
        centers.append({'weights': (1, 1), 'type': 'bm_fallback_origin',
                        'uncertain': True, 'inv': inv,
                        'reason': inv['reason'] + ' (→ (1,1) フォールバック)'})
    return centers


# ============ モードディスパッチ ============
def extract_centers_bm_dispatch(f, x, y, mode='default', budget=None,
                                K=10, max_components=4):
    """
    モード切替:
      'default'        : 以前の近似（extract_centers_bm_budgeted）
      'use_fullcosupp' : 完全な cosupp 層化（full_cosupp.py）
      'budget'         : 予算の半分を full cosupp に割り当て、
                         超過 or 有効層なしなら default にフォールバック
    """
    if budget is None:
        budget = Budget()

    if mode == 'default':
        return extract_centers_bm_budgeted(
            f, x, y, budget=budget, K=K, max_components=max_components)

    if mode == 'use_fullcosupp':
        try:
            from full_cosupp import compute_cosupp_stratification
            strat = compute_cosupp_stratification(
                f, x, y, K=K, max_depth=max_components + 2, budget=budget)
            return _centers_from_stratification(strat, f, x, y)
        except BudgetError as e:
            return [{'weights': (1, 1), 'type': 'bm_fallback',
                     'uncertain': True, 'inv': {},
                     'reason': f'full cosupp budget exceeded: {e}'}]

    if mode == 'budget':
        remaining_calls = budget.max_calls - budget.calls
        remaining_secs = budget.max_seconds - (time.time() - budget.start)
        # 残予算の半分を probe に割り当て
        if remaining_calls < 4 or remaining_secs < 10:
            return extract_centers_bm_budgeted(
                f, x, y, budget=budget, K=K, max_components=max_components)
        probe = Budget(
            max_singular_calls=max(4, remaining_calls // 2),
            max_seconds=max(10.0, remaining_secs / 2))
        try:
            from full_cosupp import compute_cosupp_stratification
            strat = compute_cosupp_stratification(
                f, x, y, K=K, max_depth=max_components + 2, budget=probe)
            budget.calls += probe.calls
            budget.log.extend(probe.log)
            if strat.get('max_stratum') is not None:
                return _centers_from_stratification(strat, f, x, y)
        except BudgetError:
            budget.calls += probe.calls
            budget.log.extend(probe.log)
        # フォールバック
        return extract_centers_bm_budgeted(
            f, x, y, budget=budget, K=K, max_components=max_components)

    raise ValueError(f"Unknown strata mode: {mode}")


def _centers_from_stratification(strat, f, x, y):
    """cosupp 層化結果 → ブローアップ中心候補に変換。"""
    max_st = strat.get('max_stratum')
    if max_st is None:
        return [{'weights': (1, 1), 'type': 'bm_fallback',
                 'uncertain': True, 'inv': strat,
                 'reason': '有効な最大層なし'}]
    gens = max_st.get('defining_generators', '')
    a_vals = [int(t) if t else 1 for t in re.findall(r'x(\d*)', gens)]
    b_vals = [int(t) if t else 1 for t in re.findall(r'y(\d*)', gens)]
    min_a = min(a_vals) if a_vals else 1
    min_b = min(b_vals) if b_vals else 1
    centers = []
    for wt in {(min_b, min_a), (min_a, min_b), (1, 1)}:
        if wt[0] >= 1 and wt[1] >= 1:
            centers.append({'weights': wt, 'type': 'bm_cosupp',
                            'uncertain': max_st.get('uncertain', True),
                            'inv': strat,
                            'reason': max_st.get('reason', '')})
    return centers or [{'weights': (1, 1), 'type': 'bm_fallback',
                        'uncertain': True, 'inv': strat,
                        'reason': '重み抽出不能'}]
