# rlct_filter.py — Singular 版 rlct_filter.lib の Python 移植

```
pip install sympy scipy numpy python-flint     # flint は任意（mod p の階数計算を高速化）
python run_examples.py                          # 全例 約 2 分
```

```python
import sympy as sp
from rlct_filter import rlct_filter
x, y, z, t = sp.symbols("x y z t")
rlct_filter([x**2 + y**3 + z**2], [x, y, z], arc=[t**3, -t**2, 0], t=t)
```

## Singular との対応

| Singular | Python | 厳密さ |
|---|---|---|
| `jacob`, `rank`、Q(t) 上の実弧チェック | `sympy` `DomainMatrix`（`QQ.frac_field(t)` 上の階数） | 厳密 |
| `dim(std(I))` | `sympy.groebner`（grevlex）の先頭単項式から Krull 次元。斉次なら局所次元と一致 | 厳密（斉次の場合） |
| `ds` 順序での `minbase` → μ(I₀) | μ_N = dim (I+m^N)/(mI+m^N) を mod p の線形代数で計算（`flint.nmod_mat`） | μ_N ≤ μ。N を上げて安定すれば μ |
| `minAssGTZ`（準素分解） | **なし** → Gauss–Newton 射影でサンプルし、SVD の階数分布で余次元を推定 | 数値 |
| 局所順序（標準基底） | **なし** → 斉次性、または m^N での切り詰め | — |
| `bfct`（D 加群の b 関数） | **なし** → 次の 2 つで代替：<br>(a) K の Newton 多面体による**上界** λ ≤ 1/t₀（`scipy.optimize.linprog`。非退化なら等号）<br>(b) レプリカ交換 MCMC による βE_β[K] = λ − (m−1)/log β の当てはめ | (a) 厳密な上界<br>(b) 数値的な証拠 |
| top 成分の数 | 縮小ランク回帰では層の構造から計算（`rrr_top_strata`）。一般の場合はなし | 構造的 |

**証明できることの違い**：Singular 版は lct_ℂ = c を b 関数で示して λ = c/2 を**証明**できました。Python 版で厳密に言えるのは次の 3 つです。

- 上界 λ ≤ c/2（実弧による）
- 上界 λ ≤ 1/t₀（Newton 多面体による）。これが c/2 を下回れば「λ < c/2」の証明になる
- 原点で平滑なら λ = c/2

下界（「lc である」）は MCMC による数値的な証拠に置き換わります。どうしても証明が要る場合は、b 関数だけ Singular を subprocess で呼ぶ併用構成にするのが現実的です。

## 結果（Singular 版と同じ例）

| 例 | 判定 | MCMC | 正解 |
|---|---|---|---|
| カスプ | **λ ≤ 5/12 < c/2 を証明**（Newton） | 0.417 | 5/12 |
| A₂ 曲面 | λ ≤ 1/2 を証明 | 0.503 | 1/2 |
| x²+y²+z² | 実弧がない。λ ≤ 3/4（Newton） | 0.752 | 3/4（実） |
| (xy, z) | λ ≤ 1 を証明 | [0.935, 0.982] | 1 |

縮小ランク回帰 14 ケース：c/2 = λ_AW は 14/14 で成立しました。MCMC の区間 [raw, fit] もすべて c/2 を含みます。(2,2,1,1) は原点で平滑なので λ = 3/2 が証明されます。

MCMC の注意点：
- 最大の β での生の値は λ − (m−1)/log β なので、m = 2 の場合は fit との差が大きく出ます。m の推定値そのものは不安定なので、判定には使っていません。
- 最初に書いたランダムウォークの温度スケジュール（焼きなまし）は、低次元成分の細い谷に鎖が閉じ込められ、λ を過大評価しました（例：(3,3,2,1) で 4.3）。レプリカ交換に切り替えて解消しています。
- 平滑な部分の寄与は β^{-(λ'−λ)} でしか減らないので、カスプのような点特異点では収束が遅くなります。
