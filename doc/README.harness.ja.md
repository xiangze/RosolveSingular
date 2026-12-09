# ハーネス一式 — パッケージ化後の配置 (2026-12-01)

頂いた `rlct/` の木に合わせて import を書き換えたものです。この tar を
リポジトリのルートで展開すると、下の木がそのまま乗ります。

```
rlct/closers/core_cap.py      <- ライブラリ本体。これだけ rlct/ の下
bench/cap_soundness.py
exp/__init__.py
exp/_harness_paths.py         <- **本体 API の解決を集約した 1 ファイル**
exp/exact_star.py             <- θ* を厳密な有理数で構成して解く (中心)
exp/audit_struct.py
exp/thm6_check.py
exp/thm6_cones.py
exp/thm6_core.py
exp/diag_lamreg.py
exp/jac_rank.py
exp/fix_f32.py
exp/llc/__init__.py
exp/llc/llc_batched.py
exp/llc/llc_exact.py
exp/llc/llc_sgld.py
exp/llc/tolerance_rlct.py
exp/llc/dln_mlaw.py           <- 11/29 以降に追加 (指定の 4 本の仲間)
```

既存ファイルを上書きするのは `rlct/closers/core_cap.py` だけです
(そちらに同名がある場合はご確認ください)。

## 実行方法

パッケージ相対 import にしたので、**リポジトリのルートから `-m` で**
呼んでください。`sys.path.insert` の行は全部外しました。

```bash
python -m exp.exact_star --only dln
python -m exp.audit_struct
python -m exp.llc.llc_exact
python -m bench.cap_soundness --shapes "2-3-5:1"
```

## まず確認していただきたい 1 点

`exp/_harness_paths.py` が本体 API の解決を 1 箇所に集めています。
**配置の推測が外れていても直すのはこのファイルだけ**です。最初に

```bash
python -m exp._harness_paths
```

を実行すると全シンボルの解決結果が出ます。11 件すべて `o` なら準備完了。

確定している対応 (頂いた木から読み取れるもの):

| シンボル | 解決先 |
|---|---|
| `torch_local_rlct` | `rlct.models.torch_rlct` |
| `core_cap`, `apply_cap` | `rlct.closers.core_cap` |
| `lambda_dln_strata` | `rlct.closers.strata_closer` |
| `lc_bounds` | `rlct.closers.lc_filter` |
| `rlct_certified` | `rlct.core.certify` |

**未確定の 2 系統** (頂いた木に無かったので候補を順に試す形にしてあります):

| シンボル | 旧 | 試す順 |
|---|---|---|
| `lambda_dln` | `dln.py` | `rlct.closers.dln_oracle` → `rlct.data` → `rlct.dln` → `bench.dln` → `dln` |
| `project_to_stratum`, `make_data`, `make_teacher`, `_torch_model` | `stage_dln.py` | `rlct.data` → `exp.stage_dln` → `stage_dln` |

外れていたら `_CANDIDATES` に正しいモジュール名を 1 行足すだけです。
`stage_dln` はモジュール修飾の呼び方 (`stage_dln.project_to_stratum(...)`)
を保てるよう名前空間シムを置いてあります。

## 検証した内容

実パッケージが手元に無いので、頂いた木と同じ構成の**モックパッケージ**
(各モジュールが旧平坦モジュールに差し替わるシム) を作って確認しました。

- `python -m exp._harness_paths` → **11/11 解決**
- 全 17 モジュールが import 時にエラーを出さない
- 実際に走ることを確認: `exp.jac_rank`, `exp.diag_lamreg`,
  `exp.audit_struct`, `exp.llc.llc_exact`, `exp.llc.tolerance_rlct`,
  `bench.cap_soundness --shapes 2-2-2:1`

**シンボルが実パッケージに存在するかは検証できていません** (私の clone は
`refactor` の 2026-10-13 時点で、`newton.py` `lemmas.py` `dln_oracle.py`
`transformer_rlct.py` がまだ無い古い状態です)。`python -m exp._harness_paths`
がその確認になります。

## 直した点 (元の tarball からの差分)

- `sys.path.insert(0, "/home/claude/...")` を全ファイルから削除
- 平坦 import をすべて `exp._harness_paths` 経由に変更
- `audit_struct.py` を `main()` で包んだ (import しただけで 40 秒走っていた)
- `disable_broken_pulp` を `cap_soundness.py` から `_harness_paths.py` へ移動
  (複数のハーネスが使うため)
- `diag_rank2.py` / `diag_rank3.py` は使い捨ての診断なので同梱していません。
  必要なら `exp/diag_jacobian_rank.py` として統合します
- `*.json` / `*.log` の結果ファイルは同梱していません

## 各ファイルの役割

| ファイル | 役割 |
|---|---|
| `rlct/closers/core_cap.py` | core の O(1) 上界 `λ_core ≤ g/2` と厳密パス。`status` は `core_exact`/`unknown`/`refuted`、`m` は常に未確定を返す。自己検査 6/6 + 12/12 |
| `bench/cap_soundness.py` | DLN 形状掃引。`--shapes "2-3-5:1,..."` |
| `exp/exact_star.py` | **中心。** θ\* を整数・半整数で構成 (有理化が恒等写像であることを厳密な有理数算術で検査してから解く)。`--only dln,thm6`, `--M`, `--n-data`, `--max-depth` |
| `exp/audit_struct.py` | 既存の θ\* が記号段階で群構造を保つかを**解かずに**判定 |
| `exp/thm6_check.py` | Aoyagi Thm 6 のハーネス本体 |
| `exp/thm6_cones.py` | 母集団ファイバー内の別の活性セルの θ |
| `exp/thm6_core.py` | core イデアルのダンプと `lc_bounds` / `rlct_certified` への問い合わせ |
| `exp/diag_lamreg.py` | 自由/ゲージ/正則/core の内訳と `rank J(0)` の突き合わせ |
| `exp/jac_rank.py` | `minimal=True` の DLN 点での `rank J(θ)` |
| `exp/fix_f32.py` | `_torch_model` の float32 降格を直した効果 (λ は不変) |
| `exp/llc/llc_exact.py` | λ̂ の**定義**を厳密に数値積分 (サンプラ誤差ゼロ) |
| `exp/llc/llc_sgld.py` | devinterp の `SGLD` optimizer を直接使う逐次サンプラ |
| `exp/llc/llc_batched.py` | バッチ SGLD。`--target-crossover`, `--tight-frame`, `--perturb kernel`, `--device cuda` |
| `exp/llc/tolerance_rlct.py` | λ の不連続性と λ̂ の分解能 `δ~√(γ/nβ)` |
| `exp/llc/dln_mlaw.py` | `λ̂ ≈ λ − (m−1)/log(nβ)` を DLN 族で検証 |

## 本体側に残っている修正 (未適用)

1. **`_torch_model` の float32 降格。** `nn.Linear(...)` を作ってから
   `copy_` して `.double()` しているので float64 の値が float32 に丸まる。
   `.double()` を `copy_` の**前**に呼ぶ。λ は変わらないが、階数 1 に射影した
   因子の特異値が `3.03, 2.0e-8, 1.1e-8` になり厳密には満階数になる。
2. **`torch_rlct` の成分ごとの有理化。** `limit_denominator(10**6)` は
   階数落ちや平行性を**厳密に**壊す (実測: 階数 [1,1] → [3,3])。
   θ\* を厳密に構成する経路を本体に入れ、`limit_denominator` を通す場合は
   「どの一致を課すか」を明示的な引数にするのが筋。
3. **`core_cap` の意味論を `LocalRLCT.status` に配線する。**

---

# 追補 3 (2026-12-02): core の尋問 — 解消を走らせずに g と rank を取る

## 新しいスクリプト

| ファイル | 役割 |
|---|---|
| `exp/core_probe.py` | **解消をせずに core の `g` と `rank J(0)` を取る。** `exact_star --only dln` が 13 変数 core の解消で OOM するので、縮約 (`_eliminate_regular`) の直後で止める。`--dump` で core を `srepr` 書き出し |
| `exp/core_bound.py` | 退化した core に効く上界の探索。Newton / τ 距離を**線形計画**で解く。自己検査 5/5 健全、4 例で等号 |
| `exp/deep_probe.py` | `--max-depth` を下げて解消を通す。**打ち切った解消は健全な上界**(λ は全チャートの最小なので、解けた部分集合の最小は ≥ λ) |
| `exp/llc/llc_exact_k.py` | 一般の k の単項イデアルを (k−1) 次元求積で |
| `exp/llc/llc_exact_mc.py` | **厳密重み付き MC。MCMC でないので誤差棒が信頼できる。推奨** |
| `exp/llc/dln_mlaw.py` | `λ̂ ≈ λ − (m−1)/log(nβ_eff)` を DLN 族で |
| `exp/llc/dln_weights.py` | 解消データ `(k_j, h_j, φ)` から `nβ_eff` の指数を構成 |
| `exp/llc/dln_collapse.py` | その指数をデータ崩落で検定 |

## 使い方

```bash
# core の g と rank J(0) (12 秒、5 GB 上限内で通る)
(ulimit -v 5000000; python -m exp.core_probe --H 3-3-3 --n-data 24 \
    --dump core_333.txt)

# 退化した core への上界 (自己検査つき)
python -m exp.core_bound --core core_333.txt \
    --reported 3 --lam-reg 5/2 --lam-ref 4

# 深さを下げて解消を通す
for D in 3 4 5 6 8; do
  (ulimit -v 5000000; python -m exp.deep_probe --H 3-3-3 --max-depth $D)
done
```

## H=(3,3,3) k=1、厳密に階数 1 の点で分かったこと

```
生成元 72 本、変数 18
自由 0  ゲージ 0  正則 5 -> λ_reg = 5/2   core 13 変数 / 生成元 4 本
rank J(0) = 0 (4x13)       core の 4 本すべてが原点で 2 次以上で消える
V(g) 上の generic rank = 4  => codim = 4
```

上界の比較 (真値は参照から逆算して λ_core = 3/2、λ = 4):

| 上界 | λ_core | λ 全体 | 判定 |
|---|---|---|---|
| Krull `g/2` | **2** | 9/2 | **解消器の λ_core = 3 を棄却** |
| Newton / τ (LP) | 3 | 11/2 | **Krull より緩い。無効** |
| codim/2 (V 上の generic rank) | **2** | 9/2 | Krull と同じ |
| 真値 | 3/2 | 4 | — |

**この core は §2.5 の階層で「deep」水準** (`λ_core = 3/2 < codim/2 = 2` が
厳密な不等式、生成元は独立で generic rank = g = 4)。定義上そこは余分な
平坦性を持つので、Krull も codim も Newton もすべて届かない。
**詰めるには解消そのもの、あるいは族固有の閉じた式が必要。**

τ 上界が効かない理由: LP の最適解は 6 変数に重み 1、残り 7 変数に 0 で、
これは二部構造の**頂点被覆**。core は 6 変数群と 7 変数群の双線形形式なので
(`g₀,g₂` が 12 変数 363 項、`g₁,g₃` が 11 変数 974 項、全次数 2〜7)、
単項式・トーリックな議論では座標を変えないと退化が見えない。

### 草稿への注記

§7.3 は PLR の `rlct(DLN) = codim/2` (「quite mild」) を引いているが、
**それは λ 全体と `W₀` 全体の codim についての主張**で、core だけを見ると
deep になる。`λ = 4` なら `codim(W₀) = 8` だが `rank J(0) = 5` は
`codim >= 5` しか与えない (特異点では階数が codim を過小評価する)。
この区別を書き足すこと。

---

# 追補 4 (2026-12-02): 単元因子のバグと、追補 3 の判定の撤回

## 撤回する判定 (重要)

追補 3 の上界比較表で `Krull g/2 = 2` と `codim/2 = 2` が
「解消器の λ_core = 3 を棄却する」と書きました。**この二つは実 RLCT に
対して不健全なので撤回します。**

Krull の高さ定理は**複素**零点集合についての主張で、RLCT は**実**体積の
指数です。実零点集合が複素零点集合より小さいとき `λ > codim_ℂ/2` が
起こりえます。反例 (厳密):

```
12 変数を 3 個ずつ 4 ブロックに分け  f_j = Σ_{i∈B_j} x_i^2
K = Σ_j f_j^2 ≍ |x|^4、 実零点集合は原点のみ
斉次性より Vol{K<=ε} = ε^{12/4}·Vol{K<=1}  =>  λ = 3 > g/2 = 2
```

解消器も 0.3 秒で 3 を返します (手計算と一致)。

**健全な上界は Newton/τ の LP だけ**で、これは体積の下界から導くので
無条件に健全です。(3,3,3) core では τ = 3 で**解消器の値と一致**します。
したがって「解消器が過大評価している」という主張も撤回します。

| 上界 | (3,3,3) core | 健全性 |
|---|---|---|
| Krull `g/2` = 2 | — | **不健全。撤回** |
| codim/2 = 2 | — | **不健全。撤回** |
| Newton/τ (LP) | **3** | **健全**。4 例で等号 |
| 解消器 | **3** | 健全な上界と一致 |

追補 3 の「この core は deep 水準」も `codim/2` を真と仮定していたので
撤回します。

## `rlct/closers/core_cap.py` を差し替えました (正当性の修正)

旧実装の `refuted` 判定は `λ_core <= g/2` に依拠していたので、
**正しい解消器の値を `refuted` と誤判定しえました。** 上界を Newton/τ の
LP (`tau_cap()` を新設) に差し替えました。

- 完全交叉の厳密パス (`rank J(0) = g` → `λ_core = g/2`, `m=1`) は不変。
  そこでは `g/2` は上界ではなく**達成される厳密値**なので影響なし。
- `scipy` が無い環境では `tau_cap` が `None` を返し、上界なし
  (`hi = oo`) として扱います。`refuted` は出ません。
- 自己検査の期待値を 2 件訂正しました。`gens=[x^2]` は `K = x^4` なので
  **真値 1/4**。旧コードの「真値 1/2」は生成元の指数 2 を `K` の指数と
  混同していました。
- 回帰検査として 4 ブロック平方和の例を追加 (τ 健全 4/4・全例で等号、
  旧 `g/2` が真値を下回ることを明記)。`apply_cap` の意味論は 12/12。

## OOM の真因 — core の生成元が単元因子を抱えていた

`exp.exact_star --only dln` が H=(3,3,3) で落ちるのは解消の探索木では
ありませんでした。`--max-depth` を 3,4,5,6,8 と下げても**全く同じ**
traceback です:

```
sympy/core/power.py:1103  _eval_expand_multinomial
    multinomial_coefficients(len(p), n)      -> MemoryError
```

多項式の**冪の展開**なので、深さを下げても通りません。core の生成元を
因数分解すると可逆な因子を抱えていました:

```
g0 = -20   *                   (11項, 原点で -78) * (40項, 次数 2..4)
g1 =  20   * (u-2, 原点で -2) * (11項, 原点で -78) * (60項, 次数 2..4)
g2 = -4/13 *                   (11項, 原点で -78) * (40項, 次数 2..4)
g3 =  4    * (u-2, 原点で -2) * (11項, 原点で -78) * (60項, 次数 2..4)
```

11 項因子は原点で −78、2 項因子は −2。**どちらも局所環の単元**なので
局所イデアルを変えずに割れます (λ は局所イデアルの不変量なので
**近似ではなく厳密**)。

| | 元 | 単元除去後 |
|---|---|---|
| 項数 | 363 / **974** | 40 / **60** |
| 全次数 | 2〜**7** | 2〜**4** |
| 変数 | 13 | 12 |
| 解消 | **全深さで OOM** | **10.7 秒で完了** |

多項係数が `C(976,3) ≈ 1.5e8` → `C(62,3) ≈ 3.8e4` になります。

### 本体側に入れるべき修正 (4 件目)

4. **`ideal_resolve.py` にイデアル生成元の単元因子除去が無い。**
   `_is_monomial_times_unit` は単項式×単元の判定だけです。
   **`local_rlct_from_ideal` がイデアルを受けた直後に、各生成元から
   原点で消えない因子を割る**のが筋です。実装は
   `exp/core_resolve.py` の `drop_unit_factors()` にあります。
   併せて `resolve_singularity.py:917` の
   `_cached_factor_list(expr, max_terms=80)` は 80 項超の因数分解を
   諦めるので、イデアル経路で先に単元を落とさないとこの閾値に当たります。

## 新しいスクリプト

| ファイル | 役割 |
|---|---|
| `exp/core_resolve.py` | **単元因子を落としてから解消する。** `--no-resolve` で縮約と上界だけ、`--dump` で縮約後の core を書き出し。(3,3,3) が OOM → 10.7 秒 |

## 使い方

```bash
# core をダンプ (解消しない、12 秒)
(ulimit -v 5000000; python -m exp.core_probe --H 3-3-3 --n-data 24 --dump core_333.txt)

# 単元を落として解消 (10.7 秒)
(ulimit -v 6000000; python -m exp.core_resolve --core core_333.txt \
     --lam-reg 5/2 --lam-ref 4 --max-depth 12)

# 縮約の効果だけ見る
python -m exp.core_resolve --core core_333.txt --no-resolve

# core_cap の自己検査 (τ 上界 4/4 + 意味論 12/12)
python -c "import runpy; runpy.run_module('rlct.closers.core_cap', run_name='__main__')"
```

## 解消器の規約検査 — 9 例すべて正しい

小さい既知イデアルで突き合わせました。**不一致 2 件はどちらも私の
参照値の誤り**でした。

| イデアル | 解消器 | 真値 | 備考 |
|---|---|---|---|
| `⟨a,b⟩` | 1 | 1 | |
| `⟨ab⟩` | 1/2 | 1/2 | m=2 も正しい |
| `⟨a²,b⟩` | 3/4 | 3/4 | |
| `⟨a²−b³⟩` cusp | 5/12 | **5/12** | `K=f²` なので λ = lct(f)/2。私が 5/6 と書いたのが誤り |
| `⟨abc⟩` | 1/2 | 1/2 | m=3 |
| `⟨a,b,c⟩` | 3/2 | 3/2 | |
| `⟨ab,cd⟩` | 1 | 1 | m=2 |
| `⟨a²,b²,c²,d²⟩` | 1 | **1** | `K=a⁴+…` なので `ε^{4/4}`。私が 2 と書いたのが誤り |
| 4 ブロック平方和 / 12 変数 | 3 | **3** | `g/2=2` を超える |

規約の確認: 単一生成元 `f` では `λ = lct(f)/2`。`K = Σ g_j²` を解消して
`k_j` は `K` 自体の指数、`λ = min_j (h_j+1)/k_j` (2 の因子は無し)。

## 残っている差 (未解決)

単元除去後も `λ_core = 3`、`λ = 5/2 + 3 = 11/2`、参照 4 との差 3/2。
健全な上界と一致しているので**解消器の過大評価では説明できません**。
残る説明は **θ\* が `W₀` の最小点でない** (`λ_local(θ*) > min_{W₀} λ`)
ことで、これは λ の定義と矛盾しません。複数 seed での `λ_local` 掃引を
実行中です。

## 追補 4 の続き — 欠陥 C (座標依存性) と適合 τ

### core の 4 次部分は退化している (厳密な証明)

縮約 core は 12 変数・4 生成元、生成元の最低次はすべて 2 なので
`K = Σ g_j²` の最低次は 4 次。**その 4 次部分が正定値なら
`λ_core = 12/4 = 3` が厳密**、退化なら 3 未満。厳密な線形代数で決着する。

```
q0..q3: いずれも rank 4 / 12、符号 (2,2) の不定符号、核は 8 次元
共通核 L = ∩_j ker M_j の次元 = 4   (有理数演算で厳密)
L 上で q_0 = q_1 = q_2 = q_3 ≡ 0    (代入して厳密に 0)
=> 4 次部分は退化  =>  λ_core < 3
```

### 欠陥 C — 解消器が線形座標変換で答えを変える

`L` を座標軸に乗せた有理基底で同じイデアルを解き直すと:

| 座標 | 解消器 `λ_core` | `m` | τ | 時間 |
|---|---|---|---|---|
| 元 | **3** | 2 | 3 | 10.8s |
| `L` 適合 | **2** | 2 | 2 | 6.7s |

λ は線形座標変換で不変なので**少なくとも一方は誤り**。λ は全チャートの
最小なので小さい方 (2) が正しい上界で、`λ_core = 3` は棄却される。
両座標で解消器の値が τ にちょうど一致するので
`resolve_singularity.py:808 _chart_newton_close` を疑ったが、**測定で否定された**:
`certify.newton_nondegenerate` は根チャートの `K = Σ g_j²` に対して
**両座標とも `unknown`** を返す (項数 2108 / 1643、242 秒 / 157 秒)。
したがって根チャートで Varchenko の打ち切りは発火しておらず、
**機構の帰属は未解決**である (深いチャートで発火する可能性は残る)。

ただし `λ_core <= 2` は**解消器を使わずに**出る (τ の LP + 厳密な線形代数
だけ)。よって**解消器が元の座標で返す 3 が誤りであることは単独で確定する。**

### 新しい道具 — `tau_adapted()` (`exp/core_bound.py`)

τ の LP は単項式の支持集合に依るので座標依存だが、λ は線形変換で不変なので

```
λ_core <= min over 線形座標変換 Q の  tau(Q·gens)
```

が健全な上界。**正しい Q は 2 次部分の共通核を座標軸に乗せるもの**で、
ランダムな直交変換 6 回ではすべて 3 のままだった(無作為では当たらない)。

```bash
python -m exp.core_bound --adapted --core core_333.txt \
    --reported 3 --lam-reg 5/2 --lam-ref 4
```

自己検査 3/3、3 例すべて等号 (非退化例では `dim L = 0` で τ = 3 が厳密、
退化例 2 つでは真値に一致)。

### 新しいスクリプト (追加)

| ファイル | 役割 |
|---|---|
| `exp/core_bound.py` | `tau_adapted()`, `degenerate_subspace()`, `adapted_basis()` を追加。`--adapted` |
| `exp/core_lam_mc.py` | `λ̂ = nβ·E[K]` を MH で測る。**使用上の注意**: 縮尺則 `λ̂ = f(nβ/γ^{D/2})` があるので γ を上げると実効 nβ が `γ^{D/2}` で割られる。γ=2500, D=4 では nβ=1e8 でも実効 16 で漸近領域に入らない。γ=1 では高 nβ でサンプラが破綻する。**判定には使えない。裏取りのみ** |

### 判定に数値を使って 3 回誤った記録

1. Krull `g/2` で棄却 → 実数体で不健全(撤回)
2. 「4 次部分は非退化」→ 球面制約を入れず原点に落ちた解を拾っていた(撤回)
3. 局所化した λ̂ = 1.50 → 自分の縮尺則により実効 nβ が 16 で漸近領域外(撤回)

決着したのは厳密な線形代数(共通核)と座標変換による食い違いで、
どちらも浮動小数の最適化もサンプラも使っていない。
**判定は厳密演算に載せること。**

---

# 追補 5 (2026-12-02): 本体への修正を適用、不一致を欠陥 4 件に分解

## 本体に当てた修正 (patch 同梱)

`patches/0001-unit-factors-and-tau-cap.patch` に commit 済みの差分があります。

1. **`nn_rlct._drop_unit_factors_ideal()` を追加**し、`local_rlct_from_ideal` の
   正則方向消去の直後・解消の直前に呼ぶ(欠陥 A)。
2. **`core_cap.tau_cap()` を新設**し `refuted` の基準を `g/2` から
   Newton/τ の LP に差し替え(欠陥 B)。自己検査の期待値 2 件も訂正。

検査: 単元つきの `⟨ab·(3+a)⟩` が素の `⟨ab⟩` と同じ 1/2 を返す。

## DLN 掃引の回帰 — 12/12、直した 0・壊した 0

A・B 適用後に 12 形状を回し直して **λ が一つも変わらなかった**。
A は厳密性を保つ性能修正なので中立は想定どおりで、**これは回帰として
厳密性を裏づける**。B は判定の意味論だけを変える。

## 不一致 4 件は 2 種類に分かれる

参照は `λ_DLN = ρ/2 + λ₀` と分解できる。

| 形状 | k | 参照 | ρ/2 | λ₀ | 掃引 | core | |
|---|---|---|---|---|---|---|---|
| 2-1-5 | 1 | 3 | 3 | **0** | 3 | 空 | 一致 |
| 3-2-3 | 2 | 4 | 4 | **0** | 4 | 3 | 一致 |
| **3-3-3** | **1** | **4** | 5/2 | 3/2 | **9/2** | **空** | 不一致 |
| **2-2-5** | **1** | **7/2** | 3 | 1/2 | **5** | **空** | 不一致 |
| **2-3-5** | **1** | **4** | 3 | 1 | **5** | **空** | 不一致 |
| **3-2-3** | **1** | **7/2** | 5/2 | 1 | **4** | **3** | 不一致 |

**`λ₀ = 0` の 2 件は完全に一致。** 不一致 4 件のうち **3 件は core が空**で、
`_eliminate_regular` の各段は陰関数定理の適用で各段きっかり `1/2` を寄与する
ので、**core が空で消去が尽きているなら `λ_local = codim/2` はその点で厳密**。
解消器をどう直しても 9/2 は 4 にならない。

**欠陥 D**: `minimal=True` が、最小の層が特異 (`λ₀ > 0`) なとき `W₀` の
**滑らかな点**に着地している。原因は点の構成で、λ の計算ではない。
`strata_closer` は層のデータを持っているので、そこから θ\* を組むのが筋。

これは「λ_reg の計算そのものを読む」という以前の最優先項目が、
**3 件については見当違いだった**ことを意味する。

## 点の違いか座標の違いか — 座標だった

`L` は座標に依らない内在的部分空間なので、**`L` 適合座標は点ごとに
well-defined な正規座標**を与える。

| seed | λ_reg | dim L | 元の座標 | **`L` 適合** |
|---|---|---|---|---|
| 0 | 5/2 | 4 | 3 | **2** |
| 1 | 5/2 | 4 | 2 | **2** |
| 2 | 5/2 | 4 | 3 | **2** |
| 4 | 5/2 | 4 | 3 | **2** |

**正規座標では全 seed が 2 で一致。ばらつきは点の違いではなく座標の違い。**

## 欠陥 C の機構 — 新しい手がかり

`_chart_newton_close` は否定済み(`newton_nondegenerate` が両座標で `unknown`)。
新しい手がかりは、**どの実行もチャート 1 個・閉 0・状態 `resolved` で、
ブローアップが一度も実行されていない**こと。根ノードをいきなり「解消済み」と
判定する箇所が疑わしい(`ideal_resolve` の `_is_monomial_times_unit` 周辺、
中心選択 `_min_center` / `_ilp_min_hitting_set`、分枝限定の打ち切り)。
これが「どの座標でも λ = τ」になる理由を説明する。

## 新しいスクリプト

| ファイル | 役割 |
|---|---|
| `exp/coord_vs_point.py` | 座標効果と点効果の切り分け。`--maps` でランダム線形変換、`L` 適合座標での正規化、チャート木の要約 |
| `exp/core_lam_mc.py` | `λ̂ = nβ·E[K]` を MH で測る。**判定には使えない** — 縮尺則により γ を上げると実効 nβ が `γ^{D/2}` で割られる。docstring に注意書きあり |

```bash
python -m exp.coord_vs_point --H 3-3-3 --seeds 0,1,2,4 --maps 4
```

## 参照値なしで検算する方法 (重要)

今日の欠陥はすべて**不変量による検証**で捕まった。閉形式が無い網にも使える
一般的な手順を `claude/verification-without-reference.md` と草稿 §7.7 / §7.8 に
まとめた。要点だけ:

- **生成系不変性** (λ はイデアルだけに依る) と**局所微分同相不変性**、
  **直和の加法性**、**正則方向の付加** (`+1/2`)、**ゲージ次元**、**縮尺則**
- **τ の LP は常に回せる健全な上界**で、しかも**線形座標変換で最小化できる**。
  正しい変換は 2 次部分の共通核を軸に乗せるもの(無作為では当たらない)
- **最低次斉次部分が正定値なら `λ = d/D` が厳密**。有理係数 SOS として
  検証可能な証明書になる。上界と挟めば λ が確定する
- `g/2` と `codim_ℂ/2` は実 RLCT には**使えない**
- 浮動小数の問題は λ の計算ではなく θ\* の側にある。**桁ではなく一致を課す**。
  ReLU は活性パターンが開いた箱で一定なので区間演算で検証できる。
  tanh / softmax は有限決定性に頼り、λ が安定し**かつ τ 証明書が同じ値を
  返す**ところまで打ち切り次数を上げる

---

# 追補 6 (2026-12-02): 不変量テスト群 — 参照値なしで λ の計算を監査する

## `exp/invariance_tests.py`

λ は厳密な不変性を多く持つので、**答えを知らなくても実装を監査できる**
(メタモルフィック・テスト)。**今日見つけた欠陥 A・C は、どちらもここに
挙げた関係で捕まる。**

| 関係 | 内容 | λ のずれ |
|---|---|---|
| `unit` | 生成元に原点で非零な因子を掛ける | 0 |
| `combo` | `g_0 += p · g_1` | 0 |
| `perm` / `dup` | 順序を逆にする / 重複させる | 0 |
| `linear` | 有理成分の単模変換 | 0 |
| `nonlin` | `x_i -> x_i + x_j²` (原点を固定する局所微分同相) | 0 |
| **`adapted`** | **2 次部分の共通核 `L` を座標軸に乗せる** | 0 |
| `reg_half` / `reg_quarter` | 変数 `u` と生成元 `u` / `u²` を足す | +1/2 / +1/4 |
| `directsum` | 変数 `p,q` と生成元 `p·q` を足す | +1/2 |
| `tau` / `tau_adapted` | **不等式** `λ ≤ tau` | — |

`tau` は不等式なので**違反は解消器の誤りを単独で確定させる**。他は等式なので
違反は「どちらが正しいか」までは言わないが、λ は全チャートの最小なので
**小さい方が正しい上界**である。

```bash
python -m exp.invariance_tests --selfcheck              # 検査器自身の検証
python -m exp.invariance_tests --core core_333.txt --lam-reg 5/2
```

## 自己検査 — 6 例・破れ 0

| イデアル | 真値 λ | dim L | 結果 |
|---|---|---|---|
| `⟨ab⟩` | 1/2 | 0 | 10/10 |
| `⟨a,b⟩` | 1 | 0 | 10/10 |
| `⟨a²,b⟩` | 3/4 | 0 | 10/10 |
| `⟨ab,cd⟩` | 1 | 0 | 10/10 |
| 4 ブロック平方和 / 12 変数 | 3 | 0 | 10/10 |
| `⟨x0x1,x2x3,x4x5,x6x7⟩` / 12 変数 | 2 | **4** | **12/12** |

最後の例は **`adapted` 関係そのものを検証するために必要**。他の 5 例は
`dim L = 0` で `adapted` が適用不可なので、それだけでは「`adapted` が
破れた ⇒ 解消器のバグ」と「`adapted` 変換自体のバグ」を区別できない。
`dim L = 4` かつ真値既知のこの例で通ったので、変換は健全である。

## (3,3,3) core の監査 — 10 通過・2 破れ

```
基準: λ = 3  m = 2   tau = 3  tau_adapted = 2 (dim L = 4)
  tau          λ = 3 <= 3 ... o
  tau_adapted  λ = 3 <= 2 ... **X 不健全 — 解消器の誤りが確定**
  unit/combo/perm/dup  λ = 3 ... o
  linear       λ = 3 期待 3 ... o      <- ランダム線形変換では捕まらない
  nonlin       λ = 3 期待 3 ... o      <- 非線形変換でも捕まらない
  adapted      λ = 2 期待 3 ... **X 不変性の破れ**
  reg_half/reg_quarter/directsum  ... o
健全に言えるのは λ <= 9/2 (λ_core <= 2)
```

**捕まえるのは `L` 適合変換だけ。**ランダムな線形変換・非線形変換は素通りする。
退化部分空間を狙って座標を合わせることが本質で、無作為では当たらない。

## 不一致 4 件はすべて欠陥 D (点の選択) だった

`run_one` の内訳を取ると:

| 形状 | k | 参照 | ρ/2 | λ₀ | λ_reg | λ_core | λ | core |
|---|---|---|---|---|---|---|---|---|
| 3-2-3 | 1 | 7/2 | **5/2** | 1 | **7/2** | 1/2 | 4 | 3 |
| 3-2-3 | 2 | 4 | 4 | 0 | 7/2 | 1/2 | **4** | 3 |
| 3-3-3 | 1 | 4 | 5/2 | 3/2 | 9/2 | 0 | 9/2 | 空 |
| 2-3-5 | 1 | 4 | 3 | 1 | 5 | 0 | 5 | 空 |

**(3,2,3) は k=1 と k=2 でまったく同じ内訳を返す** ので、`minimal=True` は
k を区別せず同じ点を返している。その点は k=2 では最小だが k=1 では最小でない。
`λ_reg = 7/2 > ρ/2 = 5/2` は消去が最小の層より 2 本多いこと、すなわち
**その点がより退化していない**ことを意味する。

**掃引側に欠陥 C の例は無い。**欠陥 C は `exact_star` の点で座標検査によって
のみ見える。

注意: `run_one` は `multiprocessing` の spawn を使うので、**heredoc
(`python - <<EOF`) から呼ぶと子プロセスが親スクリプトを読めずに失敗する。**
必ずファイルに書いて実行すること。

---

# 追補 7 (2026-12-02): チャート恒等式の代入検証を判定箇所に入れた

## 本体に当てた修正 (`patches/rlct-fixes-20261202.patch`、2 commit)

### `resolve_singularity._verify_chart_identity()` — 新設

チャートを「解消済み」と宣言する**直前**に、引き戻しの恒等式を代入で検証する。

```
f(phi(y))  ==  y^k * unit * f_rest(y)
```

`Chart` は `phi`(現在の座標 → もとの座標)、`k`、`h`、`unit`、`f_rest` を
持ち、`Chart.identity()` が右辺を組み立てるので、左辺を `phi` の代入で作って
差が 0 かを記号で確かめるだけでよい。`resolved = True` を立てる **4 か所
すべて**(cache / newton / product / 本物の単元の場合)で呼ぶ。
不通過のチャートは `status` に `-unverified` が付き、理由が `warnings` に入る。
`verify_charts`(既定 on)と `verify_max_terms` で制御。12 変数・2108 項の
`f` で代入が約 4 秒なので、既定で入れても実用的。

**陰性対照 8/8 検出。** `(ab)²` と cusp `(a²−b³)²` の健全なチャートに対し、
`k[0]` を +1、`unit` を 2 倍、`phi` の 1 成分を 2 倍、`f_rest` に +1 と
それぞれ壊すと**すべて False**になり、健全なものは True。
検出しない検査は無価値なので、この対照が本体である。

### `nn_rlct`: `Resolution.warnings` を `notes` に伝播

**これまで解消器の警告は捨てられていた。**そのため

- `recenter=False` なので lambda を過大評価している可能性がある
- `prune='ties'` なので m は下限の可能性がある
- 引き戻しの恒等式が成立しないチャートがある

といった**解消器が自分で出していた警告が呼び出し側から一切見えなかった**。
チャートが `-unverified` の場合は明示的な注記も足す。

## 欠陥 C の切り分け — 帳簿は正しい。原因は探索の不足

(3,3,3) core で両座標系のチャートを検証した結果:

| 座標 | λ_core | resolved チャート | 引戻し | 単元 | ヤコビアン | 値 |
|---|---|---|---|---|---|---|
| 元 | 3 | `C0-u_0_weight_2_2-u_1_weight_2_2` k=[2,2] h=[5,5] | **o** | o | o | o |
| `L` 適合 | 2 | `C0-z7-z11` k=[2,2] h=[3,3] | **o** | o | o | o |

**12 変数・2108 項の多項式に対する引き戻し恒等式も厳密に成立。**
したがって

- 帳簿 (`k`, `h`, `phi`, `unit`) は正しい
- **両方の値は λ の健全な上界**であり、小さい方 2 が良い上界
- 過大評価の原因は**算術ではなく探索の不足**

### 前回の読みの訂正 (2 件)

- 「**ブローアップが一度も実行されていない**」→ **誤り。撤回。**
  チャート名 `C0-u_0_weight_2_2-u_1_weight_2_2` のとおり 7 回実行されている。
  `charts` を「全チャート」と取り違えた私の計測ミス。
- 「**閉じたチャートが一つも無い**」→ **誤り。撤回。**
  `closed` は Newton 打ち切り専用のフィールドで、本物の単項式化は
  `resolved=True`。各座標系でちょうど 1 つが `resolved`。

### 正確な内訳

```
元の座標     : nodes=43  resolved=1  blowup=7   pruned=35
L 適合座標   : nodes=21  resolved=1  blowup=5   pruned=15
```

### recenter=False は原因ではない

`recenter=True` で回すと警告は消える(フラグは効いている)が
**λ は 3 と 2 のまま**。

### 残る容疑は深さ予算に依存した枝刈りの下界

`resolve_singularities` 自身のコメントがこう認めている。

> LB の予算 M は「残り max_depth 回で解消しきる」ことを前提にしている。
> max_depth が小さすぎると、本来なら解消できない (= 例外になるべき) 枝まで
> 刈ってしまい、**誤った lambda を返しうる**。

一方 `prune='ties'` の警告文は「**lambda は正しいですが**、位数 m は下限の
可能性があります」と言っており、**コード自身の但し書きより強い主張**をして
いる。座標で 3/2 に割れる事実と `tau_adapted = 2 < 3` は但し書き側を支持する。
`prune=False` と `max_depth` を上げた比較を実行中。

## 新しいスクリプト

| ファイル | 役割 |
|---|---|
| `exp/verify_resolution.py` | 解消のチャートごとに 4 つの検査を回す。(1) 引き戻し恒等式 (2) `f_rest` の単元性 (3) `\|det Dphi\| = y^h ×(原点で非零)` と報告された `h` の一致 (4) `min(h+1)/k` と報告値の一致。`--adapted` で両座標系を比較し、**両方通れば「帳簿は正しい、原因は探索」と判定**する |

```bash
python -m exp.verify_resolution --selfcheck          # 4 例、全検査通過
python -m exp.verify_resolution --core core_333.txt --adapted
python -m exp.verify_resolution --core core_333.txt --recenter true
```

自己検査は `⟨ab⟩` `⟨a²,b⟩` `⟨abc⟩` cusp `⟨a²−b³⟩` の 4 例で全検査通過
(cusp は 3 回ブローアップ + 中心の付け替えを要する例)。

---

# 追補 8 (2026-12-02): `git am` が当たらない場合の適用スクリプト

## なぜ patch が当たらないか

同梱の `patches/rlct-fixes-20261202.patch` は**私の古いクローン
(2026-10-13 時点、平坦配置、`master`)** に対する差分です。`refactor` では

- `nn_rlct.py` → `rlct/models/nn_rlct.py`
- `resolve_singularity.py` → `rlct/core/resolve_singularity.py`
- `core_cap.py` → `rlct/closers/core_cap.py`

に移っており、さらに `.gitignore` が既に index にあるので

```
error: .gitignore: already exists in index
error: nn_rlct.py: does not exist in index
```

になります。文脈行も 1 か月半ぶんずれている可能性があります。

## `patches/apply_fixes.py` を使ってください

**文脈行ではなくアンカー文字列を探して挿入する**ので、行番号のずれと配置の
違いの両方に耐えます。**再実行しても二重に当たりません。**

```bash
# リポジトリのルートで
python patches/apply_fixes.py --repo . --dry-run    # 当てずに確認
python patches/apply_fixes.py --repo .              # 当てる
```

- `nn_rlct.py` / `resolve_singularity.py` / `core_cap.py` を
  平坦配置・`rlct/models`・`rlct/core`・`rlct/closers` の順に探し、
  見つからなければ木を歩いて探します
- 書き換える前に `<ファイル名>.bak-20261202` に元を保存します
- `core_cap.py` は差分ではなく**ファイルごと差し替え**
  (同梱の `patches/core_cap.py`)。すでに `tau_cap` があればスキップ
- アンカーが見つからない箇所は `**X アンカーが見つかりません**` と報告して
  **その 1 か所だけ未適用**にします (他は当たります)

## 検証した内容

`refactor` と同じ配置の mock リポジトリを作り、**パッチ前のソース**
(`git show 7ed8a83:` で取り出したもの) に当てて確認しました。

| 確認 | 結果 |
|---|---|
| 適用 | **11/11** |
| 2 回目の実行 (冪等性) | 適用 0 件、全件「すでに適用済み」 |
| 構文 | 3 ファイルすべて OK |
| 適用後に真値が出るか | **5/5** (`⟨ab⟩` `⟨a²,b⟩` `⟨abc⟩` `⟨a,b,c⟩`、および単元つき `⟨ab(3+a)⟩`) |
| 新しい警告 | 6 変数 + `recenter_max_vars=4` で発火、`=8` では発火せず、λ はどちらも 3/2 (偽警報なし) |
| 陰性対照 | `k` を壊す / `unit` を 2 倍 → どちらも False、健全な chart は True |

## 当てたあとの確認コマンド

```bash
python -c "import runpy; runpy.run_module('rlct.closers.core_cap', run_name='__main__')"
python -m exp.verify_resolution --selfcheck
python -m exp.invariance_tests --selfcheck
python -m bench.cap_soundness --shapes "2-2-2:1,3-3-3:1,2-3-5:1"
```

最後の掃引は **λ が一つも変わらないこと**が期待される結果です
(単元因子の除去は厳密性を保つので、変わったら何かがおかしい)。
