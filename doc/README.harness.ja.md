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
