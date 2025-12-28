
# JPX Tokyo Stock Exchange Prediction

[![繁體中文](https://img.shields.io/badge/lang-繁體中文-blue.svg)](README.md)
[![English](https://img.shields.io/badge/lang-English-red.svg)](README.en.md)
[![日本語](https://img.shields.io/badge/lang-日本語-ff69b4.svg)](README.ja.md)

## 1. Best Private Score

**Sharpe Ratio**: **0.316**
![Best Sharpe Ratio](images/Best%20Sharpe%20Ratio.png)

*(注：LightGBMのnum_boost_roundを200から300に増やすことで、スコアが0.305から0.316に向上しました)*
*(Sharpe Ratioは「取ったリスク1単位あたり、平均してどれだけの超過リターンが得られたか」を示す指標です。)*

---
## 2. データ前処理

コンペティション提供の株価データ (`stock_prices.csv`) を使用しました。これには2017年から2021年の約2,000銘柄の日次データ（始値、高値、安値、終値、出来高）が含まれます。

**前処理ステップ**:
1. 日付をdatetime形式に変換
	```python
	train_prices["Date"] = pd.to_datetime(train_prices["Date"])
	```
2. 証券コードと日付でソートし、時系列の整合性を確保
	```python
	train_prices = train_prices.sort_values(["SecuritiesCode", "Date"]).reset_index(drop=True)
	```
3. 欠損値と外れ値の処理（無限大を0に変換）
	```python
	features = features.replace([np.inf, -np.inf], 0)
	features = features.fillna(0)
	```

---
## 3. 特徴量エンジニアリング

本コンペティションは **クロスセクション・ランキング（cross-sectional ranking）** 問題です。モデルの出力に基づいて毎日約2,000銘柄をランク付けし、パフォーマンスの良い銘柄を選定することが目標であり、個別の株価リターンを正確に予測することではありません。そのため、以下の設計原則を採用しました：

1. 短期的な価格変動（モメンタムと平均回帰）に焦点を当てる
2. 相対的・比率的な特徴量を使用し、スケールの違いや市場共通因子の影響を低減する
3. 過去に利用可能な情報のみを使用し、未来情報の漏洩（Look-ahead bias）を防ぐ
4. 特徴量の数を抑制し、日次の高ノイズデータにおける過学習を防ぐ

これらの原則に基づき、元の **OHLCV（始値、高値、安値、終値、出来高）** を **24個の特徴量** に拡張し、5つのカテゴリに分類しました。

---
### 3.1 反転因子（Reversal Factors）

**設計動機**
短期（日次）の金融データでは、市場心理や流動性要因により価格が過剰反応（overreaction）し、その後平均回帰（mean reversion）することがよくあります。特に株価が大幅に下落した後、翌日に反発する確率は高まる傾向があるため、反転因子は本プロジェクトの核となるシグナルです。

**使用特徴量**

- intraday_return = (Close - Open) / Open
- reversal_signal = - intraday_return
- reversal_signal_sq = (reversal_signal)^2

ここで、`reversal_signal` は日中の下落幅を直接反映し、二乗項は非線形効果を捉え、モデルが「小幅な調整」と「極端な乖離」を区別できるようにします。

**ランキングへの貢献**
反転因子は「反発の可能性が高い銘柄」を当日のランキング上位に引き上げ、戦略全体の安定性とSharpe Ratioの向上に寄与します。

---

### 3.2 市場構造と流動性（Market Structure & Liquidity）

**設計動機**
価格変動だけに依存するとノイズの影響を受けやすくなります。価格変動の「質」や「取引のしやすさ」を記述する市場構造関連の特徴量を追加し、モデルがシグナルの信頼性を判断できるようにしました。

**使用特徴量**

- volatility = (High - Low) / Close
- amplitude = (High - Low) / Open
- volume_log = log(1 + Volume)
- price_position = (Close - Low) / (High - Low)

対数出来高は時価総額の異なる銘柄間のスケール差を縮小します。`price_position` は終値が日中のレンジ内のどこにあるかを示し、売買圧力の構造的な情報を反映します。

**ランキングへの貢献**
これらの特徴量は、「リターンは同じだが市場状態が異なる」銘柄を区別し、モデルが高ノイズや低流動性の銘柄を過度に好むのを防ぎます。

---

### 3.3 マルチホライゾン・モメンタム（Multi-horizon Momentum）

**設計動機**
単一期間のリターンシグナルは不安定な場合があります。短期および中期の過去情報を組み込むことで、トレンドが持続可能かどうかをモデルが判断できるようにし、反転因子を補完します。

**使用特徴量**

- 多期間リターン：return_2d, return_3d, return_5d, return_10d, return_20d
- 移動平均乖離率：close_ma5_ratio, close_ma10_ratio, close_ma20_ratio
- ボラティリティ移動平均：volatility_ma5, volatility_ma10, volatility_ma20

リターンと移動平均乖離は、価格がトレンドにあるか、買われすぎ/売られすぎの状態かを示し、ボラティリティ移動平均は市場環境が高リスクか安定的かを記述します。

**ランキングへの貢献**
マルチホライゾン設計により、モデルはランキング時に「短期的な反発機会」と「中期的なトレンドの継続性」の両方を考慮できます。

---

### 3.4 相対強度（Relative Strength）

**設計動機**
日次データでは、市場全体の動きが多くの銘柄のパフォーマンスを支配することがよくあります。絶対リターンを直接使用すると、モデルは個別の銘柄差ではなく市場の方向性を学習してしまう可能性があります。そのため、市場に対する相対的な特徴量を導入し、市場要因を除去（de-marketize）しました。

**使用特徴量**

- relative_return = intraday_return − market_average_return
- relative_volatility = volatility − market_average_volatility
- relative_volume = volume_log − market_average_volume

市場平均は、その日の全銘柄のクロスセクション平均で近似しています。

**ランキングへの貢献**
相対強度特徴量により、モデルは「同じ日の中で誰がより良いパフォーマンスを出したか」に集中でき、コンペティションのランキング目的に合致します。

---

### 3.5 相互作用特徴量（Interaction Features）

**設計動機**
単一のシグナルの信頼性は市場環境によって異なる場合があります。金融的な直感に基づく少数の相互作用特徴量を追加し、モデルに「文脈依存性」を学習させました。

**使用特徴量**

- reversal_x_vol = reversal_signal × volatility
- reversal_x_volume = reversal_signal × volume_log
- momentum_x_vol = return_2d × volatility

これらの特徴量は、高ボラティリティや高出来高のシナリオ下で、反転やモメンタムシグナルがより予測力を持つかどうかを捉えます。

---

### 3.6 特徴量数の制御と過学習

最終的な特徴量数は **24個** に制御しました。主な考慮事項は以下の通りです：

- 日次データの高ノイズにより、特徴量が多すぎると過学習しやすい
- 明確な金融的意味を持ち、解釈可能な特徴量を選択
- LightGBMの決定木モデルの特性を活かし、非線形分割を効果的に利用

---

## 4. モデルアーキテクチャ

**LightGBM + Mean Reversion Rule（平均回帰ルール）** のハイブリッド戦略を採用しました。

### 4.1 モデル選択の経緯

3つの実験段階を経ました：

| フェーズ | モデルの組み合わせ                                               | Sharpe Ratio (Public LB) |
|------|-----------------------------------------------------------|--------------------------|
| 1    | 純 MLP                                                    | -0.055                   |
| 2    | MLP + Mean Reversion                                      | 0.28                     |
| 3    | LightGBM + Mean Reversion (Round=200, Baseline)           | 0.305                    |
| 4    | LightGBM + Mean Reversion (Round=300, Strategy: Median)   | 0.298                    |
| 5    | LightGBM + Mean Reversion (Round=300, Strategy: Constant) | **0.316**                |

分析の結果、Mean Reversionルールはモデルのパフォーマンスを効果的に安定させることがわかりました。LightGBMの最適化過程では、学習ラウンド数を増やす（Round=300）ことでスコアが向上しましたが、不適切な欠損値補完（Medianなど）を組み合わせると過学習によりスコアが悪化（0.298）することが判明しました。最終的に **LightGBM (Round=300) と Constant補完** の組み合わせがベスト（0.316）であることを確認しました。

- **入力**: 24の特徴量
- **出力**: 翌日の個別株リターンの予測
- **学習データ**: 直近120取引日（約半年）のデータを使用
- **パラメータ**:
	- learning_rate = 0.05
	- num_leaves = 31
	- num_boost_round = 300
	- early_stopping_rounds = 50
	- feature_fraction = 0.8
	- bagging_fraction = 0.8

#### 4.1.1 純 MLP アーキテクチャの詳細 (補足)
初期の実験ではHybridMLPアーキテクチャを試しました：
- **アーキテクチャ**: 3層全結合層
  - Layer 1: Input $\rightarrow$ Dense(64) $\rightarrow$ ReLU $\rightarrow$ Dropout(0.2)
  - Layer 2: Dense(64) $\rightarrow$ Dense(32) $\rightarrow$ ReLU $\rightarrow$ Dropout(0.1)
  - Output: Dense(32) $\rightarrow$ Dense(1)
- **損失関数**: MSELoss
- **オプティマイザ**: Adam (lr=0.001)
- **学習設定**: Batch Size 2048, Epochs 15 (Early Stopping patience=5)
- **特徴量**: 約10個のコア特徴量 (Open, High, Low, Close, Volume, Return, Neg_Return, Volatility, Volume_log, Price_Position)

しかし、このモデルは検証セットでパフォーマンスが悪く（Sharpe Ratio -0.055）、日次データのノイズが大きすぎて深層ネットワークが過学習したこと、および特徴量の少なさがモデルの表現力を制限したことが原因と推測されます。

### 4.2 Mean Reversion ルール

核となる計算式：`Score = -(Close - Open) / Open`

ロジック：今日大きく下がれば下がるほど、明日反発する確率が高くなる（短期反転効果）。

### 4.3 ハイブリッド戦略
最終予測 = **60% × LightGBM 予測** + **40% × Mean Reversion 予測**

この設計は、機械学習の適応力とルールベース戦略の安定性を組み合わせています。

---

## 5. ハイパーパラメータチューニングとハイブリッド戦略分析

### 5.1 LightGBM ハイパーパラメータチューニング

LightGBMが本コンペティションのテーブルデータに適していることを確認した後、主要なハイパーパラメータの実験的調整を行いました：

- `learning_rate`
- `num_leaves`
- `num_boost_round`
- `early_stopping_rounds`
- `feature_fraction`
- `bagging_fraction`

実験では **時系列分割による Train / Validation 設定** を採用し、Look-ahead biasを避けるために過去データのみで学習し、直近データで検証を行いました。評価指標は従来の回帰誤差（RMSEなど）ではなく、コンペティションの実際のスコアリングに合わせて **Validation Sharpe Ratio** を直接使用しました。

![Hyperparameter Tuning](images/Experimental%20hyperparameter%20tuning.png)

プログラムの実装では、**ループによる複数パラメータセットの自動テスト** を行いました。各セットはEarly Stoppingを用いて独立して学習されました。各セットのValidation Sharpe Ratioを記録し、最も高いパフォーマンスを示したセットを選択しました。

![Tuning Result](images/Automated%20testing%20of%20multiple%20sets%20of%20hyperparameters.png)

実験の結果、ハイパーパラメータ調整によりValidation Sharpe Ratioは向上しましたが、Kaggle Private Leaderboardでの最終結果（最高約0.298）は、元の固定パラメータのベストベースライン（0.305）よりもわずかに低いままでした。

![Result Comparison](images/Experimental%20hyperparameter%20tuning%20result.png)

**補足観察：num_boost_round による過学習リスク (感度分析)**

重要な現象が観察されました。Early Stoppingを使用していましたが、`num_boost_round` の上限を300から1000に緩和すると、Kaggle Public LBスコアは逆に **0.316から0.288** に低下しました。

![Overfitting Analysis](images/Overfitting%20Analysis.png)

これは **検証セットへの過学習 (Overfitting to Validation Set)** のリスクを示しています。非常に非定常な金融市場において、特定の過去期間（検証期間）の微細な法則に過剰に最適化すると、それらの法則が未来（テストセット）には持続せず、予測ノイズとなることが多いです。

そのため、本プロジェクトでは `num_boost_round = 300` に制限することを一種の **正則化 (Regularization)** 手段として採用し、モデルに最も重要な一般的特徴のみを学習させることで、より良い汎化性能を達成しました。

---

### 5.2 ハイブリッド戦略の重み分析

モデルのパラメータに加えて、**機械学習とMean Reversionの混合比率** についても体系的なテストを行いました。モデルパラメータを固定し、重みを変えて検証セットでのSharpe Ratioを評価しました。

![Mixing Ratio](images/Mixing%20ratio%20by%20weight.png)

実験により、特定の重みが検証セットでより良い結果を出したとしても、隠されたテストセットでは結果が安定して再現されないことが示され、時間枠や市場状態に対する感度があることが分かりました。

---

### 5.3 欠損値補完戦略の実験 (Missing Data Imputation)

さらに、異なる欠損値補完方法がモデルの性能に与える影響をテストしました。最終的なハイブリッドモデルをベースラインとして、以下の4つの戦略をテストしました：

1. **Constant (0)**: すべての欠損値を0で埋める (Baseline)
2. **Mean**: 特徴量の平均値で埋める
3. **Median**: 特徴量の中央値で埋める
4. **Forward Fill (ffill)**: 前日の値を引き継ぐ（証券コードごとにグループ化）

**実験結果 (Validation IC Score / Sharpe Proxy)**:

![Validation Score (IC) Result](images/Validation%20Score%20(IC)%20Result.png)

| Imputation Strategy | Validation Score (IC) | Note                 |
|---------------------|-----------------------|----------------------|
| Constant (0)        | -0.004467             | Baseline (オリジナル)     |
| Mean                | -0.003433             |                      |
| Median              | **-0.003310**         | Validation Setでは最良 |
| Forward Fill        | -0.003801             |                      |

**Kaggle Public Leaderboard 検証**:

Median戦略はローカル検証セットではより良い結果（IC -0.0033 vs -0.0044）を出しましたが、Public LBテストでは以下のようになりました：

![Kaggle Public LB Comparison](images/Kaggle%20Public%20Leaderboard%20Score.png)

- **Constant (0)**: Public LB **0.316**
- **Median**: Public LB 0.298

**結論**:

実験の結果、**Median補完** は検証セットでより良く機能しましたが、**Constant (0) 補完** はPublic LBでより優れた汎化性能（0.316 vs 0.298）を示しました。

これは、外れ値を含む高ノイズの日次取引データにおいて、統計的補完（平均/中央値）が過学習やバイアスをもたらす可能性があることを示唆しています。保守的なゼロ埋めの方が、将来の市場変動に対して堅牢であることが証明されました。したがって、最終提出には **Constant (0) 戦略** を採用しました。
