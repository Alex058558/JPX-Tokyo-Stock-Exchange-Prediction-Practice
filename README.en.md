
# JPX Tokyo Stock Exchange Prediction

[![繁體中文](https://img.shields.io/badge/lang-繁體中文-blue.svg)](README.md)
[![English](https://img.shields.io/badge/lang-English-red.svg)](README.en.md)
[![日本語](https://img.shields.io/badge/lang-日本語-ff69b4.svg)](README.ja.md)

## 1. Best Private Score

**Sharpe Ratio**: **0.316**
![Best Sharpe Ratio](images/Best%20Sharpe%20Ratio.png)

*(Note: Score improved from 0.305 to 0.316 by increasing LightGBM num_boost_round from 200 to 300)*
*(Sharpe ratio is a measure of "how much excess return is obtained for every 1 unit of risk assumed".)*

---
## 2. Data Preprocessing

We used the competition-provided stock price data (`stock_prices.csv`), containing daily data (Open, High, Low, Close, Volume) for approximately 2,000 stocks from 2017 to 2021.

**Preprocessing Steps**:
1. Convert dates to datetime format
	```python
	train_prices["Date"] = pd.to_datetime(train_prices["Date"])
	```
2. Sort by Stock Code and Date to ensure time series correctness
	```python
	train_prices = train_prices.sort_values(["SecuritiesCode", "Date"]).reset_index(drop=True)
	```
3. Handle missing values and outliers (convert infinite values to 0)
	```python
	features = features.replace([np.inf, -np.inf], 0)
	features = features.fillna(0)
	```

---
## 3. Feature Engineering

This competition is a **cross-sectional ranking** problem. The goal is to rank approximately 2,000 stocks daily based on model predictions to select the best performing ones, rather than precisely predicting individual stock returns. Therefore, our feature engineering design principles are:

1. Focus on short-term price behavior (momentum and mean reversion)
2. Use relative and proportional features to reduce scale differences and common market factors
3. Use only historically available information to avoid look-ahead bias
4. Control the number of features to avoid overfitting on noisy daily data

Based on these principles, we expanded the original **OHLCV (Open, High, Low, Close, Volume)** into **24 features**, categorized into five groups.

---
### 3.1 Reversal Factors

**Design Motivation**
In short-term (daily) financial data, prices often overreact due to market sentiment or liquidity factors, followed by mean reversion. Specifically, after a significant drop, the probability of a rebound the next day often increases, making reversal factors a core signal for this project.

**Features Used**

- intraday_return = (Close - Open) / Open
- reversal_signal = - intraday_return
- reversal_signal_sq = (reversal_signal)^2

Here, `reversal_signal` directly reflects the intraday decline, while the squared term captures non-linear effects, allowing the model to distinguish between "minor corrections" and "extreme deviations".

**Contribution to Ranking**

Reversal factors effectively push "potential rebound targets" higher in the daily ranking, helping to improve overall strategy stability and the Sharpe Ratio.

---

### 3.2 Market Structure & Liquidity

**Design Motivation**

Relying solely on price changes can be susceptible to noise. We added market structure features to describe the "quality" and "tradability" of price movements, assisting the model in judging signal reliability.

**Features Used**

- volatility = (High - Low) / Close
- amplitude = (High - Low) / Open
- volume_log = log(1 + Volume)
- price_position = (Close - Low) / (High - Low)

Log volume reduces scale differences across stocks of different market caps; `price_position` depicts the closing price's position within the intraday range, reflecting structural information on buying and selling pressure.

**Contribution to Ranking**

These features distinguish stocks with "same return but different market states", preventing the model from favoring high-noise or low-liquidity stocks.

---

### 3.3 Multi-horizon Momentum

**Design Motivation**

Single-horizon return signals are often unstable. We incorporated short-term and medium-term historical information to let the model judge if a trend is sustainable, complementing reversal factors.

**Features Used**

- Multi-period returns: return_2d, return_3d, return_5d, return_10d, return_20d
- Moving Average Deviation: close_ma5_ratio, close_ma10_ratio, close_ma20_ratio
- Volatility Moving Average: volatility_ma5, volatility_ma10, volatility_ma20

Returns and MA deviations reflect if prices are trending or overbought/oversold, while volatility MAs describe if the market environment is high-risk or stable.

**Contribution to Ranking**

Multi-horizon design allows the model to consider both "short-term rebound opportunities" and "medium-term trend continuity" during ranking.

---

### 3.4 Relative Strength

**Design Motivation**

In daily data, overall market movements often dominate most stock performances. Using absolute returns might lead the model to learn market direction rather than individual stock differences. We introduced market-relative features to de-marketize the data.

**Features Used**

- relative_return = intraday_return − market_average_return
- relative_volatility = volatility − market_average_volatility
- relative_volume = volume_log − market_average_volume

Market average is approximated by the cross-sectional average of all stocks on that day.

**Contribution to Ranking**

Relative strength features allow the model to focus on "who performed better on the same day", aligning better with the competition's ranking objective.

---

### 3.5 Interaction Features

**Design Motivation**

The reliability of a single signal may vary across market environments. We added a few financially intuitive interaction features to let the model learn "context dependency".

**Features Used**

- reversal_x_vol = reversal_signal × volatility
- reversal_x_volume = reversal_signal × volume_log
- momentum_x_vol = return_2d × volatility

These features capture whether reversal or momentum signals are more predictive under high-volatility or high-volume scenarios.

---

### 3.6 Feature Count Control and Overfitting

The final feature count was controlled at **24**, primarily considering:

- High noise in daily data makes overfitting likely with too many features
- Selection of interpretable features with clear financial meaning
- Leveraging LightGBM's tree model characteristics to effectively use non-linear splits

---

## 4. Model Architecture

We adopted a hybrid strategy of **LightGBM + Mean Reversion Rule**:

### 4.1 Model Selection History

We went through three experimental phases:

| Phase | Model Combination                                         | Sharpe Ratio (Public LB) |
|-------|-----------------------------------------------------------|--------------------------|
| 1     | Pure MLP                                                  | -0.055                   |
| 2     | MLP + Mean Reversion                                      | 0.28                     |
| 3     | LightGBM + Mean Reversion (Round=200, Baseline)           | 0.305                    |
| 4     | LightGBM + Mean Reversion (Round=300, Strategy: Median)   | 0.298                    |
| 5     | LightGBM + Mean Reversion (Round=300, Strategy: Constant) | **0.316**                |

Analysis revealed: Mean Reversion rule effectively stabilizes model performance. During LightGBM optimization, we found that increasing training rounds (Round=300) improved scores, but improper imputation strategies (like Median) caused score regression due to overfitting (0.298). We confirmed **LightGBM (Round=300) with Constant Imputation** as the best combination (0.316).

- **Input**: 24 features
- **Output**: Predict next day's stock return
- **Training Data**: Using the most recent 120 trading days (approx. 6 months)
- **Parameters**:
	- learning_rate = 0.05
	- num_leaves = 31
	- num_boost_round = 300
	- early_stopping_rounds = 50
	- feature_fraction = 0.8
	- bagging_fraction = 0.8

#### 4.1.1 Pure MLP Architecture Details (Supplementary)
In early experiments, we tried a HybridMLP architecture:
- **Architecture**: 3 Fully Connected Layers
  - Layer 1: Input $\rightarrow$ Dense(64) $\rightarrow$ ReLU $\rightarrow$ Dropout(0.2)
  - Layer 2: Dense(64) $\rightarrow$ Dense(32) $\rightarrow$ ReLU $\rightarrow$ Dropout(0.1)
  - Output: Dense(32) $\rightarrow$ Dense(1)
- **Loss Function**: MSELoss
- **Optimizer**: Adam (lr=0.001)
- **Training Config**: Batch Size 2048, Epochs 15 (Early Stopping patience=5)
- **Features**: ~10 core features (Open, High, Low, Close, Volume, Return, Neg_Return, Volatility, Volume_log, Price_Position)

However, this model performed poorly on the validation set (Sharpe Ratio -0.055). We speculate high daily noise caused the deep network to overfit, and the limited feature set restricted model expressiveness.

### 4.2 Mean Reversion Rule

Core Formula: `Score = -(Close - Open) / Open`

Logic: The more a stock falls today, the higher the probability of a rebound tomorrow (short-term reversal effect).

### 4.3 Hybrid Strategy
Final Prediction = **60% × LightGBM Prediction** + **40% × Mean Reversion Prediction**

This design combines the adaptability of machine learning with the stability of rule-based strategies.

---

## 5. Hyperparameter Tuning & Hybrid Strategy Analysis

### 5.1 LightGBM Hyperparameter Tuning

After confirming LightGBM's suitability for tabular financial features, we experimented with key hyperparameters:

- `learning_rate`
- `num_leaves`
- `num_boost_round`
- `early_stopping_rounds`
- `feature_fraction`
- `bagging_fraction`

Experiments used a **Time Series Split Train/Validation setup**, training only on past data and validating on recent data to avoid look-ahead bias. Evaluation metric was **Validation Sharpe Ratio**, not regression error (RMSE), to align with competition scoring.

![Hyperparameter Tuning](images/Experimental%20hyperparameter%20tuning.png)

We automated **testing of multiple hyperparameter sets via loops**. Each set was trained independently with early stopping. We recorded the Sharpe Ratio on the validation set for each and selected the best performing set.

![Tuning Result](images/Automated%20testing%20of%20multiple%20sets%20of%20hyperparameters.png)

Results showed hyperparameter tuning improved validation Sharpe Ratio. However, final Kaggle Private Leaderboard performance (max ~0.298) remained slightly lower than the best fixed-parameter baseline (0.305).

![Result Comparison](images/Experimental%20hyperparameter%20tuning%20result.png)

**Supplementary Observation: Overfitting Risk with num_boost_round (Sensitivity Analysis)**

We observed an important phenomenon: Although Early Stopping was used, relaxing the `num_boost_round` limit from 300 to 1000 caused the Kaggle Public LB score to drop from **0.316 to 0.288**.

![Overfitting Analysis](images/Overfitting%20Analysis.png)

This demonstrates the risk of **Overfitting to Validation Set**. In highly non-stationary financial markets, over-optimizing for specific historical segments (Validation Period) often captures noise that doesn't persist into the future (Test Set).

Therefore, we decided to limit `num_boost_round = 300` as a form of **Regularization**, forcing the model to learn only the most significant general features, achieving better generalization.

---

### 5.2 Hybrid Strategy Weight Analysis

We also systematically tested the **weight ratio between Machine Learning and Mean Reversion**. We fixed model parameters and varied weights, evaluating Sharpe Ratio on the validation set.

![Mixing Ratio](images/Mixing%20ratio%20by%20weight.png)

Experiments showed that while certain weights performed better on validation, they didn't consistently reproduce results on the hidden test set, indicating sensitivity to time periods and market states.

---

### 5.3 Missing Data Imputation Experiment

We further tested different missing value imputation strategies. Using the final hybrid model as a baseline, we tested:

1. **Constant (0)**: Fill all NaNs with 0 (Baseline)
2. **Mean**: Fill with feature mean
3. **Median**: Fill with feature median
4. **Forward Fill (ffill)**: Propagate last valid observation (Grouped by SecuritiesCode)

**Experiment Results (Validation IC Score / Sharpe Proxy)**:

![Validation Score (IC) Result](images/Validation%20Score%20(IC)%20Result.png)

| Imputation Strategy | Validation Score (IC) | Note                   |
|---------------------|-----------------------|------------------------|
| Constant (0)        | -0.004467             | Baseline (Original)    |
| Mean                | -0.003433             |                        |
| Median              | **-0.003310**         | Best on Validation Set |
| Forward Fill        | -0.003801             |                        |

**Kaggle Public Leaderboard Verification**:

Although Median Strategy performed better locally (IC -0.0033 vs -0.0044), Public LB testing showed:

![Kaggle Public LB Comparison](images/Kaggle%20Public%20Leaderboard%20Score.png)

- **Constant (0)**: Public LB **0.316**
- **Median**: Public LB 0.298

**Conclusion**:

Experiments show that while **Median Imputation** worked better on Validation Set, **Constant (0) Imputation** demonstrated better generalization (0.316 vs 0.298) on the Public LB.

This suggests that in high-noise daily trading data with outliers, statistical imputation (Mean/Median) might introduce overfitting or bias. Conservative zero-filling proved more robust against future market volatility. Thus, we retained **Constant (0) Strategy** for the final submission.
