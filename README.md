
# JPX Tokyo Stock Exchange Prediction

[![繁體中文](https://img.shields.io/badge/lang-繁體中文-blue.svg)](README.md)
[![English](https://img.shields.io/badge/lang-English-red.svg)](README.en.md)
[![日本語](https://img.shields.io/badge/lang-日本語-ff69b4.svg)](README.ja.md)

## 1. Best Private Score

**Sharpe Ratio**: **0.316**
![Best Sharpe Ratio](images/Best%20Sharpe%20Ratio.png)

*(註：透過將 LightGBM 的 num_boost_round 從 200 提升至 300，分數由 0.305 提升至 0.316)*
*(Sharpe ratio 是在衡量「每承擔 1 單位風險，平均能拿到多少超額報酬」的指標。)*

---
## 2. 資料前處理

我們使用競賽提供的股價資料 (`stock_prices.csv`)，包含 2017-2021 年間約 2,000 支股票的日線數據（開盤、收盤、最高、最低價與成交量）。

**前處理步驟**：
1. 將日期轉換為 datetime 格式
	```python
	train_prices["Date"] = pd.to_datetime(train_prices["Date"])
	```
2. 依股票代碼與日期排序，確保時間序列正確性
	```python
	train_prices = train_prices.sort_values(["SecuritiesCode", "Date"]).reset_index(drop=True)
	```
3. 處理遺失值與極端值（無限值轉為 0）
	```python
	features = features.replace([np.inf, -np.inf], 0)
	features = features.fillna(0)
	```

---
## 3. 特徵工程（Feature Engineering）

本競賽為 **橫斷面股票排序（cross-sectional ranking）** 問題，目標是在每日約 2,000 檔股票中，依據模型輸出排序選出表現最佳的標的，而非精確預測單一股票的報酬數值。因此，本專案的特徵工程設計原則如下：

1. 聚焦短期價格行為（momentum 與 mean reversion）  
2. 使用相對與比例型特徵，降低尺度差異與市場共同因子影響   
3. 僅使用歷史可得資訊，避免未來資訊洩漏    
4. 控制特徵數量，避免在日頻高噪音資料下過度擬合
    

在此原則下，我們將原始 **OHLCV（Open, High, Low, Close, Volume）** 擴充為 **24 個特徵**，並依性質分為五大類。

---
### 3.1 反轉因子（Reversal Factors）

**設計動機**
在短期（日頻）金融資料中，價格常因市場情緒或流動性因素產生過度反應（overreaction），隨後出現均值回歸（mean reversion）。特別是在股票大幅下跌後，隔日反彈的機率往往提高，因此反轉因子是本專案的核心訊號來源。

**使用特徵**

- intraday_return = (Close - Open) / Open   
- reversal_signal = - intraday_return    
- reversal_signal_sq = (reversal_signal)^2
    

其中，reversal_signal 直接反映日內下跌幅度，平方項則用以捕捉非線性效果，使模型能區分「小幅修正」與「極端偏離」的情況。

**對 ranking 的幫助**

反轉因子能有效將「潛在反彈標的」在當日排序中提前，有助於提升整體策略的穩定性與 Sharpe Ratio。

---

### 3.2 市場結構與流動性特徵（Market Structure & Liquidity）**
  
**設計動機**

僅依賴價格變化容易受到雜訊影響，因此我們加入市場結構相關特徵，以描述價格變動的「品質」與「可交易性」，輔助模型判斷訊號的可靠程度。

**使用特徵**

- volatility = (High - Low) / Close  
- amplitude = (High - Low) / Open   
- volume_log = log(1 + Volume)    
- price_position = (Close - Low) / (High - Low)
    

其中，成交量取對數可降低不同市值股票間的尺度差異；price_position 則刻畫收盤價在日內區間的位置，用以反映買賣力道的結構性資訊。

**對 ranking 的幫助**

這類特徵可區分「同樣報酬、但市場狀態不同」的股票，避免模型過度偏好高噪音或低流動性標的。

---

### 3.3 多時間尺度動能特徵（Multi-horizon Momentum）

**設計動機**

單一時間尺度的報酬訊號通常不穩定，因此我們同時納入短期與中期的歷史資訊，使模型能判斷趨勢是否具持續性，並與反轉因子形成互補。

**使用特徵**

- 多期報酬：return_2d, return_3d, return_5d, return_10d, return_20d  
- 均線乖離：close_ma5_ratio, close_ma10_ratio, close_ma20_ratio   
- 波動率移動平均：volatility_ma5, volatility_ma10, volatility_ma20
    

報酬與均線乖離可反映價格是否處於趨勢或超漲／超跌狀態，而波動率的移動平均則用以描述市場環境是否進入高風險或平穩階段。

**對 ranking 的幫助**

多尺度設計讓模型在排序時能同時考慮「短期反彈機會」與「中期趨勢延續性」。

---

### 3.4 相對強度特徵（Relative Strength）

**設計動機**

在日頻資料中，整體市場漲跌往往主導多數股票表現。若直接使用絕對報酬，模型容易學到市場方向而非個股差異。因此我們引入相對於市場的特徵，進行去市場化處理。

**使用特徵**

- relative_return = intraday_return − market_average_return   
- relative_volatility = volatility − market_average_volatility   
- relative_volume = volume_log − market_average_volume
    

其中市場平均以當日全體股票的橫斷面平均近似。

**對 ranking 的幫助**

相對強度特徵能讓模型專注於「同一天內誰表現得比較好」，更符合競賽的排序目標。

---

### 3.5 交互特徵（Interaction Features）
  
**設計動機**

單一訊號在不同市場環境下的可靠度可能不同，因此我們加入少量具金融直覺的交互特徵，讓模型學習「情境依賴性」。

**使用特徵**

- reversal_x_vol = reversal_signal × volatility
- reversal_x_volume = reversal_signal × volume_log
- momentum_x_vol = return_2d × volatility
    

這些特徵用以捕捉反轉或動能訊號在高波動或高成交量情境下是否更具預測力。

---

### 3.6 特徵數量控制與過擬合考量

最終特徵數控制在 **24 個**，主要考量為：

- 日頻資料雜訊高，特徵過多容易過擬合
- 選擇具明確金融意涵、可解釋的特徵
- 搭配 LightGBM 的樹模型特性，使模型能有效利用非線性分裂

---

## 4. 模型架構

我們採用 **LightGBM + Mean Reversion 規則** 的混合策略：

### 4.1 模型選擇歷程

我們經歷了三個實驗階段：

| 階段 | 模型組合                                                  | Sharpe Ratio (Public LB) |
|------|-----------------------------------------------------------|--------------------------|
| 1    | 純 MLP                                                    | -0.055                   |
| 2    | MLP + Mean Reversion                                      | 0.28                     |
| 3    | LightGBM + Mean Reversion (Round=200, Baseline)           | 0.305                    |
| 4    | LightGBM + Mean Reversion (Round=300, Strategy: Median)   | 0.298                    |
| 5    | LightGBM + Mean Reversion (Round=300, Strategy: Constant) | **0.316**                |


分析發現：Mean Reversion 規則能有效穩定模型表現。而在 LightGBM 的優化過程中，我們發現雖然增加訓練輪數 (Round=300) 能提升分數，但若配合不當的填補策略 (如 Median) 則會因過擬合導致分數倒退 (0.298)。最終確認 LightGBM (Round=300) 搭配 Constant 填補 為最佳組合 (0.316)。

- **輸入**：24 個特徵
- **輸出**：預測個股次日報酬
- **訓練資料**：使用最近 120 個交易日（約半年）數據
- **參數**：
	- learning_rate = 0.05 
	- num_leaves = 31 
	- num_boost_round = 300 
	- early_stopping_rounds = 50 
	- feature_fraction = 0.8 
	- bagging_fraction = 0.8
	
#### 4.1.1 純 MLP 模型架構細節 (Supplementary)
在早期的實驗中，我們嘗試了 HybridMLP 架構，具體設定如下：
- **架構**：3層全連接層 (Fully Connected Layers)
  - Layer 1: Input $\rightarrow$ Dense(64) $\rightarrow$ ReLU $\rightarrow$ Dropout(0.2)
  - Layer 2: Dense(64) $\rightarrow$ Dense(32) $\rightarrow$ ReLU $\rightarrow$ Dropout(0.1)
  - Output: Dense(32) $\rightarrow$ Dense(1)
- **損失函數**：MSELoss
- **優化器**：Adam (lr=0.001)
- **訓練設定**：Batch Size 2048, Epochs 15 (Early Stopping patience=5)
- **特徵輸入**：約 10 個核心特徵 (Open, High, Low, Close, Volume, Return, Neg_Return, Volatility, Volume_log, Price_Position)

然而，該模型在 validation set 上的表現不佳 (Sharpe Ratio -0.055)，推測原因為日頻資料雜訊過大，深度神經網路容易過擬合，且特徵數量較少限制了模型的表達能力。

- **輸入**：24 個特徵
- **輸出**：預測個股次日報酬
- **訓練資料**：使用最近 120 個交易日（約半年）數據
- **參數**：
	- learning_rate = 0.05 
	- num_leaves = 31 
	- num_boost_round = 200 
	- early_stopping_rounds = 50 
	- feature_fraction = 0.8 
	- bagging_fraction = 0.8

### 4.2 Mean Reversion 規則

核心公式：`Score = -(Close - Open) / Open`

邏輯：今天跌越多，明天反彈機率越高（短期反轉效應）

### 4.3 混合策略
最終預測 = **60% × LightGBM 預測** + **40% × Mean Reversion 預測**

此設計結合機器學習的適應能力與規則策略的穩定性。

---

## 5. Hyperparameter Tuning 與混合策略分析

### 5.1 LightGBM 超參數調整

在確認 LightGBM 適合處理本競賽的表格型金融特徵後，我們針對其關鍵超參數進行實驗性調整，包含：

- `learning_rate`
- `num_leaves`
- `num_boost_round`
- `early_stopping_rounds`
- `feature_fraction`
- `bagging_fraction`
    

實驗採用 **時間序列切分的 Train / Validation 設定**，僅使用過去資料訓練模型，並以較近期資料作為 validation，以避免未來資料洩漏（look-ahead bias）。模型選擇指標並非傳統回歸誤差（如 RMSE），而是直接以 **Validation Sharpe Ratio** 作為評估標準，以貼近競賽的實際評分方式。

![Hyperparameter Tuning](images/Experimental%20hyperparameter%20tuning.png)

在程式實作上，我們透過 **迴圈方式自動測試多組超參數組合**，每一組參數皆獨立訓練 LightGBM 模型，並搭配 early stopping 機制避免過度擬合。模型訓練完成後，於 validation set 上計算策略的 Sharpe Ratio，並記錄各組參數對應的表現，最終選擇 validation Sharpe 最高者作為 tuned model。

![Tuning Result](images/Automated%20testing%20of%20multiple%20sets%20of%20hyperparameters.png)

實驗結果顯示，經過超參數調整後，模型在 validation set 上的 Sharpe Ratio 有所提升，但在 Kaggle Private Leaderboard 上的最終表現（最高約 0.298）仍略低於原始固定參數的最佳 baseline（0.305）。

![Result Comparison](images/Experimental%20hyperparameter%20tuning%20result.png)

**補充觀察：關於 num_boost_round 的過擬合風險 (Sensitivity Analysis)**

實驗觀察到一個重要的現象：雖然我們使用了 Early Stopping 機制來防止過擬合，但當我们将 `num_boost_round` 上限從 300 進一步放寬至 1000 時，Kaggle Public LB 分數反而由 **0.316 下滑至 0.288**。

![Overfitting Analysis](images/Overfitting%20Analysis.png)

這顯示了 **對驗證集過擬合 (Overfitting to Validation Set)** 的風險。在高度非平穩 (Non-stationary) 的金融市場中，若允許模型過度鑽研 Validation Period (特定歷史區間) 的細微規律，這些規律往往無法延續至未來 (Test Set)，反而成為預測噪音。

因此，本專案最終決定限制 `num_boost_round = 300` 作為一種**正則化 (Regularization)** 手段，強迫模型僅學習最顯著的通用特徵，從而在實際應用上取得了最佳的泛化能力。

---

### 5.2 混合策略權重分析

除模型本身的超參數外，我們亦進一步針對 **Machine Learning 與 Mean Reversion 的混合權重比例** 進行系統性測試。實驗中固定模型參數，改變兩者的權重配置，並於 validation set 上評估對應的 Sharpe Ratio。

![Mixing Ratio](images/Mixing%20ratio%20by%20weight.png)

在程式中，我們同樣透過自動化方式掃描不同權重組合，計算每組權重下的 validation Sharpe，並選擇表現最佳的權重比例應用於最終預測。然而，實驗結果顯示，部分權重雖在 validation set 上表現較佳，但在 hidden test 上未必能穩定重現，顯示混合策略對時間區段與市場狀態具有一定敏感性。

---

### 5.3 缺失值填補策略實驗 (Missing Data Imputation)

我們進一步測試了不同的缺失值填補方式對模型效能的影響。我們以最終的混合模型為基準，測試了以下四種策略：

1. **Constant (0)**: 將所有缺失值填補為 0 (Baseline)
2. **Mean**: 使用該特徵的平均值填補
3. **Median**: 使用該特徵的中位數填補
4. **Forward Fill (ffill)**: 依據時間序列特性，使用前一日的數值填補 (Group by SecuritiesCode)

**實驗結果 (Validation IC Score / Sharpe Proxy)**：

![Validation Score (IC) Result](images/Validation%20Score%20(IC)%20Result.png)

| Imputation Strategy | Validation Score (IC) | 備註                    |
|---------------------|-----------------------|-------------------------|
| Constant (0)        | -0.004467             | Baseline (原始策略)     |
| Mean                | -0.003433             |                         |
| Median              | **-0.003310**         | Valiations Set 表現最佳 |
| Forward Fill        | -0.003801             |                         |

**Kaggle Public Leaderboard 驗證**：

雖然 Median 策略在本地 Validation Set 上表現較佳 (IC -0.0033 vs -0.0044)，但我們進一步將兩種策略提交至 Kaggle 進行 Public Leaderboard 測試，結果如下：

![Kaggle Public LB Comparison](images/Kaggle%20Public%20Leaderboard%20Score.png)

- **Constant (0)**: Public LB **0.316**
- **Median**: Public LB 0.298

**結論分析**：

實驗顯示，雖然 **Median (中位數填補)** 策略在 Validation Set 上表現較佳，但在實際 Public Leaderboard 上，**Constant (補零)** 策略反而展現了更佳的泛化能力 (0.316 vs 0.298)。

這顯示在雜訊極高且包含極端值的日頻交易資料中，統計填補（如 Mean/Median）可能引入了過度擬合 (Overfitting) 或偏差，而保守的零值填補更能穩健地應對未來市場的劇烈變動。因此，最終模型決定**保留 Constant (0) 策略**作為提交版本。
