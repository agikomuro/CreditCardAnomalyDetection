# Isolation Forest（孤立森林）

- 類型：無監督
- 套件需求：`scikit-learn`（另需 pandas / numpy / scikit-learn 做前處理與評估）

> 共通前處理（本專案）：去重後時間順序 80/20 切分；特徵 V1–V28 + `log1p(Amount)` + HourOfDay `sin/cos`（31 維）；原始 `Time` 不直接入模避免外推。

## 原理
隨機切分特徵空間，異常點通常只需較少次切分就被孤立；以平均路徑長度換算異常分數。

## 適用情境
無標籤、資料量大、需快速基線時。

## 優點
快、可擴展、不需標籤、對高維友善。

## 缺點／注意事項
對局部密度型異常較弱；contamination 需估計；分數未校準。

## 程式碼（完整可執行片段）
```python
from sklearn.ensemble import IsolationForest
model = IsolationForest(n_estimators=300, contamination=train_fraud_rate,
                        random_state=42, n_jobs=-1)
model.fit(X_train_scaled[y_train == 0])          # 僅正常樣本
score = -model.decision_function(X_test_scaled)  # 越大越異常
```

## 評估
以 PR-AUC 為主指標（詐欺率約 0.17%）；F1/Precision/Recall 門檻採 top-k（k = 測試筆數 × 訓練詐欺率）。實測數字見 `benchmark_results_20261222.md`。
