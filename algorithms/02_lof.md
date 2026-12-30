# Local Outlier Factor（LOF）

- 類型：無監督
- 套件需求：`scikit-learn`（另需 pandas / numpy / scikit-learn 做前處理與評估）

> 共通前處理（本專案）：去重後時間順序 80/20 切分；特徵 V1–V28 + `log1p(Amount)` + HourOfDay `sin/cos`（31 維）；原始 `Time` 不直接入模避免外推。

## 原理
比較每點與其 k 近鄰的局部密度，密度明顯低於鄰居者為異常。

## 適用情境
異常呈局部聚集、密度差異明顯時。

## 優點
能抓局部異常、概念直觀。

## 缺點／注意事項
O(n²) 成本高、大資料需抽樣；對 k 與尺度敏感。

## 程式碼（完整可執行片段）
```python
from sklearn.neighbors import LocalOutlierFactor
model = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1)
model.fit(X_normal_sample_scaled)                # 大資料抽樣 20,000 筆正常樣本
score = -model.decision_function(X_test_scaled)
```

## 評估
以 PR-AUC 為主指標（詐欺率約 0.17%）；F1/Precision/Recall 門檻採 top-k（k = 測試筆數 × 訓練詐欺率）。實測數字見 `benchmark_results_20261222.md`。
