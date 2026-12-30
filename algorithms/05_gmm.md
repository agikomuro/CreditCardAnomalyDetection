# Gaussian Mixture Model（GMM）

- 類型：無監督
- 套件需求：`scikit-learn`（另需 pandas / numpy / scikit-learn 做前處理與評估）

> 共通前處理（本專案）：去重後時間順序 80/20 切分；特徵 V1–V28 + `log1p(Amount)` + HourOfDay `sin/cos`（31 維）；原始 `Time` 不直接入模避免外推。

## 原理
以多個高斯成分擬合正常資料分布，低概似（log-likelihood）者為異常。

## 適用情境
正常行為可分成數個模式（客群/通路）時。

## 優點
機率模型、可解釋成分；推論快。

## 缺點／注意事項
高維需 diag/tied 共變異；成分數需挑選；對極端值敏感。

## 程式碼（完整可執行片段）
```python
from sklearn.mixture import GaussianMixture
model = GaussianMixture(n_components=4, covariance_type="diag",
                        random_state=42, max_iter=200)
model.fit(X_normal_sample_scaled)                # 抽樣 50,000 筆
score = -model.score_samples(X_test_scaled)      # 負 log 概似
```

## 評估
以 PR-AUC 為主指標（詐欺率約 0.17%）；F1/Precision/Recall 門檻採 top-k（k = 測試筆數 × 訓練詐欺率）。實測數字見 `benchmark_results_20261222.md`。
