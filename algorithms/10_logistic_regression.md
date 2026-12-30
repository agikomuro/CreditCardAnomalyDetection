# Logistic Regression（邏輯迴歸）

- 類型：監督式線性
- 套件需求：`scikit-learn`（另需 pandas / numpy / scikit-learn 做前處理與評估）

> 共通前處理（本專案）：去重後時間順序 80/20 切分；特徵 V1–V28 + `log1p(Amount)` + HourOfDay `sin/cos`（31 維）；原始 `Time` 不直接入模避免外推。

## 原理
以線性組合經 sigmoid 映射為詐欺機率，L2 正則化；class_weight 處理不平衡。

## 適用情境
需要可解釋、快速、可稽核的基線時。

## 優點
可解釋、快、機率校準佳。

## 缺點／注意事項
無法捕捉非線性交互；需標準化。

## 程式碼（完整可執行片段）
```python
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(class_weight="balanced", max_iter=1000, C=1.0)
model.fit(X_train_scaled, y_train)
score = model.predict_proba(X_test_scaled)[:, 1]
```

## 評估
以 PR-AUC 為主指標（詐欺率約 0.17%）；F1/Precision/Recall 門檻採 top-k（k = 測試筆數 × 訓練詐欺率）。實測數字見 `benchmark_results_20261222.md`。
