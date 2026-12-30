# One-Class SVM

- 類型：無監督
- 套件需求：`scikit-learn`（另需 pandas / numpy / scikit-learn 做前處理與評估）

> 共通前處理（本專案）：去重後時間順序 80/20 切分；特徵 V1–V28 + `log1p(Amount)` + HourOfDay `sin/cos`（31 維）；原始 `Time` 不直接入模避免外推。

## 原理
以 RBF 核將正常資料映射至高維空間，找包覆多數正常點的最小超球面，界外為異常。

## 適用情境
正常樣本充足、邊界非線性時。

## 優點
邊界建模能力強、小樣本可運作。

## 缺點／注意事項
訓練慢、需抽樣；nu/gamma 敏感；分數未校準。

## 程式碼（完整可執行片段）
```python
from sklearn.svm import OneClassSVM
model = OneClassSVM(kernel="rbf", gamma="scale", nu=0.01)
model.fit(X_normal_sample_scaled)                # 抽樣 20,000 筆
score = -model.decision_function(X_test_scaled)
```

## 評估
以 PR-AUC 為主指標（詐欺率約 0.17%）；F1/Precision/Recall 門檻採 top-k（k = 測試筆數 × 訓練詐欺率）。實測數字見 `benchmark_results_20261222.md`。
