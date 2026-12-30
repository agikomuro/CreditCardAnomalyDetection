# CatBoost

- 類型：監督式梯度提升
- 套件需求：`catboost`（另需 pandas / numpy / scikit-learn 做前處理與評估）

> 共通前處理（本專案）：去重後時間順序 80/20 切分；特徵 V1–V28 + `log1p(Amount)` + HourOfDay `sin/cos`（31 維）；原始 `Time` 不直接入模避免外推。

## 原理
對稱樹＋有序提升（ordered boosting）降低目標洩漏，內建類別特徵與不平衡權重策略。

## 適用情境
有標籤、想少調參就拿到好效果時。

## 優點
預設參數強、抗過擬合、支援 SqrtBalanced 權重。

## 缺點／注意事項
訓練較慢；模型檔案較大。

## 程式碼（完整可執行片段）
```python
from catboost import CatBoostClassifier
model = CatBoostClassifier(iterations=500, learning_rate=0.05, depth=6,
                           auto_class_weights="SqrtBalanced",
                           random_seed=42, verbose=False)
model.fit(X_train, y_train)
score = model.predict_proba(X_test)[:, 1]
```

## 評估
以 PR-AUC 為主指標（詐欺率約 0.17%）；F1/Precision/Recall 門檻採 top-k（k = 測試筆數 × 訓練詐欺率）。實測數字見 `benchmark_results_20261222.md`。
