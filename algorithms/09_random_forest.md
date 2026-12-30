# Random Forest（隨機森林）

- 類型：監督式集成
- 套件需求：`scikit-learn`（另需 pandas / numpy / scikit-learn 做前處理與評估）

> 共通前處理（本專案）：去重後時間順序 80/20 切分；特徵 V1–V28 + `log1p(Amount)` + HourOfDay `sin/cos`（31 維）；原始 `Time` 不直接入模避免外推。

## 原理
多棵決策樹以 bootstrap 樣本與隨機特徵子集訓練後投票平均，降低變異。

## 適用情境
需要穩健基線與特徵重要性時。

## 優點
穩健、少調參、抗噪。

## 缺點／注意事項
機率解析度粗；極不平衡下 PR-AUC 通常不及提升法；模型大。

## 程式碼（完整可執行片段）
```python
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(n_estimators=300,
                               class_weight="balanced_subsample",
                               random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
score = model.predict_proba(X_test)[:, 1]
```

## 評估
以 PR-AUC 為主指標（詐欺率約 0.17%）；F1/Precision/Recall 門檻採 top-k（k = 測試筆數 × 訓練詐欺率）。實測數字見 `benchmark_results_20261222.md`。
