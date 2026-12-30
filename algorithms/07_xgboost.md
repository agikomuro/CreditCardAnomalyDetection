# XGBoost

- 類型：監督式梯度提升
- 套件需求：`xgboost`（另需 pandas / numpy / scikit-learn 做前處理與評估）

> 共通前處理（本專案）：去重後時間順序 80/20 切分；特徵 V1–V28 + `log1p(Amount)` + HourOfDay `sin/cos`（31 維）；原始 `Time` 不直接入模避免外推。

## 原理
正則化梯度提升樹，level-wise 生長，hist 方法加速；支援 scale_pos_weight 處理不平衡。

## 適用情境
有標籤、需要穩定強效能與特徵重要性時。

## 優點
效能穩定、生態成熟、可解釋工具多。

## 缺點／注意事項
比 LightGBM 慢；參數多。

## 程式碼（完整可執行片段）
```python
import xgboost as xgb
spw = ((y_train == 0).sum() / (y_train == 1).sum()) ** 0.5
model = xgb.XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=6,
                          subsample=0.9, colsample_bytree=0.9,
                          scale_pos_weight=spw, tree_method="hist",
                          eval_metric="aucpr", random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
score = model.predict_proba(X_test)[:, 1]
```

## 評估
以 PR-AUC 為主指標（詐欺率約 0.17%）；F1/Precision/Recall 門檻採 top-k（k = 測試筆數 × 訓練詐欺率）。實測數字見 `benchmark_results_20261222.md`。
