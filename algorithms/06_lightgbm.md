# LightGBM

- 類型：監督式梯度提升
- 套件需求：`lightgbm`（另需 pandas / numpy / scikit-learn 做前處理與評估）

> 共通前處理（本專案）：去重後時間順序 80/20 切分；特徵 V1–V28 + `log1p(Amount)` + HourOfDay `sin/cos`（31 維）；原始 `Time` 不直接入模避免外推。

## 原理
以 leaf-wise 生長的梯度提升決策樹，逐棵修正前一棵的殘差；直方圖加速訓練。

## 適用情境
有標籤、追求最高 PR-AUC 與速度時（本專案首選候選）。

## 優點
快、準、記憶體省；速度快。

## 缺點／注意事項
小資料易過擬合；機率需校準；參數需調。

## 程式碼（完整可執行片段）
```python
import lightgbm as lgb
model = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31,
                           random_state=42, n_jobs=-1, verbose=-1)
model.fit(X_train, y_train)
score = model.predict_proba(X_test)[:, 1]
```

## 評估
以 PR-AUC 為主指標（詐欺率約 0.17%）；F1/Precision/Recall 門檻採 top-k（k = 測試筆數 × 訓練詐欺率）。實測數字見 `benchmark_results_20261222.md`。

> 實測註記（20261222）：本環境 LightGBM 4.7.0 使用 scale_pos_weight（即使溫和的 sqrt≈24）會使 PR-AUC 由 0.79 崩落至 0.21，故最終採**不加權**。
