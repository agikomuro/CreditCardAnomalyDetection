# Autoencoder（自編碼器）

- 類型：無監督（深度學習）
- 套件需求：`torch（CPU）或 scikit-learn MLPRegressor`（另需 pandas / numpy / scikit-learn 做前處理與評估）

> 共通前處理（本專案）：去重後時間順序 80/20 切分；特徵 V1–V28 + `log1p(Amount)` + HourOfDay `sin/cos`（31 維）；原始 `Time` 不直接入模避免外推。

## 原理
以瓶頸層壓縮再重建輸入；僅用正常樣本訓練，異常交易重建誤差（MSE）較高。

## 適用情境
特徵關係複雜、想學非線性流形時。

## 優點
表徵學習強、可擴展至序列/圖資料。

## 缺點／注意事項
需調架構與 epoch；訓練較慢；可解釋性低。

## 程式碼（完整可執行片段）
```python
import torch, torch.nn as nn
net = nn.Sequential(nn.Linear(31,16), nn.ReLU(), nn.Linear(16,8), nn.ReLU(),
                    nn.Linear(8,16), nn.ReLU(), nn.Linear(16,31))
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
X = torch.tensor(X_train_scaled[y_train == 0], dtype=torch.float32)
for epoch in range(10):
    perm = torch.randperm(len(X))
    for i in range(0, len(X), 256):
        xb = X[perm[i:i+256]]
        opt.zero_grad()
        loss = nn.MSELoss()(net(xb), xb)
        loss.backward(); opt.step()
with torch.no_grad():
    Xt = torch.tensor(X_test_scaled, dtype=torch.float32)
    score = ((net(Xt) - Xt) ** 2).mean(dim=1).numpy()  # 重建誤差
```

## 評估
以 PR-AUC 為主指標（詐欺率約 0.17%）；F1/Precision/Recall 門檻採 top-k（k = 測試筆數 × 訓練詐欺率）。實測數字見 `benchmark_results_20261222.md`。
