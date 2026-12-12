# 結果（第一版，合成資料訓練）

日期：2026-12-12

## 模型

- 架構：YOLO11n-pose，1 個類別 `thermometer_0_100c`，4 個關鍵點
- 訓練：合成錶盤，輸入 320×320，40 epochs，CPU（約 4 小時）
- 權重：`runs/pose/gauge/weights/best.pt`（不進 git，要自己保存或重新訓練）

## 合成驗證集（`datasets/gauge`, val）

指令：`python scripts/evaluate.py --model runs/pose/gauge/weights/best.pt --data datasets/gauge --split val`

| 指標 | 數值 | 標準 | 結果 |
|---|---|---|---|
| 讀數誤差中位數 | 1.19 °C | ≤ 2.0 °C（2% 滿刻度） | 通過 |
| 讀數誤差 P90 | 2.47 °C | – | – |
| 最大誤差 | 4.67 °C | – | – |
| 漏讀率（單錶圖） | 0% | ≤ 5% | 通過 |
| 0 支 / 2 支錶的數量正確率 | 100% | – | – |

樣本數：230 張單錶圖。

## 參考照片

`tests/assets/reference_thermometer.png`（使用者提供，指針約在 30 °C）

- 模型讀數：**27.7 °C**，信心度 0.95
- 通過範圍：27–33 °C → 通過，但落在範圍下緣附近

4 個關鍵點目視檢查位置都正確。讀數偏低約 2 °C，主要來自尖端點落在指針延長線稍外側。這是唯一一張真實照片，不能代表真實照片上的準確度。

## Core ML 解碼一致性

`pytest -m slow tests/test_coreml_meta.py`：把模型原始輸出（Core ML 會回傳的同一種張量）用 `readings_from_raw` 解碼，和 Ultralytics 自己的推論結果比對，框差在 1 px 內、讀數差在 0.01 內 → 通過。

## 未驗證

- Core ML 轉換與 Core ML 推論（要在 Mac 上跑 `export_coreml.py` 和 `verify_coreml.py`）
- Swift 套件（要在 Mac 上跑 `swift test`）
- iPhone 上每幀速度（目標 < 30 ms）。參考值：這台 PC 的 CPU 用 PyTorch 跑 320 輸入約 30 ms/張，和 iPhone 的 Neural Engine 沒有可比性。
- 真實照片上的準確度：需要收集並標註真實照片，見 `docs/LABELING.md`。
