# 指針式儀表讀數模型 + Core ML 轉換器 — 設計文件

日期：2026-12-12

## 目的與背景

用手機相機對準指針式儀表（壓力錶、溫度錶等），iOS App 即時讀出數值。
需要兩樣東西：

1. 一個 YOLO 模型，能在畫面中找到儀表並定位讀數所需的關鍵點。
2. 一個轉換器，把訓練好的模型轉成 iOS App 可直接載入的 Core ML model package（`.mlpackage`）。

## 目標儀表

使用者提供的參考圖：雙金屬溫度計，0–100 °C，白色錶面、黑色刻度（每 10 °C 標數字，中間有細刻度），
不鏽鋼錶圈。刻度從左下（0）順時針掃到右下（100），掃角約 270°，空白區在正下方。
指針為黑色細長指針，尾端有一段配重尾巴；`tip` 一律標在長的尖端，不是配重那端。

- v1 只有一個類別：`thermometer_0_100c`（`min_value=0, max_value=100, unit=°C, direction=cw`）。
  設定檔格式仍支援多型號，之後要加錶時再擴充。
- 目前沒有標註好的真實照片（實作者假設）：v1 以合成資料訓練出可運作的模型並跑通整條流程，
  合成錶盤的風格要模仿上述參考圖；同時附標註說明，讓使用者之後補真實照片再訓練。
- 參考圖本身當作一張人工檢查的測試圖：指針約指在 30 °C，讀數應落在 27–33 °C 之間。

## 目標

- 訓練 YOLO pose（關鍵點）模型：每個儀表一個框 + 4 個關鍵點。
- 由關鍵點以角度插值計算讀數。
- 轉換器輸出 `.mlpackage`，並把「儀表型號 → 量程」設定嵌入模型 metadata，App 不必另外帶設定檔。
- 附 Swift 範例：載入模型、解碼輸出、算出讀數。
- 讀數計算邏輯在 Python 與 Swift 各有一份，行為一致（同一組測試向量）。

## 非目標

- 不做 OCR 讀刻度數字；量程由設定檔提供。
- v1 不支援非線性刻度（對數、分段刻度）。設定格式預留擴充空間即可。
- 不做完整 iOS App，只提供可貼進 App 的 Swift 程式碼與用法說明。
- 不做數位顯示器（七段顯示）讀數。
- v1 不支援刻度幾乎繞滿一圈的錶（min→max 掃角 > 330°），因為兩端點太近，夾值規則會不穩。（實作者決定）

## 成功標準（實作者決定，可調）

- 讀數誤差：合成驗證集上中位數誤差 ≤ 2% 滿刻度；真實資料的目標待有資料後再定。
- 速度：iPhone 每幀 < 30 ms（需實機驗證，無裝置時列為未驗證）。
- iOS 最低版本 16，Core ML 格式 mlprogram，FP16。

## 反目標（技術上能跑但算失敗）

- 讀數在指針跨過刻度起點/終點附近時跳到錯誤的一端（角度繞圈處理錯誤）。
- Core ML 模型在 iPhone 上跑不到即時（目標：近年 iPhone 每幀 < 30 ms）。
- Python 與 Swift 算出的讀數不一致。

## 方法比較（已選 A）

| 方法 | 做法 | 取捨 |
|---|---|---|
| **A. 關鍵點 + 角度換算（已選）** | YOLO pose 偵測儀表 + 4 點，角度插值算讀數 | 模型小、標註快、轉 Core ML 單純；量程需設定、非線性刻度要擴充 |
| B. 分割 + 幾何 | 分割指針與刻度弧，再算角度 | 細指針較穩；標註昂貴、後處理與 Core ML 輸出複雜 |
| C. 偵測 + 數值回歸 | 先框儀表，第二個模型直接回歸數值 | 免幾何；每種錶需大量資料、兩個模型 |

使用者選擇 A，理由：資料成本最低、手機上可即時、轉換最單純。

## 已決定的做法

### 模型

- 框架：Ultralytics YOLO（pose 任務），預設 `yolo11n-pose.pt` 作為預訓練權重，可改用 s 版。
- 類別：每個類別 = 一種儀表型號（例如 `pressure_0_10bar`）。
- 關鍵點 `kpt_shape: [4, 3]`，順序固定：
  0. `center` — 指針轉軸中心
  1. `tip` — 指針尖端
  2. `min` — 刻度最小值位置
  3. `max` — 刻度最大值位置
- 資料增強：關閉左右翻轉（`fliplr=0`），因為翻轉會讓刻度方向反過來。

### 讀數計算

- 每個型號的設定：`min_value`、`max_value`、`unit`、`direction`（`cw` 或 `ccw`，預設 `cw`，指從最小刻度掃到最大刻度的方向）。
- 以 `center` 為原點，計算 `min`、`max`、`tip` 的角度；依 `direction` 取從 `min` 量起的掃角：
  `ratio = sweep(min→tip) / sweep(min→max)`，`value = min_value + ratio * (max_value - min_value)`。
- 角度都正規化到 [0, 360)。若 tip 落在刻度範圍外的空白區：靠近 min 的那半邊夾到 min_value，靠近 max 的那半邊夾到 max_value（避免反目標中的跳端錯誤）。
- 輸出也帶信心值：框的信心值與 4 個關鍵點可見度的最小值。

### 專案結構

```
gauge-reader/
  configs/gauges.yaml        # 型號 → 量程設定
  data/gauge.yaml            # Ultralytics 資料集設定（含 kpt_shape）
  gauge_reader/
    reading.py               # 角度 → 讀數（純函式，可測）
    infer.py                 # 載入 .pt 模型，對圖片輸出讀數
  scripts/
    train.py                 # 訓練
    export_coreml.py         # 轉換器
    make_synthetic.py        # 產生合成儀表圖，用於流程冒煙測試
  ios/GaugeReader.swift      # Swift 解碼 + 讀數計算範例
  tests/                     # reading 單元測試、共用測試向量 JSON
  docs/LABELING.md           # 標註說明
```

### 轉換器 `export_coreml.py`

- 輸入：訓練好的 `.pt`、`configs/gauges.yaml`、輸入尺寸（預設 640）、精度（預設 FP16）。
- 用 Ultralytics `model.export(format="coreml")` 產生 `.mlpackage`，再用 `coremltools` 寫入 metadata：
  - `user_defined_metadata["gauges"]` = 型號設定 JSON
  - `user_defined_metadata["keypoints"]` = 關鍵點順序
  - 作者、版本、描述
- 輸入為影像型（`ImageType`），App 可直接餵 `CVPixelBuffer`。
- **轉換在使用者的 Mac 上執行**（使用者決定）。coremltools 沒有 Windows 版：已實測在 Windows 上存 mlprogram 失敗（`BlobWriter not loaded`）。
  流程：Windows（CPU）訓練 → 把 `best.pt` 複製到 Mac → Mac 上執行 `export_coreml.py`，並在 Mac 上用 Core ML 推論驗證讀數。
- 匯出不內建 NMS（Ultralytics 的 Core ML NMS pipeline 只支援 detect 任務）；Swift 端解碼原始輸出並做 NMS。

### 合成資料

`make_synthetic.py` 畫出隨機錶盤（量程、角度範圍、指針位置、背景、透視、模糊）並自動產生 YOLO pose 標註。用途：在沒有真實資料時把訓練 → 轉換 → 推論整條流程跑通，並當作測試資料。真實準確度仍需真實照片。

## 留給實作者決定

- 訓練超參數（epochs、batch、imgsz 以外的細節）。
- Swift 端 NMS 的實作方式：若 Ultralytics 的 pose 模型 Core ML 匯出不支援內建 NMS，就在 Swift 端解碼原始輸出並做 NMS（Swift 範例必須能處理實際匯出的輸出格式）。
- 合成錶盤的視覺細節。
- 依賴版本鎖定方式（`requirements.txt` 即可）。
