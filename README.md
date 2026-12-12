# gauge-reader

用 YOLO pose 模型讀出指針式溫度計（0–100 °C）的數值，並轉成 iOS App 可用的 Core ML 模型（`.mlpackage`）。

模型對每支錶輸出一個框和 4 個關鍵點：**轉軸中心（center）**、**指針尖端（tip）**、**最小刻度（min）**、**最大刻度（max）**。
讀數 = 指針從 min 轉到 tip 的角度 ÷ 從 min 轉到 max 的角度 × 量程。量程寫在 `configs/gauges.yaml`，轉換時會嵌進模型 metadata。

```
Windows（CPU）                                   Mac
產生合成資料 → 訓練 → 評估 → best.pt  ──複製──▶  export_coreml.py → ThermometerModel.mlpackage
                                                 verify_coreml.py（Core ML 與 PyTorch 讀數比對）
                                                 swift test（GaugeReaderKit）→ Xcode App
```

限制：刻度不均勻（對數、分段）的錶、刻度幾乎繞滿一圈（掃角 > 330°）的錶，第一版不支援。

## Windows：訓練

```powershell
python -m venv .venv --system-site-packages
.venv\Scripts\pip install -r requirements.txt
```

```powershell
.venv\Scripts\python scripts\make_synthetic.py --out datasets\gauge --train 2000 --val 300 --seed 0
```

```powershell
.venv\Scripts\python scripts\train.py --epochs 40 --imgsz 320 --name gauge
```

CPU 上每個 epoch 約 6–7 分鐘。權重存在 `runs\pose\gauge\weights\best.pt`。

```powershell
.venv\Scripts\python scripts\evaluate.py --model runs\pose\gauge\weights\best.pt --data datasets\gauge --split val
```

```powershell
.venv\Scripts\python scripts\read_gauge.py --model runs\pose\gauge\weights\best.pt --image tests\assets\reference_thermometer.png --save out.jpg
```

測試：`.venv\Scripts\python -m pytest`（加 `-m slow` 跑需要訓練或模型的測試）。

## Mac：轉成 Core ML

coremltools 沒有 Windows 版，轉換必須在 Mac 上做。把整個 repo 和 `best.pt` 複製到 Mac：

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-mac.txt
python scripts/export_coreml.py --weights best.pt --imgsz 320 --out ThermometerModel.mlpackage
```

`--imgsz` 必須和訓練時相同。輸出是 mlprogram、FP16、影像輸入，**不含 NMS**（NMS 在 Swift 端做）。

驗證 Core ML 和 PyTorch 讀數一致（每張差 ≤ 0.5）：

```bash
python scripts/verify_coreml.py --mlpackage ThermometerModel.mlpackage --weights best.pt \
    --images tests/assets/reference_thermometer.png datasets/gauge/images/val/val_0000*.jpg
```

（`datasets/` 要從 Windows 複製過來，或在 Mac 上用 `make_synthetic.py` 重新產生，同一個 seed 會產生相同的圖。）

## Mac：Swift 套件

```bash
cd ios/GaugeReaderKit && swift test
```

測試用的資料（`Tests/GaugeReaderKitTests/Resources/*.json`）由 Python 參考實作產生，修改讀數或解碼邏輯後要重新產生：
`python scripts/make_vectors.py && python scripts/make_decoder_vectors.py`。

### 加進 Xcode App

1. 把 `ThermometerModel.mlpackage` 拖進 Xcode 專案（Xcode 會依檔名產生 `ThermometerModel` 類別；檔名不要取 `GaugeReader`，會和套件的類別撞名）。
2. File → Add Package Dependencies… → Add Local… → 選 `ios/GaugeReaderKit`。
3. 在相機的 frame callback 裡：

```swift
import GaugeReaderKit

let reader = try GaugeReader(model: ThermometerModel(configuration: MLModelConfiguration()).model)

func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
    guard let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
    let results = (try? reader.read(pixelBuffer: buffer, orientation: .right)) ?? []  // 後鏡頭直拍
    for r in results {
        print(r.value.map { String(format: "%.1f %@", $0, r.unit) } ?? "-- \(r.reason ?? "")")
    }
}
```

`value` 為 `nil` 代表有找到錶，但某個關鍵點信心不足（`reason` 說明是哪一點），例如指針被手擋住。

### 速度

目標是每幀 < 30 ms。在 Xcode 打開 `.mlpackage` → **Performance** 分頁 → 選接上的 iPhone 執行，或用 Instruments 的 Core ML 工具量測。
實機量到之前，`docs/RESULTS.md` 的速度一欄標為「未驗證」。

## 加入真實照片

見 [docs/LABELING.md](docs/LABELING.md)。

## 結構

| 路徑 | 用途 |
|---|---|
| `configs/gauges.yaml` | 錶型號 → 量程（順序 = 類別編號） |
| `gauge_reader/reading.py` | 關鍵點 → 讀數 |
| `gauge_reader/synth.py` | 合成錶盤產生器 |
| `gauge_reader/infer.py` | `.pt` 推論與讀數 |
| `gauge_reader/coreml_meta.py` | Core ML metadata、原始輸出解碼（Swift 的參考實作） |
| `scripts/` | 產生資料、訓練、評估、讀單張、轉換、驗證 |
| `ios/GaugeReaderKit` | Swift 解碼與讀數 |
