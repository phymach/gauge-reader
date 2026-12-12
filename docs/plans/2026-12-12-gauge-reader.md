# 指針溫度計讀數模型 + Core ML 轉換器 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 訓練一個 YOLO pose 模型讀出 0–100 °C 指針溫度計的數值，並提供在 Mac 上把它轉成 iOS 可用 `.mlpackage` 的轉換器與 Swift 解碼程式。

**Architecture:** 合成資料產生器畫出模仿參考圖的錶盤並自動標 4 個關鍵點（center, tip, min, max）；Ultralytics YOLO11n-pose 在 Windows CPU 上訓練；純函式 `reading.py` 以角度插值算讀數，Swift 端有等價實作並用同一份測試向量驗證；`export_coreml.py` 在 Mac 上匯出（無內建 NMS）並把量程設定寫進 metadata。

**Tech Stack:** Python 3.13（Windows）、ultralytics、torch 2.10（CPU）、opencv-python、numpy、PyYAML、pytest；Mac 端 coremltools 9；Swift 5.9 Swift Package（iOS 16+）。

**Spec:** `docs/specs/2026-12-12-gauge-reader-design.md`

## Global Constraints

- 專案根目錄：`C:\workspace\gauge-reader`；在此 `git init`，所有 commit 在本地，不推送。
- 關鍵點順序固定：0 `center`、1 `tip`、2 `min`、3 `max`；`kpt_shape: [4, 3]`。
- 唯一類別：`thermometer_0_100c`，`min_value=0`、`max_value=100`、`unit="°C"`、`direction="cw"`。
- 訓練增強 `fliplr=0`。預訓練權重 `yolo11n-pose.pt`，`imgsz=640`。
- 掃角 > 330° 的錶不支援：設定檔裡沒有角度資訊，所以不在程式裡擋；合成資料只產生 250°–290°，README 與 LABELING 寫明不支援。`MAX_SWEEP_DEG` 不需要實作。
- 刻度外空白區：靠 min 那半夾到 `min_value`，靠 max 那半夾到 `max_value`。
- Core ML：`mlprogram`、`minimum_deployment_target=iOS16`、FP16、`ImageType` 輸入、`nms=False`。
- metadata 鍵：`gauges`（JSON）、`keypoints`（JSON 陣列 `["center","tip","min","max"]`）。
- 成功標準：合成驗證集讀數誤差中位數 ≤ 2.0 °C（2% 滿刻度）；參考圖讀數在 27–33 °C。
- 訓練只用 CPU（無 NVIDIA GPU）；長時間訓練一律在背景執行。
- Mac 與 Swift 步驟在 Windows 上無法執行：計畫中標為 **[Mac]**，由使用者執行，結果未驗證前不得宣稱完成。

## Review Focus

1. **指針指在空白區兩側邊界附近**（例如 tip 在 0 刻度左下方一點）→ 讀數夾到 0，不能跳到 100。Task 1 有測試。
2. **畫面中沒有錶或信心太低** → 回傳空結果，不丟例外、不輸出亂數讀數。Task 4（Python）、Task 7（Swift）有測試。
3. **tip 或 center 關鍵點可見度低**（被手指或反光擋住）→ 該錶回傳 `value=None` 並帶原因，而不是給一個錯的數字。Task 4、Task 7 有測試。
4. **相機畫面不是正方形**（例如 1920×1080）→ Swift 端把 640×640 letterbox 座標換回原圖座標要正確，讀數與原圖上量的一致。Task 7 有測試。
5. **畫面中有兩支錶** → NMS 後兩支各自輸出讀數，不合併、不互相吃掉。Task 4、Task 7 有測試。

---

### Task 1: 專案骨架 + 讀數計算 + 量程設定

**Files:**
- Create: `requirements.txt`（ultralytics, opencv-python, numpy, PyYAML, pytest）、`requirements-mac.txt`（ultralytics, coremltools>=9.0, numpy, PyYAML, Pillow）、`.gitignore`（`runs/`, `datasets/`, `*.pt`, `*.mlpackage/`, `__pycache__/`）
- Create: `configs/gauges.yaml`
- Create: `gauge_reader/__init__.py`、`gauge_reader/config.py`、`gauge_reader/reading.py`
- Create: `tests/test_reading.py`、`tests/test_config.py`、`tests/vectors/reading_vectors.json`
- Create: `scripts/make_vectors.py`

**Interfaces:**
- Produces:
  - `config.GaugeSpec`（frozen dataclass）：`name: str, min_value: float, max_value: float, unit: str, direction: Literal["cw","ccw"]`
  - `config.load_gauges(path: str | Path) -> dict[str, GaugeSpec]`（依 class 順序，key 為類別名；保留 YAML 順序作為 class id 順序）
  - `config.gauges_to_json(gauges: dict[str, GaugeSpec]) -> str`
  - `reading.KP_CENTER, KP_TIP, KP_MIN, KP_MAX = 0, 1, 2, 3`
  - `reading.compute_reading(kpts: Sequence[tuple[float,float]], spec: GaugeSpec) -> float`（影像座標：x 向右、y 向下）
  - `reading.sweep_degrees(kpts, direction) -> float`（min→max 掃角）
  - `tests/vectors/reading_vectors.json`：`[{"name", "kpts": [[x,y]×4], "spec": {...}, "expected": float}]`

- [ ] **Step 1:** `git init`，建立 requirements、.gitignore；`pip install -r requirements.txt`。
- [ ] **Step 2: 寫失敗測試** `tests/test_reading.py`（center 固定 (100,100)，半徑 50；用輔助函式 `pt(angle_deg)` 依「影像座標中順時針角度、0° 指向右方」產生點）：
  - `test_midpoint`: min 在 135°（左下）、max 在 45°（右下）、cw，tip 在 270°（正上方）→ `50.0 ± 0.01`
  - `test_endpoints`: tip=min 點 → `0.0`；tip=max 點 → `100.0`
  - `test_quarter`: tip 在 202.5° → `25.0 ± 0.01`
  - `test_gap_clamps_near_min`: tip 在 120°（空白區，靠 min）→ `0.0`
  - `test_gap_clamps_near_max`: tip 在 60°（空白區，靠 max）→ `100.0`
  - `test_wraparound_not_jump`: tip 在 134°（min 剛過一點的空白區）→ `0.0`，不是 ~100
  - `test_ccw`: 同上幾何但 min/max 互換、direction="ccw"，tip 在 270° → `50.0`
  - `test_tip_length_irrelevant`: tip 半徑 20 與半徑 50 讀數相同
- [ ] **Step 3:** 執行 `pytest tests/test_reading.py -v`，預期 FAIL（ImportError）。
- [ ] **Step 4:** 實作 `reading.py`。角度用 `atan2(dy, dx)` 轉成 [0,360)；cw 時掃角 `(a - a_min) mod 360`，ccw 取反向。空白區判斷：`s_tip > s_max` 時，若 `s_tip - s_max < (360 - s_max)/2` 夾到 max，否則夾到 min。
- [ ] **Step 5:** 寫 `tests/test_config.py`：`load_gauges("configs/gauges.yaml")` 回傳唯一 key `thermometer_0_100c` 且值符合 Global Constraints；`direction` 非 cw/ccw → `ValueError`；`min_value >= max_value` → `ValueError`；`gauges_to_json` 往返後欄位相同。
- [ ] **Step 6:** 實作 `config.py` 與 `configs/gauges.yaml`，跑 `pytest tests -v` 全過。
- [ ] **Step 7:** `scripts/make_vectors.py` 把 Step 2 的案例（加 5 個隨機但固定 seed=0 的案例）寫成 `tests/vectors/reading_vectors.json`；加 `test_vectors_match`：讀 JSON 逐筆比對 `compute_reading`，誤差 < 1e-6。
- [ ] **Step 8:** `pytest tests -v` 全過；commit `feat: reading computation and gauge config`。

### Task 2: 合成錶盤產生器

**Files:**
- Create: `gauge_reader/synth.py`、`scripts/make_synthetic.py`、`tests/test_synth.py`
- Create: `tests/assets/reference_thermometer.png`（使用者提供的參考圖，從 `C:\Users\phymach\AppData\Local\Temp\claude\65042131baae434c\2890efb5-29ea-4e4b-9b6a-fbdee9ca263f\images\1.png` 複製）

**Interfaces:**
- Consumes: `GaugeSpec`, `compute_reading`
- Produces:
  - `synth.render_sample(rng: np.random.Generator, spec: GaugeSpec, size: int = 640) -> Sample`；`Sample` dataclass：`image: np.ndarray (H,W,3 BGR uint8)`, `bbox_xyxy: tuple[float,float,float,float]`, `kpts: list[tuple[float,float,int]]`（x, y, visibility∈{0,1,2}）, `value: float`
  - `synth.to_yolo_line(sample: Sample, class_id: int) -> str`（`cls cx cy w h x y v ×4`，全部以影像寬高正規化，6 位小數）
  - CLI：`python scripts/make_synthetic.py --out datasets/gauge --train 2000 --val 300 --seed 0` → Ultralytics 結構 `images/{train,val}/*.jpg`、`labels/{train,val}/*.txt`，並寫 `datasets/gauge/values_{train,val}.csv`（`filename,value`）

視覺需求（模仿參考圖）：白色錶面、不鏽鋼漸層錶圈、0–100 每 10 有粗刻度與數字、每 2 °C 細刻度、0 在約 135°（左下）、100 在約 45°（右下）（影像座標，y 向下、cw 為正、0°=右），掃角在 250°–290° 隨機、空白區置中於正下方；黑色細長指針帶尾端配重、中心黑色軸蓋；隨機文字（品牌/“THERMOMETER”/“°C”）。隨機化：錶在畫面中的位置與大小（直徑 30%–90% 畫面短邊）、旋轉 ±15°、透視變形、背景（純色/雜訊/漸層）、亮度對比、高斯模糊、JPEG 品質 50–95、可選下方探棒。每張 0–2 支錶（10% 為 0 支、10% 為 2 支）。可見度：被裁到畫面外的點 v=0，其餘 v=2。

- [ ] **Step 1: 寫失敗測試** `tests/test_synth.py`：
  - `test_reading_from_labels_matches_value`: 50 個 seed，`compute_reading(sample.kpts[:, :2], spec)` 與 `sample.value` 誤差 < 0.5
  - `test_keypoints_inside_bbox`: 所有 v>0 的點都在 bbox 內（容差 2 px）
  - `test_yolo_line_format`: 1 + 4 + 12 = 17 個欄位，座標都在 [0,1]
  - `test_deterministic`: 同一 seed 產生相同影像（`np.array_equal`）
- [ ] **Step 2:** `pytest tests/test_synth.py -v` 預期 FAIL。
- [ ] **Step 3:** 實作 `synth.py`（先在錶盤局部座標畫，再用同一個 3×3 單應矩陣同時轉換影像與關鍵點，確保標註與畫面一致）。
- [ ] **Step 4:** 測試全過。
- [ ] **Step 5:** 實作 `scripts/make_synthetic.py`，產生 `--train 20 --val 5` 的小資料集到 `datasets/gauge_smoke`，人工打開 3 張圖檢查外觀接近參考圖，並把一張畫上關鍵點的預覽存到 `docs/synth_preview.jpg`。
- [ ] **Step 6:** commit `feat: synthetic thermometer generator`。

### Task 3: 訓練腳本 + 冒煙訓練

**Files:**
- Create: `data/gauge.yaml`、`scripts/train.py`、`tests/test_train_smoke.py`

**Interfaces:**
- Consumes: Task 2 的資料集目錄結構
- Produces:
  - `data/gauge.yaml`：`path: ../datasets/gauge`、`train: images/train`、`val: images/val`、`kpt_shape: [4, 3]`、`flip_idx: [0, 1, 2, 3]`、`names: {0: thermometer_0_100c}`
  - `scripts/train.py --data data/gauge.yaml --model yolo11n-pose.pt --epochs 60 --imgsz 640 --batch 16 --name gauge`；固定 `device="cpu"`、`fliplr=0`、`mosaic=1.0`、`degrees=10`、`perspective=0.0005`；結果在 `runs/pose/<name>/weights/best.pt`
  - `train.train(data: str, model: str, epochs: int, imgsz: int, batch: int, name: str, fraction: float = 1.0) -> Path`（回傳 best.pt 路徑）

- [ ] **Step 1:** 寫 `tests/test_train_smoke.py::test_one_epoch`（標 `@pytest.mark.slow`）：用 `datasets/gauge_smoke` 的 yaml、`epochs=1, imgsz=320, batch=4` 呼叫 `train.train`，斷言回傳路徑存在。
- [ ] **Step 2:** 跑測試預期 FAIL。
- [ ] **Step 3:** 實作 `train.py`。
- [ ] **Step 4:** `pytest -m slow tests/test_train_smoke.py -v` PASS。
- [ ] **Step 5:** commit `feat: training script`。

### Task 4: Python 推論與讀數輸出

**Files:**
- Create: `gauge_reader/infer.py`、`scripts/read_gauge.py`、`tests/test_infer.py`

**Interfaces:**
- Consumes: `load_gauges`, `compute_reading`, KP 常數
- Produces:
  - `infer.GaugeReading` dataclass：`gauge: str, value: float | None, unit: str, confidence: float, bbox_xyxy: tuple[float,float,float,float], kpts: list[tuple[float,float,float]], reason: str | None`
  - `infer.readings_from_arrays(boxes_xyxy: np.ndarray (N,4), scores: np.ndarray (N,), classes: np.ndarray (N,), kpts: np.ndarray (N,4,3), gauges: dict[str,GaugeSpec], conf_thres: float = 0.25, kpt_thres: float = 0.5) -> list[GaugeReading]`（純函式，不依賴模型）
  - `infer.read_image(model_path: str, image: str | np.ndarray, gauges_path: str = "configs/gauges.yaml") -> list[GaugeReading]`
  - CLI：`python scripts/read_gauge.py --model best.pt --image x.jpg` 印出每支錶的 `value unit (conf)`
  - 規則：score < conf_thres 的框丟棄；center、tip、min、max 任一可見度 < kpt_thres → `value=None`、`reason="low_keypoint_confidence:<名稱>"`；`confidence = min(score, 四點可見度最小值)`；依 x 座標由左至右排序。

- [ ] **Step 1: 寫失敗測試** `tests/test_infer.py`（純陣列，不需要模型）：
  - `test_empty`: N=0 → `[]`
  - `test_low_score_dropped`: score 0.1 → `[]`
  - `test_low_tip_visibility`: tip 可見度 0.2 → `value is None` 且 `reason == "low_keypoint_confidence:tip"`
  - `test_two_gauges`: 兩個框、讀數 25 與 75 → 回傳兩筆、左邊在前、數值正確 ±0.01
- [ ] **Step 2:** 跑測試預期 FAIL；實作 `readings_from_arrays`；測試 PASS。
- [ ] **Step 3:** 實作 `read_image`（ultralytics `YOLO(model_path).predict(..., device="cpu", verbose=False)`，把 `result.boxes` / `result.keypoints.data` 轉成陣列後交給 `readings_from_arrays`）與 CLI。
- [ ] **Step 4:** 用 Task 3 冒煙模型跑 `scripts/read_gauge.py` 對一張 smoke val 圖，確認不崩潰（數值不要求準）。
- [ ] **Step 5:** commit `feat: python inference and readings`。

### Task 5: 正式訓練 + 評估

**Files:**
- Create: `scripts/evaluate.py`、`tests/test_evaluate.py`

**Interfaces:**
- Consumes: `read_image`、`values_val.csv`
- Produces: `evaluate.summarize(errors: list[float | None]) -> dict`（`median_abs_error`, `p90_abs_error`, `miss_rate` = None 或未偵測比例）；CLI `python scripts/evaluate.py --model best.pt --data datasets/gauge --split val` 印出摘要並寫 `runs/eval/<name>.json`。評估只計算單錶圖片（多錶與零錶圖片另計偵測正確數）。

- [ ] **Step 1:** 寫 `test_evaluate.py::test_summarize`：`[1.0, 2.0, 3.0, None]` → median 2.0、miss_rate 0.25。實作並通過。
- [ ] **Step 2:** `python scripts/make_synthetic.py --out datasets/gauge --train 2000 --val 300 --seed 0`。
- [ ] **Step 3:** 背景執行 `python scripts/train.py --epochs 60 --name gauge`（CPU，預估 1–2 小時；log 寫到 `runs/train_gauge.log`）。
- [ ] **Step 4:** 跑 `evaluate.py`。通過條件：`median_abs_error ≤ 2.0` 且 `miss_rate ≤ 0.05`。未通過時：先檢查合成標註預覽與失敗樣本，再調整（加 epochs、改 `yolo11s-pose.pt`、或資料量），記錄每次嘗試的數字。
- [ ] **Step 5:** `python scripts/read_gauge.py --model runs/pose/gauge/weights/best.pt --image tests/assets/reference_thermometer.png` → 讀數在 27–33 °C。把結果寫進 `docs/RESULTS.md`（評估數字 + 參考圖讀數）。若參考圖未通過，如實記錄並分析原因（合成與真實的差距），不得修改門檻。
- [ ] **Step 6:** commit `feat: evaluation script and training results`（不提交 .pt；`docs/RESULTS.md` 註明權重路徑）。

### Task 6: Core ML 轉換器

**Files:**
- Create: `gauge_reader/coreml_meta.py`、`scripts/export_coreml.py`、`scripts/verify_coreml.py`、`tests/test_coreml_meta.py`

**Interfaces:**
- Consumes: `load_gauges`, `gauges_to_json`
- Produces:
  - `coreml_meta.build_metadata(gauges: dict[str,GaugeSpec], model_version: str) -> dict[str,str]`：鍵 `gauges`、`keypoints`、`version`、`description`、`output_layout`（字串 `"[1, 4+nc+12, A]: cx,cy,w,h (640px), class scores, then per-keypoint x,y,vis"`）
  - **[Mac]** `python scripts/export_coreml.py --weights best.pt --gauges configs/gauges.yaml --imgsz 640 --out ThermometerModel.mlpackage`：`YOLO(weights).export(format="coreml", imgsz=640, half=True, nms=False)`，再 `ct.models.MLModel(path)` 寫入 `build_metadata` 的結果與 `author/short_description/version` 後存到 `--out`。在 Windows 執行時立即以非零碼結束並印出「coremltools 需要 macOS 或 Linux，請在 Mac 上執行」。
  - **[Mac]** `python scripts/verify_coreml.py --mlpackage ThermometerModel.mlpackage --weights best.pt --images tests/assets/reference_thermometer.png datasets/gauge/images/val/<前 20 張>`：用 `MLModel.predict`（PIL 影像，letterbox 到 640）取原始輸出，在 Python 端解碼 + NMS 後交給 `readings_from_arrays`，與 `.pt` 的讀數逐張比較；通過條件：每張讀數差 ≤ 0.5 °C，且印出 metadata。
  - `coreml_meta.decode_raw(output: np.ndarray (1, C, A), nc: int, conf_thres: float, iou_thres: float = 0.45) -> tuple[boxes_xyxy, scores, classes, kpts]`（`verify_coreml.py` 與測試共用；Swift 端以此為參考實作）

- [ ] **Step 1: 寫失敗測試** `tests/test_coreml_meta.py`（Windows 可跑）：
  - `test_metadata_keys`: 五個鍵都在、`json.loads(meta["gauges"])` 含 `thermometer_0_100c`、`json.loads(meta["keypoints"]) == ["center","tip","min","max"]`
  - `test_decode_raw_single`: 手工建一個 `(1, 17, 3)` 陣列，只有第 2 個 anchor 分數 0.9 → 回傳 1 個框，座標由 cxcywh 正確轉 xyxy
  - `test_decode_raw_nms`: 兩個高度重疊的 anchor（IoU 0.8）→ 留 1 個；兩個不重疊 → 留 2 個
  - `test_decode_raw_empty`: 全部分數 < 閾值 → 四個空陣列，形狀正確
- [ ] **Step 2:** 測試 FAIL；實作 `coreml_meta.py`；測試 PASS。
- [ ] **Step 3:** 用 `.pt` 的原始輸出（`model.model(tensor)[0]`）在 Windows 上對參考圖跑 `decode_raw` → `readings_from_arrays`，確認與 `read_image` 結果一致（差 ≤ 0.01 °C）。這驗證了 Mac 端會用到的解碼邏輯。
- [ ] **Step 4:** 實作 `export_coreml.py`、`verify_coreml.py`；在 Windows 上確認 `export_coreml.py` 印出 Mac 提示並以非零碼結束。
- [ ] **Step 5:** commit `feat: core ml converter (run on mac)`。
- [ ] **Step 6 [Mac，使用者執行]:** 依 README 在 Mac 上 `pip install -r requirements-mac.txt`，執行 export 與 verify，回報輸出。

### Task 7: Swift 解碼套件

**Files:**
- Create: `ios/GaugeReaderKit/Package.swift`（iOS 16、macOS 13，`swift-tools-version:5.9`）
- Create: `ios/GaugeReaderKit/Sources/GaugeReaderKit/{GaugeSpec.swift, Reading.swift, Decoder.swift, GaugeReader.swift}`
- Create: `ios/GaugeReaderKit/Tests/GaugeReaderKitTests/{ReadingTests.swift, DecoderTests.swift}`，測試資源：`reading_vectors.json`（從 `tests/vectors/` 複製）、`decoder_vectors.json`
- Create: `scripts/make_decoder_vectors.py`

**Interfaces:**
- Consumes: Task 1 的測試向量、Task 6 的 `decode_raw` 行為與 metadata 格式
- Produces（Swift）：
  - `struct GaugeSpec: Codable { name, minValue, maxValue, unit, direction }`，`static func fromModelMetadata(_ json: String) throws -> [GaugeSpec]`（CodingKeys 對應 snake_case）
  - `func computeReading(_ kpts: [CGPoint], spec: GaugeSpec) -> Double`（與 Python 同演算法）
  - `func decodeRaw(_ output: MLMultiArray, numClasses: Int, confThreshold: Float, iouThreshold: Float = 0.45) -> [Detection]`；`struct Detection { box: CGRect; score: Float; classIndex: Int; keypoints: [(CGPoint, Float)] }`（640 輸入座標）
  - `func unletterbox(_ p: CGPoint, inputSize: CGFloat = 640, imageSize: CGSize) -> CGPoint`（Vision `scaleFit` 對應的反轉換）
  - `final class GaugeReader { init(model: MLModel) throws; func read(pixelBuffer: CVPixelBuffer, orientation: CGImagePropertyOrientation) throws -> [GaugeReadingResult] }`，用 `VNCoreMLRequest`、`imageCropAndScaleOption = .scaleFit`；`GaugeReadingResult` 欄位對應 Python `GaugeReading`（`value: Double?`, `reason: String?`）

- [ ] **Step 1:** `scripts/make_decoder_vectors.py`：用 Python `decode_raw` + `readings_from_arrays` 產生 `decoder_vectors.json`，含：空輸出、單錶、兩支錶、tip 低可見度、1920×1080 影像的 unletterbox 案例（含期望的原圖座標與讀數）。
- [ ] **Step 2:** 寫 `ReadingTests`（逐筆讀 `reading_vectors.json`，誤差 < 1e-6）與 `DecoderTests`（逐筆讀 `decoder_vectors.json`，框座標誤差 < 0.5 px、讀數 < 0.01）。
- [ ] **Step 3:** 實作四個 Swift 檔。
- [ ] **Step 4 [Mac，使用者執行]:** `cd ios/GaugeReaderKit && swift test`，全部通過。Windows 上無 Swift 工具鏈，此步完成前 Swift 程式碼視為未驗證。
- [ ] **Step 5:** commit `feat: swift decoding package`。

### Task 8: 文件

**Files:**
- Create: `README.md`、`docs/LABELING.md`

- [ ] **Step 1:** `README.md`：Windows 端安裝、產生資料、訓練、評估、單張讀數指令；Mac 端安裝、export、verify、`swift test`；Xcode 整合（把 `.mlpackage` 拖進專案、加入 `GaugeReaderKit` 本地套件、10 行左右的 `GaugeReader` 使用範例）；如何在 Xcode 的 Core ML 模型頁面（Performance 分頁）或 Instruments 量測每幀耗時，對照 < 30 ms 目標。速度在實機量到之前，`docs/RESULTS.md` 標為「未驗證」。
- [ ] **Step 2:** `docs/LABELING.md`：真實照片標註規則（4 點順序與定義、tip 標長端不標配重、min/max 標在 0 與 100 刻度線的內端、被擋住時可見度設 0）、推薦工具（CVAT 或 Label Studio 匯出 YOLO pose 格式）、與合成資料混合訓練的指令。附 `docs/synth_preview.jpg` 當標註示意。
- [ ] **Step 3:** 依 README 從頭跑一次 Windows 端指令（用 smoke 資料量）確認指令正確。
- [ ] **Step 4:** commit `docs: readme and labeling guide`。
