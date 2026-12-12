# 真實照片標註說明

合成資料只能讓模型「大致會讀」。要在真實環境準確，需要用真實照片再訓練。建議先收 200–500 張，涵蓋不同距離、角度、光線、反光和背景。

## 每支錶要標什麼

一個**框**（框住整個錶圈，不含下方探棒）加上 **4 個關鍵點，順序固定**：

| 順序 | 名稱 | 標在哪裡 |
|---|---|---|
| 0 | `center` | 指針轉軸的中心（黑色軸蓋的正中央） |
| 1 | `tip` | 指針**長端**的尖端。不是另一端的配重尾巴 |
| 2 | `min` | 最小刻度（0）那條粗刻度線的**內側端點**（靠近錶心那端） |
| 3 | `max` | 最大刻度（100）那條粗刻度線的**內側端點** |

![標註示意](synth_preview.jpg)

（示意圖顏色：藍 = center、紅 = tip、黃 = min、紫 = max）

可見度：看得到 → `2`；被擋住或在畫面外 → `0`，座標填 `0 0`。被擋住的點**不要用猜的**，猜錯的標註比沒有標註更糟。

不支援（不要放進訓練資料）：刻度不均勻的錶、刻度幾乎繞滿一圈（掃角 > 330°）的錶。

## 工具

任何能匯出 **YOLO pose（keypoints）格式** 的工具都可以，例如：

- **CVAT**：建立 Skeleton 標籤，依上表順序建 4 個點，匯出格式選 *Ultralytics YOLO Pose*。
- **Label Studio**：KeyPointLabels + RectangleLabels，匯出後轉成 YOLO pose。

每張圖一個 `.txt`，每支錶一行：

```
class cx cy w h  x0 y0 v0  x1 y1 v1  x2 y2 v2  x3 y3 v3
```

全部座標以影像寬高正規化到 0–1。`class` 是 `configs/gauges.yaml` 中的順序（目前只有 `0`）。

## 與合成資料一起訓練

把真實資料放成同樣結構，例如 `datasets/real/images/{train,val}` 與 `datasets/real/labels/{train,val}`，再建一個資料集設定 `data/mixed.yaml`：

```yaml
path: ../datasets
train: [gauge/images/train, real/images/train]
val: real/images/val      # 用真實照片驗證
kpt_shape: [4, 3]
flip_idx: [0, 1, 2, 3]
names:
  0: thermometer_0_100c
```

從合成資料訓練好的權重接著訓練：

```powershell
.venv\Scripts\python scripts\train.py --data data\mixed.yaml --model runs\pose\gauge\weights\best.pt --epochs 30 --name gauge_real
```

真實資料的讀數評估：`scripts/evaluate.py` 需要 `values_val.csv`（欄位 `filename,n_gauges,values`，多支錶時數值由左到右以 `;` 分隔）。
標註時順便記下每支錶的實際讀數，就能用它衡量真實準確度。

## 新增其他錶型號

1. 在 `configs/gauges.yaml` 加一個型號（量程、單位、方向）。
2. 在資料集 yaml 的 `names` 加同一個名字，順序要一致。
3. 重新訓練，再重新轉成 Core ML。
