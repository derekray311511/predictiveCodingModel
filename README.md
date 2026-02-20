# Predictive Coding Model Feasibility Project

這個專案的目標是先驗證一件事：

- **Predictive Coding (PC) 的學習流程是可行的**
- 並且保留它的核心精神：**局部更新、可平行的神經活動推論，不依賴標準 backprop 的 forward/backward 分段流程**

目前不追求 SOTA 效能或高複雜模型，先做可重現、可比較、可解釋的最小實驗。

## What This Project Implements

1. **PC 線性模型**
- 內部迴圈：更新神經元活動（inference）以降低能量/預測誤差
- 外部迴圈：用局部規則更新權重（Hebbian-like）

2. **可行性驗證指標**
- 重建誤差（train/val/test MSE）
- 內部推論能量比（`final / initial`，通常應小於 1）
- 多 seed 的穩定性統計（mean/std）

3. **基準比較**
- Linear Autoencoder（backprop）
- PCA（線性重建基準）

## Project Structure

```text
PredictiveCodingModel/
├── PC_model.py                   # PC quick demo (single run)
├── run_experiment.py             # Full experiment runner (PC + baselines + multi-seed)
├── run_vision_experiment.py      # Vision PC runner (MNIST/FashionMNIST)
├── requirements.txt
├── README.md
└── predictive_coding/
    ├── __init__.py
    ├── config.py                 # All configs (PC/baseline/vision/augmentation)
    ├── data.py                   # Synthetic dataset + split + batching
    ├── pc_model.py               # Predictive coding core model
    ├── pc_classifier.py          # Predictive coding classifier/reconstructor
    ├── baselines.py              # Backprop autoencoder + PCA
    ├── vision_data.py            # Torchvision dataset loading + split
    ├── vision_augmentation.py    # Train-time data augmentation
    ├── vision_experiment.py      # Vision training/eval loop
    ├── experiment.py             # Training loop + aggregation
    └── vision_plotting.py        # Reconstruction visualization
```

## Setup

```bash
cd /Users/laizhiyu/Documents/PredictiveCodingModel
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

### 0) Architecture/parameter control in `config.py`

模型層數與每層大小可直接在 `predictive_coding/config.py` 調整：

- `ModelConfig.pc_layer_dims`：PC 各層維度（例：`(20, 10, 5)`）
- `ModelConfig.ae_hidden_dims`：AE encoder 各層維度（decoder 會自動鏡像）
- `VisionPCConfig.hidden_dims`：Vision PC hidden layers（例：`(128, 64)`）
- `VisionPCConfig.activation`：hidden activation（`linear` / `relu` / `softplus`，預設 `softplus`）
- `VisionPCConfig.augmentation`：Vision data augmentation 設定（旋轉/平移/縮放/擦除/雜訊）

### 1) Quick PC demo

```bash
python PC_model.py
```

你會看到：
- 初始與最終 validation MSE
- test MSE
- 最後一個 epoch 的 energy ratio（`final / initial`）

### 2) Full feasibility experiment (recommended)

```bash
python run_experiment.py
```

預設會：
- 跑 PC、Backprop AE、PCA
- 使用多個 seeds（預設 3）
- 顯示訓練進度條（含 ETA）
- 輸出摘要到終端
- 寫完整結果到 `results/experiment_summary.json`
- 輸出 PC 能量曲線圖到 `results/pc_energy_curve.png`

你也可以調參：

```bash
python run_experiment.py \
  --num-seeds 5 \
  --pc-layer-dims 20,10,5 \
  --ae-hidden-dims 10,5 \
  --epochs 80 \
  --inference-steps 40 \
  --inference-lr 0.05 \
  --learning-lr 0.01
```

可以指定曲線圖路徑：

```bash
python run_experiment.py --energy-plot results/my_energy_curve.png
```

關閉進度條：

```bash
python run_experiment.py --no-progress
```

### 3) Vision dataset: classification + reconstruction visualization

用現成資料集驗證 PC 可行性，並輸出「輸入圖、重建圖、模型預測類別」。

預設使用 `MNIST`，也支援 `FashionMNIST`：

```bash
python run_vision_experiment.py \
  --dataset mnist \
  --hidden-dims 128,64 \
  --activation softplus \
  --epochs 20 \
  --train-limit 12000 \
  --test-limit 2000
```

開啟 data augmentation（只作用於 train batches）：

```bash
python run_vision_experiment.py \
  --dataset mnist \
  --aug-enable \
  --aug-rotation-degrees 12 \
  --aug-translation 0.12 \
  --aug-scale-min 0.9 \
  --aug-scale-max 1.1 \
  --aug-erasing-prob 0.15 \
  --aug-noise-std 0.02
```

輸出：
- `results/vision_pc_summary.json`
- `results/vision_reconstruction_examples.png`

改用 FashionMNIST：

```bash
python run_vision_experiment.py --dataset fashion_mnist
```

關閉進度條：

```bash
python run_vision_experiment.py --no-progress
```

切換 activation：

```bash
python run_vision_experiment.py --activation relu
```

推薦順序：
- `MNIST`：先驗證流程（收斂快、穩定）
- `FashionMNIST`：再測泛化（分類更難，較接近真實情境）

## How To Read Results

`run_experiment.py` 會輸出這幾個重點：

- `PC test MSE`：PC 模型在 test set 的重建誤差
- `Backprop AE test MSE`、`PCA test MSE`：對照基準
- `PC energy ratio`：內部推論階段是否有效降低能量（通常 < 1 代表收斂方向正確）
- `PC val improve rate`：多 seeds 中，PC 是否穩定讓 val MSE 變好
- `PC params / layer`、`AE total parameters`：模型參數量（可直接看不同層設定造成的變化）
- `results/pc_energy_curve.png`：x 軸是 epoch，y 軸是能量(error)；同時顯示 inference 前與 inference 後的平均能量
- `results/vision_reconstruction_examples.png`：每列左圖是輸入，右圖是重建；標題顯示 true label 與 predicted label

## Design Note

這份實作刻意維持「簡潔 + 可驗證」：

- 用線性資料與線性模型先驗證 PC 的基本機制
- 用 batch 向量化更新神經活動，對齊「可平行化」的核心概念
- 權重更新採局部規則，不依賴 autograd/backprop 圖

後續若要擴展，可以再加入多層 PC、非線性單元、precision weighting 與更真實資料集。
