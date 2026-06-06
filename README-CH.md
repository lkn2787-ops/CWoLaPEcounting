# CWoLaWaveRec — 基于无标签分类（CWoLa）的PMT波形光子计数重建

[![DOI](https://img.shields.io/badge/DOI-10.12677%2FCSA.2026.165167-blue)](https://doi.org/10.12677/csa.2026.165167)
[![Python](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](./LICENSE)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.11%2B-orange)](https://www.tensorflow.org/)

**CWoLaWaveRec** 提出了一种基于**无标签分类（Classification Without Labels, CWoLa）**
理论的弱监督 PMT 波形光子计数方法。该方法无需样本级 ground-truth 标签，仅利用两个混合
样本集之间的统计分布差异训练分类器，通过级联二分类框架实现从纯噪声到多光电子事件的逐步识别。

> 📄 研究成果已发表于《应用科学》期刊 — [DOI: 10.12677/CSA.2026.165167](https://doi.org/10.12677/csa.2026.165167)

---

## 核心创新

| 挑战 | CWoLa 解决方案 |
|------|---------------|
| 真实实验中无法获得逐样本光子数标签 | 利用两个信号/噪声混合比例不同的样本集训练 |
| 纳秒时间窗口内多光子难以分辨 | 级联二分类器逐级分离 0 PE → ≥10 PE |
| 训练样本污染影响性能 | 在最多 5% 标签噪声下仍保持高鲁棒性 |

### 关键实验结果

| 指标 | 结果 |
|------|------|
| 噪声判别准确率 | **99.89%** |
| 低光子数区域 (1~3 PE) 分类准确率 | **> 89%** |
| 1~10 PE 重建分辨率 | 显著优于传统电荷估计方法 |
| 与全监督 ResNet50 的差距 | 接近——无需标签即可达到有竞争力性能 |

---

## 快速开始

### 安装

```bash
git clone https://github.com/your-username/cwola-wave.git
cd cwola-wave
pip install -r requirements.txt
pip install -e .          # 以开发模式安装 cwola 包
```

### 4 行代码演示

```python
from cwola import build_cnn_classifier, split_train_val, build_optimizer
from cwola.data import load_waveforms

signal = load_waveforms("data/signal.txt")
noise  = load_waveforms("data/noise.txt")
train_x, train_y, val_x, val_y, _, _ = split_train_val(signal, noise)

model = build_cnn_classifier(input_shape=(1000, 1), num_classes=2)
model.compile(loss="categorical_crossentropy",
              optimizer=build_optimizer(), metrics=["accuracy"])
model.fit(train_x, train_y, batch_size=128, epochs=100,
          validation_data=(val_x, val_y))
```

完整端到端流水线请参见 [`examples/quickstart.py`](examples/quickstart.py)。

---

## 项目结构

```
cwola_wave/
├── README.md                    # 英文文档
├── README-CH.md                 # 中文文档（本文件）
├── requirements.txt             # Python 依赖
├── setup.py                     # 安装脚本
├── LICENSE                      # MIT 开源协议
│
├── cwola/                       # Python 主包
│   ├── __init__.py              # 公共 API
│   ├── models.py                # CNN 和 ResNet50 模型架构
│   ├── data.py                  # 数据加载与预处理
│   ├── waveform.py              # 单光子模板生成与蒙特卡洛模拟
│   ├── training.py              # 回调函数与优化器工厂
│   ├── evaluation.py            # 评估指标与级联推理
│   └── visualization.py         # 可视化工具
│
├── scripts/                     # 命令行入口
│   ├── generate_data.py         # 生成模拟 PMT 波形数据
│   ├── train_cwola.py           # 训练 CWoLa 二分类器
│   ├── test_cwola.py            # 评估训练好的模型
│   └── run_cascade.py           # 级联多光子计数推理
│
└── examples/
    └── quickstart.py            # 端到端演示
```

---

## 方法论

### CWoLa 核心原理

CWoLa（无标签分类）通过构建**两个信号-噪声混合比例不同**的训练样本集来训练二分类器。
其关键洞察在于：若两个混合集的特征分布存在差异，即使没有个体样本的真实标签，分类器也能
学习到区分信号和噪声的决策边界。

### 级联光子计数架构

```
输入波形
      │
      ▼
┌─────────────────┐
│  0PE vs ≥1PE    │──▶ 0PE（纯噪声）
└────────┬────────┘
         │ ≥1PE
         ▼
┌─────────────────┐
│  1PE vs ≥2PE    │──▶ 1PE
└────────┬────────┘
         │ ≥2PE
         ▼
        ...
         │
         ▼
┌─────────────────┐
│  9PE vs ≥10PE   │──▶ 9PE
└────────┬────────┘
         │ ≥10PE
         ▼
       ≥10PE
```

每一级均为独立训练的 CWoLa 二分类器。最终输出为 11 类的 PE 计数（0–10，其中 10 表示 ≥10 PE）。

---

## 使用方法

### 1. 生成模拟数据

```bash
python scripts/generate_data.py \
    --n_samples 600000 \
    --output_dir ./data/
```

### 2. 训练 CWoLa 二分类器

```bash
python scripts/train_cwola.py \
    --signal_file ./data/signal_train.txt \
    --noise_file ./data/noise_train.txt \
    --epochs 100 \
    --batch_size 128 \
    --output_dir ./output/cwola_2class/
```

### 3. 评估模型

```bash
python scripts/test_cwola.py \
    --test_samples ./data/test_waveforms.txt \
    --test_labels ./data/test_labels.txt \
    --model_weights ./output/cwola_2class/best_model_weights.weights.h5 \
    --threshold 0.5 \
    --output_dir ./output/eval/
```

### 4. 级联多光子计数

```bash
# 为每个 PE 级别训练独立二分类器
for k in 0 1 2 3 4 5 6 7 8 9; do
    python scripts/train_cwola.py \
        --signal_file ./data/signal_${k}pe.txt \
        --noise_file ./data/noise_${k}pe.txt \
        --output_dir ./output/cascade/model_${k}PE/
done

# 运行级联推理
python scripts/run_cascade.py \
    --test_samples ./data/test_waveforms.txt \
    --test_labels ./data/test_labels.txt \
    --model_dir ./output/cascade/ \
    --thresholds 0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5 \
    --output_dir ./output/cascade_eval/
```

---

## API 参考

### 模型

| 函数 | 说明 |
|------|------|
| `build_cnn_classifier(input_shape, filter_config, num_classes)` | 6 层 Conv1D 分类器 |
| `build_resnet50_1d(input_shape, num_classes)` | 1D ResNet50 基准模型 |

### 数据处理

| 函数 | 说明 |
|------|------|
| `load_waveforms(file_path)` | 从文本文件加载波形 |
| `load_labels(file_path)` | 加载电荷标签并计算总和 |
| `split_train_val(signal, noise, val_split)` | 合并、打乱、拆分训练/验证集 |
| `preprocess_test_data(waveforms, charges)` | 预处理测试波形 |

### 训练

| 函数 / 类 | 说明 |
|-----------|------|
| `build_optimizer(schedule, initial_lr, decay_steps)` | Adam + 余弦衰减 |
| `create_callbacks(output_dir)` | 标准回调函数集合 |
| `PlotLearningCurves` | 实时学习曲线回调 |
| `SaveWeightsEveryEpoch` | 每轮保存权重的回调 |

### 评估

| 函数 / 类 | 说明 |
|-----------|------|
| `compute_metrics(y_true, y_pred)` | 准确率、精确率、召回率、F1 |
| `threshold_predictions(probs, threshold)` | Softmax → 硬标签 |
| `CascadeInference(model_paths, thresholds)` | 多 PE 级联推理引擎 |

### 波形模拟

| 函数 | 说明 |
|------|------|
| `generate_spe_template()` | 解析单光子波形模板 |
| `apply_bilateral_filter(waveforms)` | 双边滤波去噪 |
| `compute_baseline_noise(waveforms)` | 噪声基底估计 |
| `generate_mc_dataset(spe_template, noise_std, ...)` | 蒙特卡洛数据集生成 |

---

## 依赖环境

- Python ≥ 3.8
- TensorFlow ≥ 2.11
- NumPy, SciPy, scikit-learn
- Matplotlib, Seaborn（可视化）
- OpenCV (`opencv-python`，可选——用于双边滤波）
- PyWavelets, h5py, pandas, PyYAML

一键安装所有依赖：

```bash
pip install -r requirements.txt
```

---

## 研究背景

光电倍增管（PMT）广泛应用于粒子物理实验（如 **JUNO** 实验）的光子探测。PMT 波形重建的
精度直接影响探测器的空间分辨率和能量分辨率。当多个光子在纳秒级时间窗口内到达时，分辨
单个光电子是核心难题。

传统方法依赖探测器先验知识；监督深度学习虽性能优越，但受限于真实数据中 ground-truth
光子信息的获取难度。CWoLaWaveRec 弥合了这一鸿沟——仅利用混合样本统计分布差异即可实现
接近全监督的性能，可立即应用于实际大型物理实验。

---

## 引用

若本工作对您的研究有帮助，请引用：

```bibtex
@article{CWoLaWaveRec2026,
  title     = {基于无标签分类的波形光子计数研究},
  journal   = {应用科学},
  doi       = {10.12677/CSA.2026.165167},
  year      = {2026}
}
```

**相关资源：**
- [JUNO 实验](https://www.juno.ihep.ac.cn/)
- CWoLa 理论：Cahn, R.N., Silvestrini, P. *"Supervised Classification from Mixed Samples"*, arXiv:1711.11553

---

## 许可

本项目采用 [MIT License](LICENSE) 开源协议——可自由用于学术和商业用途。
