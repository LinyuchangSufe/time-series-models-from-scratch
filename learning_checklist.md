# 时间序列大模型 12 周学习打卡手册

> 目标：从 Transformer 基础出发，进入 Time-Series Transformer、SSM、S4、Mamba 和 Time-Series Foundation Models，最终具备独立读论文、读源码、做实验和提出研究问题的能力。
>
> 建议投入：每周 8–10 小时  
> 总周期：12 周  
> 核心原则：**少看、多写、多跑、多总结。**

---

# 使用方式

每周按照下面顺序执行：

1. 完成理论学习
2. 完成代码实现
3. 完成实验
4. 阅读官方源码
5. 写本周总结
6. 回答“掌握度自测题”
7. 将答案发给 ChatGPT 做验收

每一周都建议保留：

- [ ] commit 记录
- [ ] 实验结果
- [ ] 学习笔记
- [ ] 失败实验
- [ ] 本周问题
- [ ] 自测题答案

---

# 总进度

- [ ] Week 0：实验环境与 baseline
- [ ] Week 1：Transformer / GPT 核心机制
- [ ] Week 2：第一个 Time-Series Transformer
- [ ] Week 3：PatchTST
- [ ] Week 4：iTransformer
- [ ] Week 5：经典 State Space Model
- [ ] Week 6：S4 / S4D
- [ ] Week 7：Mamba 数学与 Selective SSM
- [ ] Week 8：Mamba 时间序列实战
- [ ] Week 9：Time-Series Foundation Models
- [ ] Week 10：建立严格 Benchmark
- [ ] Week 11：完整项目
- [ ] Week 12：从学习者转向研究者

---

# Week 0 — 实验环境与 Baseline

## 本周目标

建立整个 12 周都会复用的实验框架。

建议项目结构：

```text
time-series-models-from-scratch/

01_transformer/
02_ts_transformer/
03_patchtst/
04_itransformer/
05_ssm/
06_s4/
07_mamba/
08_foundation_models/
09_benchmark/
notes/
results/
```

## 预计时间

8 小时以内。

## Checklist

### 环境

- [ ] 创建 GitHub repo
- [ ] 创建 Python 环境
- [ ] 安装 PyTorch
- [ ] 确认 CPU / GPU 可以正常训练
- [ ] 固定 random seed
- [ ] 建立 `requirements.txt`

### 数据

至少准备两个数据集：

- [ ] 一个公共 benchmark，例如 ETTh1 / ETTm1
- [ ] 一个自己熟悉的真实数据集

统一输入输出：

\[
X \in \mathbb{R}^{B \times L \times C}
\]

\[
Y \in \mathbb{R}^{B \times H \times C}
\]

建议第一版固定：

\[
L=96,\qquad H=96
\]

### Baseline

完成：

- [ ] Last Value
- [ ] Seasonal Naive
- [ ] Linear
- [ ] DLinear

### 工程

完成：

- [ ] `data_loader.py`
- [ ] `train.py`
- [ ] `evaluate.py`
- [ ] `metrics.py`
- [ ] `config.py`
- [ ] `results.csv`

## 本周必须产出

- [ ] 能训练 baseline 的统一脚本
- [ ] 至少一张预测曲线
- [ ] 一张结果表

结果表模板：

| Model | Lookback | Horizon | Params | MSE | MAE | Train Time |
|---|---:|---:|---:|---:|---:|---:|
| Last | 96 | 96 | 0 |  |  |  |
| Seasonal Naive | 96 | 96 | 0 |  |  |  |
| Linear | 96 | 96 |  |  |  |  |
| DLinear | 96 | 96 |  |  |  |  |

## 本周打卡

开始日期：

```text
YYYY-MM-DD
```

结束日期：

```text
YYYY-MM-DD
```

实际投入时间：

```text
__ 小时
```

完成度：

```text
__ %
```

本周最重要收获：

```text

```

本周最大问题：

```text

```

失败实验记录：

```text

```

## 掌握度自测

完成后回答：

### Q1

为什么时间序列数据通常不能随机 shuffle 后再拆 train / test？

```text

```

### Q2

Normalization 的均值和方差应该从哪些数据计算？为什么？

```text

```

### Q3

解释：

\[
[B,L,C]
\]

中 B、L、C 分别代表什么。

```text

```

### Q4

为什么必须保留 Naive / Linear 这种简单 baseline？

```text

```

### Q5

如果模型 MSE 很低，但未来数据被用于 normalization，这个结果可信吗？为什么？

```text

```

---

# Week 1 — Transformer / GPT 核心机制

## 本周目标

不追求完整 GPT，而是彻底理解 Transformer block。

必须掌握：

\[
X \rightarrow Q,K,V
\]

\[
Attention(Q,K,V)
\]

\[
Residual
\]

\[
LayerNorm
\]

\[
FFN
\]

以及：

- causal mask
- multi-head attention
- training vs inference
- KV cache

## 预计时间

8–10 小时。

## Checklist

### 理论

- [ ] 理解 Embedding
- [ ] 理解 Position Encoding / Position Embedding
- [ ] 理解 Q / K / V
- [ ] 手推一次 \(QK^T\)
- [ ] 理解 scale factor \(1/\sqrt{d_k}\)
- [ ] 理解 softmax
- [ ] 理解 causal mask
- [ ] 理解 multi-head attention
- [ ] 理解 residual connection
- [ ] 理解 LayerNorm
- [ ] 理解 FFN
- [ ] 理解 logits
- [ ] 理解 cross entropy
- [ ] 理解为什么推理时只使用最后一个位置预测下一个 token
- [ ] 理解 KV cache 为什么成立

### 代码

禁止直接调用：

```python
nn.MultiheadAttention
nn.Transformer
```

自己实现：

- [ ] `SelfAttention`
- [ ] `MultiHeadAttention`
- [ ] `MLP`
- [ ] `TransformerBlock`
- [ ] `TinyTransformer`

### 必做实验：Causal Mask

输入：

```text
1 2 3
```

保存：

```text
h1 h2 h3
```

再输入：

```text
1 2 3 4
```

检查：

- [ ] causal mask 开启时，旧位置 hidden state 不变
- [ ] 去掉 causal mask 后，旧位置 hidden state 发生变化

## 本周必须产出

```text
01_transformer/
    attention.py
    transformer.py
    inspect_attention.ipynb
```

Notebook 至少打印：

- [ ] X
- [ ] Q
- [ ] K
- [ ] V
- [ ] QKᵀ
- [ ] Mask
- [ ] Attention weights
- [ ] Attention output
- [ ] FFN output
- [ ] logits
- [ ] loss

## 本周打卡

实际投入：

```text
__ 小时
```

最难理解的部分：

```text

```

终于想通的部分：

```text

```

## 掌握度自测

### Q1

为什么：

\[
QK^T
\]

的结果是一个 token-token 关系矩阵？

```text

```

### Q2

为什么要除以：

\[
\sqrt{d_k}
\]

？

```text

```

### Q3

Causal Mask 数学上如何保证“未来 token 不影响过去 token”？

```text

```

### Q4

为什么加入新 token 后，第二层旧 token 的 KV 不需要重新计算？

```text

```

### Q5

FFN 为什么不负责 token 之间的信息交互？

```text

```

### Q6

训练时为什么可以一次并行计算所有位置，而推理时必须逐 token 生成？

```text

```

### Q7

为什么预测下一个 token 时只需要最后一个位置的 hidden state？

```text

```

### Q8

KV cache 节省了什么计算？它没有节省什么计算？

```text

```

---

# Week 2 — 第一个 Time-Series Transformer

## 本周目标

把 Transformer 从文本模型改造成 forecasting 模型。

从：

\[
token_i \rightarrow embedding
\]

变成：

\[
x_t \rightarrow W_ex_t+b
\]

## 预计时间

8–10 小时。

## Checklist

### 实现 Temporal Token Transformer

- [ ] 输入 `[B,L,C]`
- [ ] Linear embedding 到 `[B,L,D]`
- [ ] 加 position embedding
- [ ] Transformer Encoder
- [ ] Forecast head
- [ ] 输出 `[B,H,C]`

### 实现 Patch Transformer

设：

\[
L=96
\]

尝试：

- [ ] patch length = 16
- [ ] stride = 8

完成：

- [ ] patch 切分
- [ ] patch embedding
- [ ] Transformer encoder
- [ ] forecast head

### 比较

- [ ] Linear
- [ ] DLinear
- [ ] Temporal Transformer
- [ ] Patch Transformer

## 本周必须产出

```text
02_ts_transformer/
    ts_transformer.py
    patch_transformer.py
    experiment.ipynb
```

并记录各层 shape。

## 掌握度自测

### Q1

文本 Transformer 中 token 是离散词，时间序列 Transformer 中 token 可以是什么？

```text

```

### Q2

为什么时间序列 forecasting 的 encoder 不一定需要 causal mask？

```text

```

### Q3

Temporal token 和 Patch token 分别有什么优缺点？

```text

```

### Q4

为什么 patching 会减少 attention 长度？

```text

```

### Q5

假设：

\[
L=96,\quad P=16,\quad S=8
\]

大约有多少 patch？

```text

```

### Q6

把 `[B,L,C]` 送入 Transformer 前，必须先决定什么是 token。为什么这个决定很重要？

```text

```

---

# Week 3 — PatchTST

## 本周目标

理解 PatchTST 的两个核心思想：

1. Patching
2. Channel Independence

## 预计时间

8–10 小时。

## Checklist

### 论文

阅读：

- [ ] Abstract
- [ ] Figure 1
- [ ] Method
- [ ] Main experiments
- [ ] Ablation

### 源码

- [ ] 找到 patch 切分代码
- [ ] 找到 embedding
- [ ] 找到 channel-independent 处理
- [ ] 找到 Transformer encoder
- [ ] 找到 forecasting head

### 实验

Patch length：

- [ ] 8
- [ ] 16
- [ ] 32

Stride：

- [ ] 4
- [ ] 8
- [ ] 16

Lookback：

- [ ] 96
- [ ] 192
- [ ] 336

## 本周必须产出

```text
03_patchtst/
    patchtst_notes.md
    patchtst_ablation.csv
```

至少画：

- [ ] MSE vs patch length
- [ ] MSE vs lookback
- [ ] Train time vs number of patches

## 掌握度自测

### Q1

PatchTST 里一个 token 到底是什么？

```text

```

### Q2

为什么 patching 有可能帮助建模局部模式？

```text

```

### Q3

Channel Independence 是什么意思？

```text

```

### Q4

Channel Independence 牺牲了什么信息？

```text

```

### Q5

为什么 patch length 不能越大越好？

```text

```

### Q6

如果 stride 小于 patch length，会发生什么？

```text

```

---

# Week 4 — iTransformer

## 本周目标

理解“变量作为 token”。

## 预计时间

8 小时。

## Checklist

### 理论

- [ ] 理解 Temporal Token
- [ ] 理解 Patch Token
- [ ] 理解 Variate Token
- [ ] 理解 iTransformer 的 inverted representation

### 实验

比较：

- [ ] Vanilla Transformer
- [ ] PatchTST
- [ ] iTransformer

记录：

- [ ] MSE
- [ ] MAE
- [ ] Params
- [ ] GPU Memory
- [ ] Train sec / epoch

## 本周必须产出

写：

```text
what_is_a_token_in_timeseries.md
```

必须回答：

```text
Timestamp?
Patch?
Variable?
```

## 掌握度自测

### Q1

iTransformer 中每一个 token 代表什么？

```text

```

### Q2

Attention 建模的是时间依赖还是变量依赖？

```text

```

### Q3

对于高维 multivariate forecasting，为什么 variate token 可能更合理？

```text

```

### Q4

如果变量数 C 很大，attention complexity 会如何变化？

```text

```

### Q5

Temporal token、Patch token、Variate token 三种设计分别更适合什么数据？

```text

```

---

# Week 5 — 经典 State Space Model

## 本周目标

从经典状态空间模型进入现代 SSM。

核心：

\[
\dot h(t)=Ah(t)+Bx(t)
\]

\[
y(t)=Ch(t)+Dx(t)
\]

## 预计时间

10 小时。

## Checklist

### 推导

- [ ] 理解 continuous SSM
- [ ] 理解 hidden state
- [ ] 理解 A / B / C / D
- [ ] 推导 ZOH 离散化
- [ ] 得到 \(\bar A\)
- [ ] 得到 \(\bar B\)
- [ ] 写出离散 recurrence
- [ ] 展开前 4 个时间步
- [ ] 推出 convolution kernel

### 实现

NumPy 实现：

```python
class SimpleSSM:
    recurrence()
    convolution()
```

### 验证

- [ ] recurrence 输出
- [ ] convolution 输出
- [ ] 两者数值一致

## 本周必须产出

```text
05_ssm/
    ssm_from_scratch.ipynb
    simple_ssm.py
```

## 掌握度自测

### Q1

A、B、C、D 各自控制什么？

```text

```

### Q2

为什么 hidden state 可以理解成对过去信息的压缩？

```text

```

### Q3

为什么 LTI SSM 可以写成 convolution？

```text

```

### Q4

SSM 和 RNN 有什么相似和不同？

```text

```

### Q5

Transformer 是“回看历史”，SSM 是“维护状态”，这个区别意味着什么？

```text

```

---

# Week 6 — S4 / S4D

## 本周目标

理解为什么经典 SSM 需要结构化，为什么 S4 对长序列重要。

## 预计时间

10–12 小时。

## Checklist

### 理论

- [ ] 阅读 S4 Introduction
- [ ] 理解 long-range dependency 问题
- [ ] 理解普通 dense A 的困难
- [ ] 理解 structured A
- [ ] 理解 diagonal SSM
- [ ] 初步理解 HiPPO
- [ ] 初步理解 S4D

### 实现

- [ ] Diagonal SSM
- [ ] 长记忆 synthetic task
- [ ] 和 LSTM 比较
- [ ] 和 Transformer 比较

### 实验

序列长度：

- [ ] 128
- [ ] 512
- [ ] 1024
- [ ] 2048

记录：

- [ ] Accuracy / Loss
- [ ] Train time
- [ ] Memory

## 本周必须产出

```text
06_s4/
    diagonal_ssm.py
    long_memory_experiment.py
    s4_notes.md
```

## 掌握度自测

### Q1

为什么 A 是任意 dense matrix 时会比较难？

```text

```

### Q2

Diagonal SSM 做了什么简化？

```text

```

### Q3

S4 为什么特别强调 long sequence modeling？

```text

```

### Q4

为什么 SSM 的稳定性和 A 的谱性质有关？

```text

```

### Q5

你现在如何理解：

```text
Classic SSM → Structured SSM → S4 → S4D
```

```text

```

---

# Week 7 — Mamba 数学与 Selective SSM

## 本周目标

真正理解 Mamba 最核心的 innovation：

**selection mechanism**

## 预计时间

10 小时。

## Checklist

### 论文

阅读：

- [ ] Introduction
- [ ] Background
- [ ] Selection mechanism
- [ ] Selective SSM
- [ ] Hardware-aware scan

### 理论

传统：

\[
A,B,C,\Delta
\]

Mamba：

\[
B_t=B(x_t)
\]

\[
C_t=C(x_t)
\]

\[
\Delta_t=\Delta(x_t)
\]

理解：

- [ ] input-dependent B
- [ ] input-dependent C
- [ ] input-dependent Delta
- [ ] selective memory
- [ ] selective forgetting

### 实现

写 naive selective scan：

```python
for t in range(T):
    ...
```

- [ ] 不用 CUDA
- [ ] 不用 Triton
- [ ] 不用 fused kernel

### 实验

Selective Copy Task：

- [ ] Fixed SSM
- [ ] Selective SSM

## 本周必须产出

```text
07_mamba/
    selective_ssm.py
    selective_copy.ipynb
    mamba_math_notes.md
```

## 掌握度自测

### Q1

Mamba 为什么不能简单理解成“没有 attention 的 Transformer”？

```text

```

### Q2

传统 LTI SSM 的最大限制之一是什么？

```text

```

### Q3

为什么让 B、C、Delta 依赖输入能增强内容选择能力？

```text

```

### Q4

为什么 input dependence 后不能直接使用传统固定 convolution kernel？

```text

```

### Q5

Selective Scan 想解决什么问题？

```text

```

### Q6

Mamba 和记忆门控的 RNN / LSTM 有什么思想上的相似之处？

```text

```

---

# Week 8 — Mamba 时间序列实战

## 本周目标

把 Mamba 真正用于 forecasting。

## 预计时间

8–10 小时。

## Checklist

### 阅读官方实现

找到：

- [ ] in_proj
- [ ] Conv1D
- [ ] SSM
- [ ] selective scan
- [ ] gating
- [ ] out_proj

### 实现

完成：

```text
MambaForecaster
```

输入：

\[
[B,L,C]
\]

输出：

\[
[B,H,C]
\]

### 对比

- [ ] DLinear
- [ ] PatchTST
- [ ] iTransformer
- [ ] Mamba

### 效率实验

Lookback：

- [ ] 96
- [ ] 192
- [ ] 512
- [ ] 1024
- [ ] 2048

记录：

- [ ] Forward time
- [ ] Train time
- [ ] Peak GPU memory
- [ ] MSE
- [ ] MAE

## 本周必须产出

```text
08_mamba_ts/
    mamba_forecasting.py
    complexity_benchmark.py
    results.csv
```

## 掌握度自测

### Q1

Mamba 的复杂度相对于 sequence length 为什么更友好？

```text

```

### Q2

为什么“理论复杂度低”不意味着实际一定更快？

```text

```

### Q3

什么情况下 Mamba 的长上下文优势最容易体现？

```text

```

### Q4

Mamba 在短序列 forecasting 上一定会超过 Transformer 吗？为什么？

```text

```

### Q5

如果一个 forecasting 模型只把 Transformer 换成 Mamba，其余全部不变，你觉得这是否足够形成强论文？为什么？

```text

```

---

# Week 9 — Time-Series Foundation Models

## 本周目标

进入真正的时间序列大模型。

重点看：

- Chronos
- TimesFM

## 预计时间

10 小时。

## Checklist

### Chronos

- [ ] 理解 scaling
- [ ] 理解 quantization
- [ ] 理解 time-series tokenization
- [ ] 理解 cross entropy objective
- [ ] 理解 probabilistic sampling

### TimesFM

- [ ] 理解 patching
- [ ] 理解 pretraining
- [ ] 理解 context / horizon
- [ ] 理解 zero-shot forecasting

### Zero-shot 实验

比较：

- [ ] Naive
- [ ] DLinear
- [ ] PatchTST
- [ ] Mamba
- [ ] Chronos zero-shot
- [ ] TimesFM zero-shot

最好使用一个模型未专门 fine-tune 的真实数据集。

## 本周必须产出

```text
09_foundation_models/
    chronos_demo.ipynb
    timesfm_demo.ipynb
    zero_shot_benchmark.csv
```

## 掌握度自测

### Q1

为什么 Chronos 和 GPT 在形式上很像？

```text

```

### Q2

“时间序列大模型”的“大”主要体现在哪？

```text

```

### Q3

Zero-shot forecasting 和 supervised forecasting 有什么本质区别？

```text

```

### Q4

为什么 foundation model 的主要价值可能不是单数据集 SOTA？

```text

```

### Q5

什么是 domain generalization？

```text

```

---

# Week 10 — 严格 Benchmark

## 本周目标

停止学新模型，建立可靠实验标准。

## 预计时间

8 小时。

## Checklist

### 数据

- [ ] 固定 train / val / test
- [ ] 保证 normalization 无 leakage
- [ ] 保证 timestamp 无 leakage
- [ ] 保证 covariate 使用正确

### 统一设置

- [ ] 相同 lookback
- [ ] 相同 horizon
- [ ] 相同 split
- [ ] 相同 metric
- [ ] 相同 seed
- [ ] 多 seed 实验

### 指标

至少：

- [ ] MSE
- [ ] MAE
- [ ] sMAPE

如做概率预测：

- [ ] Pinball Loss
- [ ] Coverage
- [ ] CRPS

### 效率

- [ ] Params
- [ ] FLOPs（可选）
- [ ] Train time
- [ ] Inference time
- [ ] GPU memory

## 本周必须产出

```text
10_benchmark/
    benchmark.py
    evaluate.py
    benchmark_results.csv
```

## 掌握度自测

### Q1

为什么一次 train/test split 可能不足以支持强结论？

```text

```

### Q2

为什么必须报告多 seed？

```text

```

### Q3

MSE 和 MAE 分别偏好什么样的误差结构？

```text

```

### Q4

为什么某模型 MSE 更低，但推理延迟高 20 倍，不能简单说它“更好”？

```text

```

### Q5

一个可靠 benchmark 至少要控制哪些变量？

```text

```

---

# Week 11 — 完整项目

## 本周目标

做一个真正可以展示的完整项目。

## 预计时间

10–15 小时。

## 模型

至少比较：

- [ ] Seasonal Naive
- [ ] Linear / DLinear
- [ ] PatchTST
- [ ] iTransformer
- [ ] SSM / S4D
- [ ] Mamba
- [ ] Chronos 或 TimesFM

## 数据

选择：

```text
__________________________
```

选择理由：

```text

```

## 实验维度

### Horizon

- [ ] 24
- [ ] 96
- [ ] 192
- [ ] 336

### Lookback

- [ ] 96
- [ ] 192
- [ ] 512
- [ ] 1024

### Efficiency

- [ ] Params
- [ ] Train time
- [ ] Inference
- [ ] Memory

## 本周必须产出

一个完整报告：

```text
project_report.md
```

结构：

```text
1. Problem
2. Dataset
3. Models
4. Experimental Setup
5. Accuracy
6. Efficiency
7. Ablation
8. Failure Cases
9. Discussion
10. Conclusion
```

## 掌握度自测

### Q1

你当前数据集最主要的时序结构是什么？

```text

```

### Q2

哪个模型表现最好？你认为为什么？

```text

```

### Q3

哪个模型最失败？为什么？

```text

```

### Q4

随着 lookback 增大，模型表现发生什么变化？

```text

```

### Q5

模型性能瓶颈来自 tokenization、mixer、head、数据量还是 objective？

```text

```

### Q6

如果再给你两周，你最值得继续做哪个实验？

```text

```

---

# Week 12 — 从学习者转向研究者

## 本周目标

不再照着论文跑，而是提出自己的 hypothesis。

## 预计时间

8–10 小时。

## 选择研究方向

只能选一个。

### A. Tokenization

- [ ] timestamp
- [ ] patch
- [ ] variable

### B. Mixer

- [ ] Attention
- [ ] SSM
- [ ] Mamba

### C. Context Length

- [ ] 96
- [ ] 192
- [ ] 512
- [ ] 1024
- [ ] 2048

### D. Pretraining

- [ ] scratch
- [ ] pretrained

## 我的 hypothesis

```text

```

## 为什么我认为它成立

```text

```

## 实验设计

### Independent variable

```text

```

### Controlled variables

```text

```

### Dataset

```text

```

### Metrics

```text

```

### Expected result

```text

```

### Failure condition

```text

```

## 最终产出

写一个 mini-paper：

```text
Abstract
Problem
Hypothesis
Related Work
Method
Dataset
Experimental Setup
Results
Ablation
Failure Cases
Conclusion
```

建议：

```text
5–8 pages
```

## 最终验收问题

### Q1

一个新时间序列模型出现时，你会如何拆解它？

```text

```

### Q2

你如何判断论文真正创新的是 tokenization、mixer、objective 还是 pretraining？

```text

```

### Q3

Transformer 和 SSM 对“历史信息”的处理方式有什么根本区别？

```text

```

### Q4

PatchTST、iTransformer、Mamba 分别改变了哪一个核心建模假设？

```text

```

### Q5

Time-Series Foundation Model 和普通 forecasting model 最大区别是什么？

```text

```

### Q6

你现在最想研究的时间序列大模型问题是什么？

```text

```

---

# 每周固定学习日志模板

每周复制一次：

```markdown
## Week X Review

### 日期

开始：
结束：

### 时间投入

总计：
理论：
Coding：
实验：
源码：
总结：

### 本周完成任务

- [ ]
- [ ]
- [ ]

### 本周最重要的 3 个知识点

1.
2.
3.

### 本周最有价值的实验

实验：

结果：

结论：

### 本周失败实验

问题：

原因：

下一步：

### 本周最难的问题

问题：

我的当前理解：

### 本周代码

Commit：

### 本周论文

1.
2.

### 下周之前必须补的知识

- [ ]
- [ ]

### 自评分

理论理解：__/10  
Coding：__/10  
实验能力：__/10  
论文阅读：__/10  
独立分析：__/10
```

---

# 论文阅读固定模板

以后每读一个模型，都填写：

```markdown
# Paper Review

## Paper

标题：

## Problem

它试图解决什么问题？

## Input

输入 shape 是什么？

## Token

一个 token 是什么？

## Embedding

怎么 embedding？

## Mixer

Attention / Conv / SSM / Mamba / 其他？

## Information Flow

信息沿 time、patch、variable 还是其他维度交互？

## Complexity

对 sequence length 的时间复杂度：

内存复杂度：

## Output

Point forecast / Probabilistic forecast？

## Loss

MSE / MAE / CE / NLL / Quantile / 其他？

## Innovation

一句话描述真正创新：

## Ablation

什么组件真正贡献最大？

## Weakness

它最可能在哪些场景失败？

## My Idea

如果让我改，我会：
```

---

# 模型拆解固定模板

看到任何新模型，先填：

| 问题 | 回答 |
|---|---|
| 输入 shape | |
| Token 是什么 | |
| Embedding | |
| Position information | |
| Mixer | |
| 信息交互维度 | |
| 是否 causal | |
| Sequence complexity | |
| Output head | |
| Training objective | |
| Normalization | |
| 参数量 | |
| 最大创新 | |
| 最大代价 | |
| 最值得做的 ablation | |

---

# 最终能力 Checklist

12 周后检查：

## Transformer

- [ ] 能手写 Attention
- [ ] 能解释 Q/K/V
- [ ] 能解释 causal mask
- [ ] 能解释 multi-head
- [ ] 能解释 KV cache
- [ ] 能解释 residual 和 LayerNorm

## Time-Series Transformer

- [ ] 能实现 Temporal Transformer
- [ ] 能实现 Patch Transformer
- [ ] 能解释 PatchTST
- [ ] 能解释 iTransformer
- [ ] 能判断 tokenization 是否合理

## SSM

- [ ] 能写经典状态空间方程
- [ ] 能连续到离散
- [ ] 能 recurrence 展开
- [ ] 能推 convolution kernel
- [ ] 能实现 diagonal SSM

## Mamba

- [ ] 能解释 selective SSM
- [ ] 能实现 naive selective scan
- [ ] 能解释为什么 input dependence 重要
- [ ] 能解释为什么需要 hardware-aware scan
- [ ] 能用于 forecasting

## TS Foundation Model

- [ ] 理解 Chronos
- [ ] 理解 TimesFM
- [ ] 理解 zero-shot forecasting
- [ ] 理解 pretraining 的意义
- [ ] 能做简单 zero-shot benchmark

## Research

- [ ] 能严格设计 benchmark
- [ ] 能防止 leakage
- [ ] 能做 ablation
- [ ] 能分析 failure case
- [ ] 能提出 hypothesis
- [ ] 能写 mini-paper

---

# 推荐参考资源

## Transformer / GPT

- Karpathy — `build-nanogpt`
- Karpathy — `minGPT`
- Jay Mody — `picoGPT`
- Sebastian Raschka — `LLMs-from-scratch`

## Time-Series Transformer

- PatchTST
- iTransformer
- THUML Time-Series-Library

## SSM

- S4
- S4D
- HiPPO

## Mamba

- Mamba
- Mamba-2
- state-spaces/mamba

## Time-Series Foundation Models

- Chronos
- TimesFM
- Moirai / Uni2TS

---

# 一个规则

如果某一周出现下面任意情况：

- 公式看懂但不会写代码
- 代码能跑但不知道 tensor shape
- 跑出了数字但无法解释原因
- 模型比 baseline 好但不知道为什么
- 论文读完后不知道 token 是什么

那么：

> **本周不算完成。**

真正的完成标准是：

\[
\boxed{
能解释 + 能实现 + 能实验 + 能分析
}
\]

---

# 学习状态总记录

| Week | 完成 | 时间 | 自评分 | 最大收获 | 最大问题 |
|---|---|---:|---:|---|---|
| 0 | ☐ | | /10 | | |
| 1 | ☐ | | /10 | | |
| 2 | ☐ | | /10 | | |
| 3 | ☐ | | /10 | | |
| 4 | ☐ | | /10 | | |
| 5 | ☐ | | /10 | | |
| 6 | ☐ | | /10 | | |
| 7 | ☐ | | /10 | | |
| 8 | ☐ | | /10 | | |
| 9 | ☐ | | /10 | | |
| 10 | ☐ | | /10 | | |
| 11 | ☐ | | /10 | | |
| 12 | ☐ | | /10 | | |

---

# 最终一句话

这 12 周的目标不是“学过很多模型”，而是最终形成自己的判断框架：

\[
\boxed{
Data
\rightarrow
Tokenization
\rightarrow
Embedding
\rightarrow
Mixer
\rightarrow
Head
\rightarrow
Objective
\rightarrow
Evaluation
}
\]

以后看到任何 Time-Series Transformer、SSM、Mamba 或 Foundation Model，都可以放进这个框架里拆解。
