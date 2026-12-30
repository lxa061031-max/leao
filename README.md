# CNN–SE–LSTM for automatic modulation recognition
本仓库整理的是课题论文与答辩使用的 CNN–SE–LSTM 六分类模型，包含模型定义、原训练流程、CNN/CNN-LSTM/ResNet 对比及三因素消融。
## 文件
- `model.py`：便于阅读和导入的 Proposed 模型；四个类逐字摘自原代码。
- `main.py`：原始汇总代码，包含数据处理、模型、训练、评估、续跑、对比及消融；内容与已使用的源文件完全相同。
- `requirements.txt`：原实验依赖声明，不包含 Streamlit，也不打包 Python/Conda 环境。
- `docs/MODEL.md`：结构、张量维度、RMS 公式和参数量来源。
- `docs/architecture_record.json`：已有实验中保存的结构记录；不是本次重新运行的结果。
- `source_manifest.json`：代码来源与 SHA-256 核对记录。
- `data/README.md`：数据要求。
## 模型
```text
I/Q [B,2,128] → 逐样本复数 RMS 归一化
→ reshape [B,1,128,2]
→ Conv2d(1,32,3×3) + BN + ReLU + MaxPool(2×1)
→ Conv2d(32,64,5×1) + BN + ReLU + MaxPool(2×1)
→ Conv2d(64,128,3×1) + BN + ReLU
→ SE(128→8→128)
→ reshape [B,32,256]
→ LSTM(input=256, hidden=128)，取最后隐藏状态
→ Linear(128,128) + ReLU + Dropout(0.5)
→ Linear(128,6)，输出 logits
```
SE 仅在第三个卷积块之后。卷积是串行的不同核尺寸。
训练使用 logits 与 CrossEntropyLoss；推理需要概率时再用 Softmax。
已有实验结构记录的参数量为 **252,878**。
## 数据范围
使用原项目的 `RML2016.10b_paper6.mat` 六分类文件。
类别顺序固定为 `BPSK, QPSK, 8PSK, QAM16, QAM64, CPFSK`。
原始 MAT 需包含 `X=[2,128,1,N]`、`labelNames`、`sampleSNR`。
训练覆盖文件内全部 SNR，按“类别×SNR”分层 70%/20%/10%；训练与划分种子均为 2。
10 dB 数据表仅筛选固定测试集中恰好 10 dB 的样本。
MAT、权重、测试结果与恢复检查点本次不放入代码仓库，没有附带模拟数据。
## 使用
新环境需要自行安装与你的设备匹配的 PyTorch，再安装 requirements.txt 中的依赖。
以下命令供使用者主动运行，本次整理没有执行这些实验。
只训练 Proposed：
```bash
python main.py --dataset "data/RML2016.10b_paper6.mat" --models proposed
```
四个对比模型：

```bash
python main.py --dataset "data/RML2016.10b_paper6.mat" --models cnn cnn_lstm resnet proposed
```

为完整消融先运行主实验六组：

```bash
python main.py --dataset "data/RML2016.10b_paper6.mat" --models cnn cnn_lstm resnet proposed no_se pool_mlp
```
记录控制台打印的 `RESULTS` 目录，再补齐剩余五组消融：

```bash
python main.py --factorial-ablation --source-run "results/实际主实验目录"
```
`mabc` 的三位依次表示不同卷积核尺寸配置、SE、LSTM：0 关闭、1 开启。m111 为完整模型；m101、m110、m111 分别复用 no_se、pool_mlp、proposed，剩余五组由消融入口生成。
关闭不同核尺寸配置时，第二层时间核由 5 改为 3，并不删除卷积主干。
关闭 LSTM 时使用时间均值池化＋MLP，仍有可训练分类特征。
完整轮次中断续跑：
```bash
python main.py --resume "results/实际主实验目录" --models proposed
```
续跑会核对源码逻辑、环境、数据 SHA-256 和划分；必须有 latest_checkpoint.pt。
## 训练条件与指标
| 项目 | 答辩版设置 |
|---|---|
| Batch size | 64 |
| Epochs | 固定 100，无早停 |
| Optimizer | Adam，lr=0.001，weight_decay=0 |
| LR scheduler | ReduceLROnPlateau，factor=0.1，patience=5，min_lr=1e-6；其他项沿用 PyTorch 默认 |
| 权重选择 | 验证 Loss 比当前最佳降低超过 1e-6 时更新最佳权重 |
| 精度 | FP32，未开启 AMP |
| 额外加噪增强 | 无 |
| 预处理 | 逐样本复数 RMS，不减 DC |

保存 Accuracy、Macro-Precision/Recall/F1、各 SNR 指标、混淆矩阵、测试预测和计算开销。
FLOPs 仅估算 Conv/Linear/LSTM 的主要密集乘加（1 MAC=2 FLOPs），不代表所有底层算子。
准确率分布图若使用 Bootstrap，分布来自固定测试预测重采样，不代表多随机种子训练稳定性。
## 只导入模型
```python
from model import build_proposed
model = build_proposed()  # 原六分类模型
```
上述模型自身不重复做 RMS；输入前应遵守相同的预处理。需要更多类别时不能直接沿用旧六分类权重；本仓库不自动适配或重新标注数据。

