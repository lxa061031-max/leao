# 答辩版结构与张量尺寸

输入先按每条 128 点 I/Q 信号的共同复数 RMS 归一化：

```math
s = max(sqrt((1/128) * sum_n (I[n]^2 + Q[n]^2)), 10^{-6})
```

I 和 Q 同时除以 s，不分别标准化、不减均值、不额外加噪。模型的 forward 接收归一化后的 [B,2,128]。

| 操作 | 输出形状 |
|---|---|
| 输入 | B×2×128 |
| transpose + unsqueeze | B×1×128×2 |
| Conv1 1→32, k=3×3, same; BN, ReLU | B×32×128×2 |
| MaxPool k=s=2×1 | B×32×64×2 |
| Conv2 32→64, k=5×1, same; BN, ReLU | B×64×64×2 |
| MaxPool k=s=2×1 | B×64×32×2 |
| Conv3 64→128, k=3×1, same; BN, ReLU | B×128×32×2 |
| SE GAP（仅生成权重） | B×128×1×1 |
| SE FC 128→8→128, ReLU, Sigmoid | B×128 |
| SE 通道缩放 | B×128×32×2 |
| permute / reshape | B×32×256 |
| 单层单向 LSTM(256,128)，最后隐藏状态 | B×128 |
| FC128→128, ReLU, Dropout0.5 | B×128 |
| FC128→6 | B×6 logits |

卷积步长均为 1。SE 的全局池化不压缩主特征分支的时间维。
参数量 252,878 来自随附原实验 architecture_record.json；不是本次新测量。
model.py 中四个类的 AST 与原 main.py 相同；工厂与原 build_model('proposed') 的构造流程一致。
