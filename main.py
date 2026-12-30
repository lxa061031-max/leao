"""组会汇总版：模型、训练、续跑、数据表和准确率图全部在本文件。

只在你执行本文件时运行。固定训练种子2、划分种子2；不自动读取旧实验结果。
章节：1配置与保存  2数据  3模型  4训练与续跑  5计算开销  6结果与绘图。
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import platform
import random
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.io import loadmat
import sklearn
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


# ==================== 1. 统一配置与文件保存 ====================
@dataclass
class Config:
    dataset: str = r"C:\Users\ASUS\Downloads\aa\aa\data\RML2016.10b_paper6.mat"
    seed: int = 2
    split_seed: int = 2
    epochs: int = 100
    batch_size: int = 64
    learning_rate: float = 1e-3
    scheduler_patience: int = 5
    scheduler_factor: float = 0.1
    minimum_lr: float = 1e-6
    train_eval_every: int = 5
    num_workers: int = 0


CLASSES = ("BPSK", "QPSK", "8PSK", "QAM16", "QAM64", "CPFSK")
COMPARISONS = ("cnn", "cnn_lstm", "resnet", "proposed")
ABLATIONS = ("proposed", "no_se", "pool_mlp")
MODEL_NAMES = (*COMPARISONS, "no_se", "pool_mlp")
LABELS = dict(zip(MODEL_NAMES, (
    "CNN", "CNN-LSTM", "ResNet", "Proposed",
    "Proposed (No SE)", "Proposed (Pool-MLP)",
)))
BOOTSTRAP_REPEATS = 1000
_LOCK_WARNED: set[str] = set()


def save_json(path: Path, value) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     suffix=".tmp", delete=False) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        temporary = Path(handle.name)
    temporary.replace(path)


def save_csv(path: Path, rows: list[dict], fields=None) -> None:
    """Excel占用CSV时另存快照，不让已经保存检查点的训练因此退出。"""
    fields = fields or (list(rows[0]) if rows else [])
    with tempfile.NamedTemporaryFile("w", encoding="utf-8-sig", newline="",
                                     dir=path.parent, suffix=".tmp", delete=False) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        temporary = Path(handle.name)
    try:
        temporary.replace(path)
    except PermissionError:
        fallback = path.with_name(path.stem + "_" + temporary.stem + ".csv")
        temporary.replace(fallback)
        if str(path) not in _LOCK_WARNED:
            print(f"CSV被占用，快照保存到：{fallback}", flush=True)
            _LOCK_WARNED.add(str(path))


def save_checkpoint(path: Path, value: dict) -> None:
    """文件流写入支持中文路径；完整写入并关闭后，才替换上一个检查点。"""
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, suffix=".tmp",
                                     delete=False) as handle:
        torch.save(value, handle)
        temporary = Path(handle.name)
    temporary.replace(path)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def code_signature() -> str:
    # 纯空行、空格和注释不影响AST。改变缩进逻辑、参数、结构仍会阻止续跑。
    source = Path(__file__).read_text(encoding="utf-8-sig")
    tree = ast.dump(ast.parse(source), include_attributes=False)
    return hashlib.sha256(tree.encode("utf-8")).hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def environment(device: torch.device) -> dict:
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__), "numpy": np.__version__,
        "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "cuda": torch.version.cuda, "cpu_threads": torch.get_num_threads(),
        "cudnn": torch.backends.cudnn.version(),
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
    }


# ==================== 2. 当前MAT数据、RMS归一化、固定划分 ====================
def matlab_text(value) -> str:
    while isinstance(value, np.ndarray) and value.size == 1:
        value = value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        return "".join(matlab_text(part) for part in value.ravel())
    return str(value)


def load_data(cfg: Config):
    data = loadmat(cfg.dataset, variable_names=["X", "labelNames", "sampleSNR"])
    if not {"X", "labelNames", "sampleSNR"}.issubset(data):
        raise ValueError("MAT必须包含X、labelNames、sampleSNR。")
    raw = np.asarray(data["X"])
    if raw.ndim != 4 or raw.shape[:3] != (2, 128, 1) or np.iscomplexobj(raw):
        raise ValueError(f"要求实数I/Q数组X=[2,128,1,N]，实际为{raw.shape}")
    if not np.isfinite(raw).all():
        raise ValueError("X包含NaN或Inf。")
    x = raw[:, :, 0, :].transpose(2, 0, 1).astype(np.float32, copy=True)
    aliases = {"16QAM": "QAM16", "64QAM": "QAM64"}
    labels = [matlab_text(v).strip().upper() for v in data["labelNames"].ravel()]
    labels = [aliases.get(label, label) for label in labels]
    if set(labels) != set(CLASSES):
        raise ValueError(f"本汇总版要求当前六分类标签：{CLASSES}；不自动把FSK改为CPFSK。")
    y = np.asarray([CLASSES.index(label) for label in labels], dtype=np.int64)
    source_snr = np.asarray(data["sampleSNR"]).ravel()
    if not np.isfinite(source_snr).all() or not np.all(source_snr == np.round(source_snr)):
        raise ValueError("sampleSNR必须是有限的整数dB值。")
    snr = source_snr.astype(np.int64)
    if not len(x) or not (len(x) == len(y) == len(snr)):
        raise ValueError("样本、标签、SNR数量不一致。")
    if not np.isfinite(x).all() or np.any(np.sum(x * x, axis=(1, 2), dtype=np.float64) <= 1e-12):
        raise ValueError("转换后的输入包含非有限值或零能量样本。")

    # 与原诊断脚本相同的class×SNR分层70/20/10划分。
    rng = np.random.default_rng(cfg.split_seed)
    parts = [[], [], []]
    for class_id in np.unique(y):
        for level in np.unique(snr):
            ids = np.flatnonzero((y == class_id) & (snr == level))
            rng.shuffle(ids)
            if len(ids) < 10:
                raise ValueError(f"class={class_id}, SNR={level}的样本不足10个。")
            a, b = int(0.7 * len(ids)), int(0.7 * len(ids)) + int(0.2 * len(ids))
            for part, subset in zip(parts, (ids[:a], ids[a:b], ids[b:])):
                part.append(subset)
    split = tuple(np.concatenate(part) for part in parts)
    for ids in split:
        rng.shuffle(ids)
    if len(np.unique(np.concatenate(split))) != len(x):
        raise ValueError("划分存在重叠或遗漏。")

    # 只拦截标签冲突/跨集合的完全重复波形；不修改或重新标注数据。
    membership = np.empty(len(x), dtype=np.int8)
    for subset_id, ids in enumerate(split):
        membership[ids] = subset_id
    seen = {}
    for index, sample in enumerate(x):
        digest = hashlib.sha256(np.ascontiguousarray(sample).tobytes()).digest()
        first = seen.setdefault(digest, index)
        if first != index and (y[first] != y[index] or membership[first] != membership[index]):
            raise ValueError(f"发现跨集合或标签冲突的完全重复波形：{first}, {index}。")

    # 每段信号使用共同复数RMS，不减去DC，不添加额外噪声。
    rms = np.sqrt(np.mean(x[:, 0] ** 2 + x[:, 1] ** 2, axis=1))[:, None, None]
    if not np.isfinite(rms).all():
        raise ValueError("输入能量计算溢出，停止归一化。")
    x = x / np.maximum(rms, 1e-6)
    return x, y, snr, split


class SignalDataset(Dataset):
    def __init__(self, tensors, indices):
        self.x, self.y, self.snr = tensors
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        i = int(self.indices[item])
        return self.x[i], self.y[i], self.snr[i], i


def make_loaders(tensors, split, cfg: Config, device):
    names = ("train", "train_eval", "validation", "test")
    subsets = (split[0], split[0], split[1], split[2])
    return {
        name: DataLoader(
            SignalDataset(tensors, ids), batch_size=cfg.batch_size,
            shuffle=name == "train", num_workers=cfg.num_workers,
            pin_memory=device.type == "cuda",
            generator=torch.Generator().manual_seed(cfg.seed + 100 * offset),
        )
        for offset, (name, ids) in enumerate(zip(names, subsets))
    }


# ==================== 3. 四个对比模型与两个消融模型 ====================
class CNN(nn.Module):
    """沿用原项目ClassicCNN：三层Conv1d + 全局平均池化 + 小分类头。"""
    def __init__(self, classes=6):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, 64, 7, padding=3, bias=False), nn.BatchNorm1d(64),
            nn.ReLU(inplace=True), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2, bias=False), nn.BatchNorm1d(128),
            nn.ReLU(inplace=True), nn.MaxPool1d(2),
            nn.Conv1d(128, 256, 3, padding=1, bias=False), nn.BatchNorm1d(256),
            nn.ReLU(inplace=True), nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(256, 128), nn.ReLU(inplace=True),
            nn.Dropout(0.5), nn.Linear(128, classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class CNNLSTM(nn.Module):
    """与已运行CNN-LSTM相同：2→64→128，LSTM(128,128)。"""
    def __init__(self, classes=6):
        super().__init__()
        self.convolution = nn.Sequential(
            nn.Conv1d(2, 64, 7, padding=3, bias=False), nn.BatchNorm1d(64),
            nn.ReLU(inplace=True), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2, bias=False), nn.BatchNorm1d(128),
            nn.ReLU(inplace=True), nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(128, 128, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(inplace=True),
            nn.Dropout(0.5), nn.Linear(128, classes),
        )

    def forward(self, x):
        _, (hidden, _) = self.lstm(self.convolution(x).transpose(1, 2))
        return self.classifier(hidden[-1])


class ResidualBlock(nn.Module):
    def __init__(self, inputs, channels, stride=1):
        super().__init__()
        self.transform = nn.Sequential(
            nn.Conv1d(inputs, channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm1d(channels), nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.skip = (
            nn.Sequential(nn.Conv1d(inputs, channels, 1, stride=stride, bias=False),
                          nn.BatchNorm1d(channels))
            if stride != 1 or inputs != channels else nn.Identity()
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.activation(self.transform(x) + self.skip(x))


class ResNet18(nn.Module):
    """沿用已运行的一维ResNet-18：[2,2,2,2]块，64/128/256/512通道。"""
    def __init__(self, classes=6):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.MaxPool1d(3, stride=2, padding=1),
        )
        self.stage1 = self.stage(64, 64, 1)
        self.stage2 = self.stage(64, 128, 2)
        self.stage3 = self.stage(128, 256, 2)
        self.stage4 = self.stage(256, 512, 2)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(512, classes))
        for layer in self.modules():
            if isinstance(layer, nn.Conv1d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(layer, nn.BatchNorm1d):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)

    @staticmethod
    def stage(inputs, channels, stride):
        return nn.Sequential(ResidualBlock(inputs, channels, stride),
                             ResidualBlock(channels, channels))

    def forward(self, x):
        x = self.stage4(self.stage3(self.stage2(self.stage1(self.stem(x)))))
        return self.classifier(self.global_pool(x))


class ConvBlock(nn.Module):
    def __init__(self, inputs, channels, kernel, pool):
        super().__init__()
        layers = [nn.Conv2d(inputs, channels, kernel, stride=1, padding="same"),
                  nn.BatchNorm2d(channels), nn.ReLU(inplace=True)]
        if pool:
            layers.append(nn.MaxPool2d((2, 1), stride=(2, 1)))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class SEBlock(nn.Module):
    def __init__(self, channels=128):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gate = nn.Sequential(
            nn.Flatten(), nn.Linear(channels, channels // 16), nn.ReLU(inplace=True),
            nn.Linear(channels // 16, channels), nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.gate(self.pool(x)).view(x.shape[0], x.shape[1], 1, 1)


class PaperCNN(nn.Module):
    """原串行主干；工厂函数将原FC头替换为已经验证的序列读出头。"""
    def __init__(self, classes=6):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 32, (3, 3), True), ConvBlock(32, 64, (5, 1), True),
            ConvBlock(64, 128, (3, 1), False),
        )
        self.se = SEBlock(128)
        # 保留旧脚本的初始化顺序。此临时FC头随后替换，不进入最终模型参数。
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(8192, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.5), nn.Linear(256, classes),
        )

    def forward(self, x):
        x = self.features(x.transpose(1, 2).unsqueeze(1))  # [B,128,32,2]
        return self.classifier(self.se(x))


class TemporalHead(nn.Module):
    def __init__(self, use_lstm, classes=6):
        super().__init__()
        self.use_lstm = use_lstm
        # 与旧版相同的初始化顺序，保证读出对照共享主干与最终分类器初值。
        pool = nn.Sequential(nn.Linear(256, 512), nn.ReLU(inplace=True),
                             nn.Linear(512, 128), nn.ReLU(inplace=True))
        lstm = nn.LSTM(256, 128, num_layers=1, batch_first=True,
                       bidirectional=False, dropout=0.0)
        self.readout = lstm if use_lstm else pool
        self.output_classifier = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(inplace=True),
            nn.Dropout(0.5), nn.Linear(128, classes),
        )

    def forward(self, x):
        sequence = x.permute(0, 2, 1, 3).reshape(x.shape[0], 32, 256)
        if self.use_lstm:
            _, (hidden, _) = self.readout(sequence)
            representation = hidden[-1]
        else:
            representation = self.readout(sequence.mean(dim=1))
        return self.output_classifier(representation)


def build_model(name):
    if name in ("cnn", "cnn_lstm", "resnet"):
        return {"cnn": CNN, "cnn_lstm": CNNLSTM, "resnet": ResNet18}[name]()
    model = PaperCNN()
    model.classifier = TemporalHead(use_lstm=name != "pool_mlp")
    if name == "no_se":
        # 在初始化之后移除SE，其余共享层初值和构造后的RNG均与Proposed相同。
        model.se = nn.Identity()
    return model


# ==================== 4. 共用训练、评估与完整续跑 ====================
def classification_metrics(truth, prediction):
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, prediction, labels=np.arange(len(CLASSES)), average="macro", zero_division=0,
    )
    return {"accuracy": float(np.mean(truth == prediction)),
            "precision": float(precision), "recall": float(recall), "f1": float(f1)}


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    loss_sum = 0.0
    pieces = [[], [], [], []]
    for inputs, targets, snr, indices in loader:
        logits = model(inputs.to(device, non_blocking=True))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("出现非有限logits，请先排查输入与训练。")
        loss_sum += nn.functional.cross_entropy(
            logits, targets.to(device, non_blocking=True), reduction="sum").item()
        for collection, value in zip(pieces, (targets.numpy(), logits.argmax(1).cpu().numpy(),
                                              snr.numpy(), indices.numpy())):
            collection.append(value)
    truth, prediction, snr, indices = [np.concatenate(p) for p in pieces]
    metrics = {"loss": loss_sum / len(truth), **classification_metrics(truth, prediction)}
    qam = np.isin(truth, (CLASSES.index("QAM16"), CLASSES.index("QAM64")))
    for tag, mask in (("all", np.ones(len(truth), dtype=bool)),
                      ("snr10", snr == 10), ("high", snr >= 10)):
        metrics[f"qam_{tag}_accuracy"] = float(np.mean(truth[qam & mask] == prediction[qam & mask])) if (qam & mask).any() else None
        for label in ("QAM16", "QAM64"):
            subset = mask & (truth == CLASSES.index(label))
            metrics[f"{label}_{tag}_recall"] = float(np.mean(prediction[subset] == CLASSES.index(label))) if subset.any() else None
    return metrics, {"truth": truth, "prediction": prediction, "snr": snr, "indices": indices}


def train_epoch(model, loader, optimizer, device):
    model.train()
    loss_sum, correct, count = 0.0, 0, 0
    for inputs, targets, _, _ in loader:
        inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = nn.functional.cross_entropy(logits, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("训练损失非有限，请检查数据和学习率。")
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(targets)
        correct += int((logits.argmax(1) == targets).sum().item())
        count += len(targets)
    return loss_sum / count, correct / count


def capture_rng(loaders):
    state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (state[0], state[1].tolist(), state[2], state[3], state[4]),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "loaders": {name: loader.generator.get_state() for name, loader in loaders.items()},
    }


def restore_rng(state, loaders):
    random.setstate(state["python"])
    name, keys, position, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state["cpu"].cpu())
    if state["cuda"]:
        if not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count():
            raise RuntimeError("续跑CUDA设备数量不同，请使用原环境。")
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])
    for name, loader in loaders.items():
        loader.generator.set_state(state["loaders"][name].cpu())


def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def train_model(name, root, tensors, split, cfg, device, model_factory=None):
    out = root / name
    out.mkdir(exist_ok=True)
    if (out / "summary.json").is_file():
        completed = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        if (completed["model"], completed["seed"], completed["completed_epochs"]) != (name, 2, cfg.epochs):
            raise ValueError(f"{name}的完成记录与本次配置不一致。")
        print(f"SKIP completed: {name}/seed2", flush=True)
        return
    set_seed(cfg.seed)
    model = (model_factory or build_model)(name).to(device)
    loaders = make_loaders(tensors, split, cfg, device)
    model.eval()
    with torch.inference_mode():
        if tuple(model(torch.zeros(2, 2, 128, device=device)).shape) != (2, len(CLASSES)):
            raise ValueError("模型输出形状错误。")
    save_json(out / "architecture.json", {
        "model": name, "parameter_count": sum(p.numel() for p in model.parameters()),
        "structure": str(model),
    })
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=cfg.scheduler_factor, patience=cfg.scheduler_patience,
        min_lr=cfg.minimum_lr,
    )
    start, best_loss, best_epoch, history = 1, float("inf"), 0, []
    best_state, previous_seconds, peak_bytes = None, 0.0, 0
    checkpoint = out / "latest_checkpoint.pt"
    if checkpoint.is_file():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["model_name"] != name:
            raise ValueError("检查点模型名不一致。")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler.load_state_dict(saved["scheduler_state"])
        start, history = saved["epoch"] + 1, saved["history"]
        if len(history) != start - 1 or history[-1]["epoch"] != start - 1:
            raise ValueError("检查点轮次与日志不一致。")
        best_loss, best_epoch, best_state = saved["best_loss"], saved["best_epoch"], saved["best_state"]
        previous_seconds, peak_bytes = saved["training_seconds"], saved["peak_bytes"]
        restore_rng(saved["rng"], loaders)
        del saved
        print(f"RESUME {name}/seed2: next epoch={start}", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for epoch in range(start, cfg.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        train_loss, train_accuracy = train_epoch(model, loaders["train"], optimizer, device)
        validation, _ = evaluate(model, loaders["validation"], device)
        train_eval = {}
        if epoch == 1 or epoch % cfg.train_eval_every == 0 or epoch == cfg.epochs:
            train_eval, _ = evaluate(model, loaders["train_eval"], device)
        history.append({
            "epoch": epoch, "lr": lr, "train_loss": train_loss, "train_accuracy": train_accuracy,
            "train_eval_loss": train_eval.get("loss"), "train_eval_accuracy": train_eval.get("accuracy"),
            **{"validation_" + key: value for key, value in validation.items()},
        })
        if validation["loss"] < best_loss - 1e-6:
            best_loss, best_epoch, best_state = validation["loss"], epoch, cpu_state(model)
        scheduler.step(validation["loss"])
        if device.type == "cuda":
            peak_bytes = max(peak_bytes, torch.cuda.max_memory_allocated(device))
        save_checkpoint(checkpoint, {
            "model_name": name, "epoch": epoch, "model_state": cpu_state(model),
            "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
            "best_loss": best_loss, "best_epoch": best_epoch, "best_state": best_state,
            "history": history, "rng": capture_rng(loaders), "peak_bytes": peak_bytes,
            "training_seconds": previous_seconds + time.perf_counter() - started,
        })
        save_csv(out / "history.csv", history)
        print(f"{name}/seed2 epoch {epoch:03d}: train={train_loss:.4f}, "
              f"val={validation['loss']:.4f}, val_acc={validation['accuracy']:.2%}, "
              f"QAM16={validation['QAM16_all_recall']:.2%}, "
              f"QAM64={validation['QAM64_all_recall']:.2%}, lr={lr:.1e}", flush=True)

    elapsed = previous_seconds + time.perf_counter() - started
    # 100轮全部完成，以最低验证损失选择模型；测试集不参与选轮次。
    model.load_state_dict(best_state)
    save_checkpoint(out / "best_model.pt", {"state_dict": best_state, "epoch": best_epoch})
    del optimizer, scheduler, best_state
    model.zero_grad(set_to_none=True)
    train_metrics, _ = evaluate(model, loaders["train_eval"], device)
    validation_metrics, _ = evaluate(model, loaders["validation"], device)
    test_metrics, predictions = evaluate(model, loaders["test"], device)
    np.savez_compressed(out / "test_predictions.npz", **predictions)
    save_prediction_data(out, predictions)
    cost = measure_cost(model, device, peak_bytes if device.type == "cuda" else None)
    summary = {
        "model": name, "seed": cfg.seed, "completed_epochs": cfg.epochs,
        "best_epoch": best_epoch, "best_validation_loss": best_loss,
        "last_validation_loss": history[-1]["validation_loss"],
        "training_seconds": elapsed,
        "train": train_metrics, "validation": validation_metrics, "test": test_metrics,
        "train_validation_gap": train_metrics["accuracy"] - validation_metrics["accuracy"],
        "cost": cost,
    }
    # summary最后写，作为该模型全部训练、评估和测量完成的标志。
    save_json(out / "summary.json", summary)
    print(f"DONE {name}: test={test_metrics['accuracy']:.2%}, best_epoch={best_epoch}", flush=True)
    del model, loaders
    if device.type == "cuda":
        torch.cuda.empty_cache()


# ==================== 5. 参数、主要算子FLOPs、推理耗时、训练显存 ====================
@torch.inference_mode()
def measure_cost(model, device, training_peak_bytes):
    """统一FP32、单样本、无数据传输；FLOPs仅计算Conv/Linear/LSTM密集乘加。"""
    model.eval()
    sample = torch.zeros(1, 2, 128, device=device)
    macs, hooks = [0], []

    def count(layer, inputs, output):
        if isinstance(layer, (nn.Conv1d, nn.Conv2d)):
            macs[0] += output.numel() * (layer.in_channels // layer.groups) * int(np.prod(layer.kernel_size))
        elif isinstance(layer, nn.Linear):
            macs[0] += output.numel() * layer.in_features
        elif isinstance(layer, nn.LSTM):
            sequence = inputs[0]
            batch, steps = sequence.shape[:2] if layer.batch_first else sequence.shape[1::-1]
            directions, hidden = 2 if layer.bidirectional else 1, layer.hidden_size
            if layer.proj_size:
                raise ValueError("本FLOPs估算不支持带投影LSTM。")
            for level in range(layer.num_layers):
                width = layer.input_size if level == 0 else hidden * directions
                macs[0] += batch * steps * directions * 4 * hidden * (width + hidden)

    try:
        for layer in model.modules():
            if isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.Linear, nn.LSTM)):
                hooks.append(layer.register_forward_hook(count))
        model(sample)
    finally:
        for hook in hooks:
            hook.remove()
    for _ in range(30):
        model(sample)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    times = []
    for _ in range(7):
        if device.type == "cuda":
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(30):
                model(sample)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) / 30)
        else:
            started = time.perf_counter()
            for _ in range(30):
                model(sample)
            times.append((time.perf_counter() - started) * 1000 / 30)
    return {
        "parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "dense_flops": int(2 * macs[0]),  # 1 MAC = 1乘 + 1加 = 2 FLOPs
        "inference_ms": float(np.median(times)),
        "inference_group_means_ms": [float(value) for value in times],
        "gpu_training_peak_mb": training_peak_bytes / 1e6 if training_peak_bytes is not None else None,
    }


# ==================== 6. 只导出数据表；只生成准确率比较这一张图 ====================
def save_prediction_data(out, result):
    truth, prediction, snr = result["truth"], result["prediction"], result["snr"]
    save_csv(out / "test_predictions.csv", [
        {"sample_index": int(i), "SNR (dB)": int(s), "true_class": CLASSES[t],
         "predicted_class": CLASSES[p], "correct": int(t == p)}
        for i, s, t, p in zip(result["indices"], snr, truth, prediction)
    ])
    rows = []
    for level in np.unique(snr):
        mask = snr == level
        rows.append({"SNR (dB)": int(level), "samples": int(mask.sum()),
                     **classification_metrics(truth[mask], prediction[mask])})
    save_csv(out / "metrics_by_snr.csv", rows)
    for name, mask in (("all", np.ones(len(truth), dtype=bool)), ("snr10", snr == 10)):
        if not mask.any():
            continue
        matrix = confusion_matrix(truth[mask], prediction[mask], labels=np.arange(len(CLASSES)))
        save_csv(out / f"confusion_{name}.csv", [
            {"True class": label, **{other: int(matrix[i, j]) for j, other in enumerate(CLASSES)}}
            for i, label in enumerate(CLASSES)
        ])


def table_row(name, metrics):
    return {"Model": LABELS[name], "Accuracy (%)": metrics["accuracy"] * 100,
            "Precision (%)": metrics["precision"] * 100, "Recall (%)": metrics["recall"] * 100,
            "F1-score": metrics["f1"]}


def export_reports(root, plot_snr="all", plot_style="violin", draw=False):
    finished = {name: json.loads((root / name / "summary.json").read_text(encoding="utf-8"))
                for name in MODEL_NAMES if (root / name / "summary.json").is_file()}
    fields = ["Model", "Accuracy (%)", "Precision (%)", "Recall (%)", "F1-score"]
    cost_fields = ["Model", "Params (M)", "FLOPs (G)", "Inference Time (ms)", "GPU Memory (MB)"]
    for prefix, models in (("comparison", COMPARISONS), ("ablation", ABLATIONS)):
        cost_rows = []
        for scope in ("all", "snr10"):
            metric_rows = []
            for name in models:
                if name not in finished:
                    continue
                with np.load(root / name / "test_predictions.npz", allow_pickle=False) as values:
                    mask = np.ones(len(values["truth"]), dtype=bool) if scope == "all" else values["snr"] == 10
                    if mask.any():
                        metric_rows.append(table_row(name, classification_metrics(
                            values["truth"][mask], values["prediction"][mask])))
            save_csv(root / f"{prefix}_metrics_{scope}.csv", metric_rows, fields)
        for name in models:
            if name in finished:
                cost = finished[name]["cost"]
                cost_rows.append({"Model": LABELS[name], "Params (M)": cost["parameters"] / 1e6,
                                  "FLOPs (G)": cost["dense_flops"] / 1e9,
                                  "Inference Time (ms)": cost["inference_ms"],
                                  "GPU Memory (MB)": cost["gpu_training_peak_mb"]})
        save_csv(root / f"{prefix}_cost.csv", cost_rows, cost_fields)
    if draw and all(name in finished for name in COMPARISONS):
        plot_accuracy(root, plot_snr, plot_style)
    elif draw:
        missing = [name for name in COMPARISONS if name not in finished]
        print(f"主图等待四个对比模型完成；尚缺：{missing}。已有数据表已保存。", flush=True)


def plot_accuracy(root, scope, style):
    all_results = []
    for name in COMPARISONS:
        with np.load(root / name / "test_predictions.npz", allow_pickle=False) as values:
            all_results.append({key: values[key].copy() for key in values.files})
    first = all_results[0]
    for result in all_results[1:]:
        for key in ("indices", "truth", "snr"):
            if not np.array_equal(first[key], result[key]):
                raise ValueError("图中各模型的测试样本不一致，不能进行配对比较。")
    mask = np.ones(len(first["truth"]), dtype=bool) if scope == "all" else first["snr"] == int(scope)
    if not mask.any():
        raise ValueError(f"测试集中没有SNR={scope} dB样本。")
    truth, snr = first["truth"][mask], first["snr"][mask]
    correct = np.column_stack([result["prediction"][mask] == truth for result in all_results])
    observed = correct.mean(axis=0) * 100
    bootstrap = None
    if style == "violin":
        # 对同一批已保存预测做配对class×SNR分层Bootstrap，不训练新模型。
        rng = np.random.default_rng(2)
        groups = [np.flatnonzero((truth == c) & (snr == s))
                  for c in np.unique(truth) for s in np.unique(snr)]
        groups = [group for group in groups if len(group)]
        bootstrap = np.empty((BOOTSTRAP_REPEATS, len(COMPARISONS)))
        for repeat in range(BOOTSTRAP_REPEATS):
            ids = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
            bootstrap[repeat] = correct[ids].mean(axis=0) * 100
        save_csv(root / f"accuracy_bootstrap_{scope}.csv", [
            {"resample": i + 1, **{LABELS[name]: float(row[j]) for j, name in enumerate(COMPARISONS)}}
            for i, row in enumerate(bootstrap)
        ])
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 11})
    fig, ax = plt.subplots(figsize=(9, 4.8))
    positions = np.arange(1, len(COMPARISONS) + 1)
    if bootstrap is not None:
        for j, position in enumerate(positions):
            # 完全相同的值没有密度分布，直接保留实际准确率点，不伪造抖动。
            if np.ptp(bootstrap[:, j]) > 0:
                violin = ax.violinplot([bootstrap[:, j]], positions=[position], widths=0.48,
                                      showmeans=False, showmedians=False, showextrema=False)
                violin["bodies"][0].set_facecolor("#8ebcda")
                violin["bodies"][0].set_edgecolor("none")
                violin["bodies"][0].set_alpha(0.55)
    for position, accuracy in zip(positions, observed):
        ax.hlines(accuracy, position - 0.12, position + 0.12, color="#3182bd", linewidth=1.5)
        ax.scatter(position, accuracy, color="#3182bd", s=12, zorder=3)
    ax.set_xticks(positions)
    ax.set_xticklabels([LABELS[name] for name in COMPARISONS])
    ax.set_xlabel("Model")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_xlim(0.5, len(COMPARISONS) + 0.5)
    ax.grid(axis="both", linestyle="--", linewidth=0.5, alpha=0.3)
    scope_text = "All test SNRs" if scope == "all" else f"Test SNR = {scope} dB"
    ax.set_title(scope_text, fontsize=11)
    description = "Points/short lines: observed accuracy of one fitted model (training seed = 2)."
    if bootstrap is not None:
        description += "\nBlue density: stratified test-set bootstrap, not variability across training seeds."
    fig.text(0.5, 0.025, description, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(root / f"accuracy_comparison_{scope}.png", dpi=300)
    plt.close(fig)
    save_json(root / f"accuracy_plot_{scope}.json", {
        "scope": scope, "training_seed": 2, "test_samples": len(truth),
        "style": style, "observed_accuracy_percent": dict(zip(COMPARISONS, observed.tolist())),
        "resampling": "paired class-by-SNR stratified bootstrap of fixed test predictions" if bootstrap is not None else None,
        "resamples": BOOTSTRAP_REPEATS if bootstrap is not None else 0,
        "limitation": "Conditional on this fitted model, split and observed test set; not a multi-seed experiment. Correlated signal windows limit an IID sampling interpretation.",
    })


def main():
    parser = argparse.ArgumentParser(description="固定seed=2的独立对比/消融汇总；全部代码在本文件。")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--resume", type=Path, help="本汇总版已有结果目录，不是旧诊断目录")
    parser.add_argument("--report-only", action="store_true", help="仅从本版已保存预测更新表格和主图，不训练")
    parser.add_argument("--plot-snr", default="all", choices=("all", "10"))
    parser.add_argument("--plot-style", choices=("violin", "point"), default="violin")
    args = parser.parse_args()
    if len(args.models) != len(set(args.models)):
        parser.error("模型名不能重复。")
    if args.report_only and args.resume is None:
        parser.error("--report-only需要同时指定--resume。")
    if args.resume is not None and (args.dataset is not None or args.output_dir is not None):
        parser.error("续跑从protocol恢复配置，不要同时指定dataset/output-dir。")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.resume is not None:
        root = args.resume.resolve()
        protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
        if protocol.get("experiment") != "standalone_seed2_v1":
            parser.error("只能恢复本汇总版的目录，不能把旧诊断结果直接混入。")
        cfg = Config(**protocol["config"])
        if args.report_only:
            export_reports(root, args.plot_snr, args.plot_style, draw=True)
            print(f"报告已更新：{root}", flush=True)
            return
        if not compatible_comparison_code(protocol["code_signature"]):
            parser.error("代码逻辑与实验开始时不同；恢复旧代码再续跑。纯排版变化不影响此校验。")
        if environment(device) != protocol["environment"]:
            parser.error("运行环境与本实验记录不一致，请使用原Conda环境和设备。")
        if file_hash(Path(cfg.dataset)) != protocol["dataset_sha256"]:
            parser.error("数据集与实验记录不同，停止续跑。")
    else:
        cfg = Config()
        if args.dataset is not None:
            cfg.dataset = str(args.dataset.resolve())
        root = (args.output_dir or Path(__file__).resolve().parent / "results" /
                datetime.now().strftime("seed2_%Y%m%d_%H%M%S_%f")).resolve()
        root.mkdir(parents=True, exist_ok=False)
        # 所有模型共用同一个配置；不提供其他训练种子的参数。
        protocol = {
            "experiment": "standalone_seed2_v1", "config": asdict(cfg), "models": list(MODEL_NAMES),
            "classes": list(CLASSES), "normalization": "per-example complex RMS; no DC subtraction",
            "split": "class-by-SNR stratified 70/20/10", "extra_noise_probability": 0,
            "optimizer": "Adam, weight_decay=0", "early_stopping": False,
            "selection": "minimum validation loss, improvement > 1e-6; no test-based selection",
            "dataset_sha256": file_hash(Path(cfg.dataset)), "environment": environment(device),
            "code_signature": code_signature(), "source_sha256": file_hash(Path(__file__)),
            "measurement": {
                "Params (M)": "trainable parameters / 1e6",
                "FLOPs (G)": "estimated dense Conv1d/Conv2d/Linear/LSTM FLOPs per [1,2,128], 2 FLOPs/MAC; excludes BN, pooling, activations, biases, residual additions and SE elementwise scaling",
                "Inference Time (ms)": "FP32, batch=1, eval/inference mode, no data transfer; 30 warmups; median of 7 groups x 30 forwards; CUDA event timing on GPU, perf_counter on CPU",
                "GPU Memory (MB)": f"peak PyTorch allocated training tensor memory, batch={cfg.batch_size}, FP32; decimal MB=1e6 bytes; not nvidia-smi/context/reserved memory; blank on CPU",
                "classification": "Accuracy/Precision/Recall in percent; Precision/Recall/F1 macro over six classes, zero_division=0; F1 in [0,1]",
                "plot": "Actual test accuracy; optional violin density is conditional stratified test bootstrap, not repeated training.",
            },
        }
        save_json(root / "protocol.json", protocol)
        # 留一份原始源码文本，便于之后核对/恢复，不是另一个训练入口。
        (root / "source_snapshot.txt").write_text(
            Path(__file__).read_text(encoding="utf-8-sig"), encoding="utf-8")
    if cfg.seed != 2 or cfg.split_seed != 2:
        raise ValueError("本汇总版固定训练种子和划分种子为2。")
    print(f"RESULTS: {root}\nseed=2, split_seed=2, RMS, epochs={cfg.epochs}, device={device}", flush=True)
    x, y, snr, split = load_data(cfg)
    split_path = root / "split_indices.npz"
    if args.resume is not None and split_path.is_file():
        with np.load(split_path, allow_pickle=False) as saved_split:
            if any(not np.array_equal(saved_split[key], ids)
                   for key, ids in zip(("train", "validation", "test"), split)):
                raise ValueError("重建划分与保存索引不同，停止续跑。")
    else:
        if args.resume is not None and any((root / name / "latest_checkpoint.pt").exists()
                                           for name in MODEL_NAMES):
            raise ValueError("已有训练检查点但划分索引缺失，请恢复split_indices.npz。")
        np.savez_compressed(split_path, train=split[0], validation=split[1], test=split[2])
        save_json(root / "data_summary.json", {
            "shape": list(x.shape), "class_counts": {c: int((y == i).sum()) for i, c in enumerate(CLASSES)},
            "SNR_values": np.unique(snr).tolist(), "split_sizes": [len(ids) for ids in split],
            "training_scope": "all SNR values; 10 dB reports filter the fixed test subset only",
        })
    tensors = (torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(snr))
    try:
        for name in args.models:
            train_model(name, root, tensors, split, cfg, device)
            export_reports(root)
    except KeyboardInterrupt:
        print(f"\n已中断。最近完整轮次保存在：{root}\n下次使用 --resume 该目录。", flush=True)
        export_reports(root, args.plot_snr, args.plot_style, draw=True)
        return
    export_reports(root, args.plot_snr, args.plot_style, draw=True)
    print(f"完成。数据表与准确率图保存在：{root}", flush=True)


# ==================== 7. 三因素消融 ====================
FACTORIAL_HERE = Path(__file__).resolve().parent
DEFAULT_SOURCE = FACTORIAL_HERE / "results" / "seed2_20261123_094350_846447"
FACTORS = ("Multiscale temporal kernel", "SE", "LSTM")
VARIANTS = {f"m{a}{b}{c}": (a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)}
REUSED = {"m101": "no_se", "m110": "pool_mlp", "m111": "proposed"}
NEW = tuple(name for name in VARIANTS if name not in REUSED)
RUN_ORDER = ("m000", "m100", "m010", "m001", "m011")
KERNELS = {0: ((3, 3), (3, 1), (3, 1)), 1: ((3, 3), (5, 1), (3, 1))}
QAM_CONFUSION_SCOPES = ("All SNR", "10 dB")
QAM_CONFUSION_TYPES = ("QAM16 -> QAM64", "QAM64 -> QAM16", "QAM mutual confusion")


def build_variant(name):
    multiscale, use_se, use_lstm = VARIANTS[name]
    if use_lstm:
        model = build_model("proposed" if use_se else "no_se")
    else:
        model = build_model("pool_mlp")
        if not use_se:
            model.se = nn.Identity()

    if not multiscale:
        # 仅改变第二层的时间核长度。卷积宽度、输出通道、下采样步长均保持一致。
        old = model.features[1].block[0]
        if old.kernel_size != KERNELS[1][1]:
            raise ValueError("第二个卷积块与消融设计不一致。")
        with torch.random.fork_rng(devices=[]):
            replacement = nn.Conv2d(
                old.in_channels, old.out_channels, KERNELS[0][1],
                stride=old.stride, padding=old.padding, bias=old.bias is not None,
            )
        model.features[1].block[0] = replacement
    return model


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def variant_summary(folder, expected_name, cfg):
    summary = read_json(folder / "summary.json")
    identity = (summary["model"], summary["seed"], summary["completed_epochs"])
    if identity != (expected_name, cfg.seed, cfg.epochs):
        raise ValueError(f"模型完成记录与消融协议不一致：{folder}")
    return summary


def qam_confusion_metrics(truth, prediction, scope):
    qam16, qam64 = CLASSES.index("QAM16"), CLASSES.index("QAM64")
    true16, true64 = truth == qam16, truth == qam64
    n16, n64 = int(true16.sum()), int(true64.sum())
    if not n16 or not n64:
        raise ValueError(f"{scope} 缺少 QAM16 或 QAM64 测试样本。")
    to64 = int(np.count_nonzero(true16 & (prediction == qam64)))
    to16 = int(np.count_nonzero(true64 & (prediction == qam16)))
    metrics = {f"{scope} true QAM16 samples": n16, f"{scope} true QAM64 samples": n64}
    for label, errors, total in zip(
        QAM_CONFUSION_TYPES, (to64, to16, to64 + to16), (n16, n64, n16 + n64),
    ):
        metrics[f"{scope} {label} count"] = errors
        metrics[f"{scope} {label} (%)"] = 100 * errors / total
    return metrics


def export_factorial_tables(root, source, cfg, test_indices, test_truth, test_snr):
    rows = {}
    mask10 = test_snr == 10
    qam10 = mask10 & np.isin(test_truth, [CLASSES.index(c) for c in ("QAM16", "QAM64")])
    if not mask10.any() or not qam10.any():
        raise ValueError("固定测试划分缺少 10 dB 或对应的 QAM 样本。")
    for name, (multiscale, use_se, use_lstm) in VARIANTS.items():
        stored_name = REUSED.get(name, name)
        folder = (source if name in REUSED else root) / stored_name
        if not (folder / "summary.json").is_file():
            continue
        summary = variant_summary(folder, stored_name, cfg)
        with np.load(folder / "test_predictions.npz", allow_pickle=False) as predictions:
            for key, expected in (("indices", test_indices), ("truth", test_truth), ("snr", test_snr)):
                if not np.array_equal(predictions[key], expected):
                    raise ValueError(f"测试样本不匹配：{folder} ({key})")
            pred = predictions["prediction"]
        if pred.shape != test_truth.shape or not np.isin(pred, np.arange(len(CLASSES))).all():
            raise ValueError(f"预测标签无效：{folder}")
        correct = pred == test_truth
        accuracy = float(correct.mean())
        if not np.isclose(accuracy, summary["test"]["accuracy"], atol=1e-12, rtol=0):
            raise ValueError(f"预测与汇总准确率不匹配：{folder}")
        rows[name] = dict(zip(FACTORS, (multiscale, use_se, use_lstm))) | {
            "Variant": name,
            "Readout": "LSTM" if use_lstm else "Temporal mean + MLP",
            "Parameters": summary["cost"]["parameters"],
            "Test accuracy (%)": 100 * accuracy,
            "Test macro-F1": summary["test"]["f1"],
            "10 dB accuracy (%)": 100 * float(correct[mask10].mean()),
            "10 dB QAM16+QAM64 accuracy (%)": 100 * float(correct[qam10].mean()),
            "10 dB QAM16 recall (%)": 100 * summary["test"]["QAM16_snr10_recall"],
            "10 dB QAM64 recall (%)": 100 * summary["test"]["QAM64_snr10_recall"],
            **qam_confusion_metrics(test_truth, pred, QAM_CONFUSION_SCOPES[0]),
            **qam_confusion_metrics(test_truth[mask10], pred[mask10], QAM_CONFUSION_SCOPES[1]),
            "Source folder": str(folder),
        }
    save_csv(root / "ablation_combinations.csv", list(rows.values()))

    # 一个配对只切换一个模块，其余两个开关相同。三个模块至多各有四组配对。
    effects = []
    metrics = (
        "Test accuracy (%)", "10 dB accuracy (%)", "10 dB QAM16+QAM64 accuracy (%)",
        *(f"{scope} {label} (%)" for scope in QAM_CONFUSION_SCOPES for label in QAM_CONFUSION_TYPES),
    )
    for off, bits in VARIANTS.items():
        for index, factor in enumerate(FACTORS):
            if bits[index]:
                continue
            on = off[:index + 1] + "1" + off[index + 2:]
            if off in rows and on in rows:
                effects.append({
                    "Factor": factor, "Off variant": off, "On variant": on,
                    "Parameter change": rows[on]["Parameters"] - rows[off]["Parameters"],
                    "Test macro-F1 change": rows[on]["Test macro-F1"] - rows[off]["Test macro-F1"],
                    **{f"{metric.removesuffix(' (%)')} change (pp)": rows[on][metric] - rows[off][metric]
                       for metric in metrics},
                })
    save_csv(root / "ablation_paired_effects.csv", effects)
    print(f"已汇总 {len(rows)}/8 组消融，已有 {len(effects)}/12 个单开关对照。", flush=True)


def compatible_comparison_code(recorded_signature: str) -> bool:
    if code_signature() == recorded_signature:
        return True

    # 复核加入口前的普通训练逻辑，允许读取或续跑原版实验。
    # 仅撤销本次追加的消融区、模型工厂参数和兼容检查这一行。
    source = Path(__file__).read_text(encoding="utf-8-sig")
    marker = "\n\n# ==================== 7. 三因素消融 ====================\n"
    comparison, found, _ = source.partition(marker)
    if not found:
        return False
    changes = (
        ("def train_model(name, root, tensors, split, cfg, device, model_factory=None):",
         "def train_model(name, root, tensors, split, cfg, device):"),
        ("    model = (model_factory or build_model)(name).to(device)",
         "    model = build_model(name).to(device)"),
        ('        if not compatible_comparison_code(protocol["code_signature"]):',
         '        if code_signature() != protocol["code_signature"]:'),
    )
    for added, original in changes:
        if comparison.count(added) != 1:
            return False
        comparison = comparison.replace(added, original, 1)
    comparison += '\n\nif __name__ == "__main__":\n    main()\n'
    canonical = ast.dump(ast.parse(comparison), include_attributes=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest() == recorded_signature


def run_factorial_ablation(argv):
    parser = argparse.ArgumentParser(description="三因素消融：多尺度时域卷积、SE、LSTM。默认复用原有三组并补齐其余五组。")
    parser.add_argument("--source-run", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--models", choices=NEW, nargs="+", default=RUN_ORDER,
                        help="只补跑指定组合，例如 --models m000 m100。")
    args = parser.parse_args(argv)
    source = args.source_run.resolve()
    root = (args.output_dir or FACTORIAL_HERE / "results" / f"factorial_{source.name}").resolve()
    if root == source or source in root.parents or root in source.parents:
        parser.error("输出目录与原实验目录必须独立。")

    protocol = read_json(source / "protocol.json")
    cfg = Config(**protocol["config"])
    if (protocol.get("experiment") != "standalone_seed2_v1"
            or not compatible_comparison_code(protocol["code_signature"])
            or tuple(protocol["classes"]) != CLASSES
            or protocol["extra_noise_probability"] != 0
            or (cfg.seed, cfg.split_seed) != (2, 2)):
        parser.error("原实验协议与当前固定种子、数据处理或模型代码不一致。")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if environment(device) != protocol["environment"]:
        parser.error("请切换回原实验记录的 Conda 环境和设备。")
    if file_hash(Path(cfg.dataset)) != protocol["dataset_sha256"]:
        parser.error("当前数据文件与原实验记录不一致。")

    training_protocol = {
        "experiment": "factorial_ablation_v1",
        "source_run": str(source),
        "original_protocol": protocol,
        "code_signature": code_signature(),
        "variant_bits_in_order": list(FACTORS),
        "variants": {name: list(bits) for name, bits in VARIANTS.items()},
        "kernels_when_off": [list(k) for k in KERNELS[0]],
        "kernels_when_on": [list(k) for k in KERNELS[1]],
        "reused_results": REUSED,
        "split_sha256": file_hash(source / "split_indices.npz"),
        "reused_artifacts_sha256": {
            f"{name}/{file}": file_hash(source / name / file)
            for name in REUSED.values() for file in ("summary.json", "test_predictions.npz")
        },
    }
    manifest = root / "protocol.json"
    if root.exists():
        if not manifest.is_file() or read_json(manifest) != training_protocol:
            parser.error("已有输出目录与当前消融协议不同，请指定新的 --output-dir。")
    else:
        root.mkdir(parents=True, exist_ok=False)
        save_json(manifest, training_protocol)

    print(f"消融结果目录：{root}", flush=True)
    x, y, snr, split = load_data(cfg)
    with np.load(source / "split_indices.npz", allow_pickle=False) as recorded:
        if any(not np.array_equal(recorded[key], ids)
               for key, ids in zip(("train", "validation", "test"), split)):
            raise ValueError("重建的划分与原实验划分不一致。")
    test_indices = split[2]
    tensors = (torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(snr))
    export_factorial_tables(root, source, cfg, test_indices, y[test_indices], snr[test_indices])

    # 各组合使用同一训练、评估和续跑流程。
    try:
        for name in args.models:
            train_model(name, root, tensors, split, cfg, device, model_factory=build_variant)
            export_factorial_tables(root, source, cfg, test_indices, y[test_indices], snr[test_indices])
    except KeyboardInterrupt:
        print("运行中断。再次执行同一命令可从最近完整轮次续跑。", flush=True)


if __name__ == "__main__":
    import sys

    arguments = sys.argv[1:]
    if "--factorial-ablation" in arguments:
        arguments.remove("--factorial-ablation")
        run_factorial_ablation(arguments)
    else:
        main()
