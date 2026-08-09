"""
Whisper模型训练脚本
实现两阶段训练策略
注意：Whisper使用Mel-spectrogram输入
"""

import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

import sys

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from models.whisper_emotion import WhisperEmotionClassifier
from data.whisper_dataset import WhisperEmotionDataset, whisper_collate_fn
from utils.config import TrainingConfig


def set_seed(seed: int):
    """设置随机种子"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
    stage: int,
) -> dict:
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    pbar = tqdm(dataloader, desc=f"Stage {stage} - Epoch {epoch}")
    for batch in pbar:
        input_features = batch["input_features"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        # 前向传播
        optimizer.zero_grad()
        logits = model(input_features, attention_mask=attention_mask)
        loss = criterion(logits, labels)

        # 反向传播
        loss.backward()
        optimizer.step()

        # 统计
        total_loss += loss.item()
        preds = torch.argmax(logits, dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

        # 更新进度条
        pbar.set_postfix({"loss": loss.item()})

    # 计算指标
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")

    return {"loss": avg_loss, "accuracy": accuracy, "f1": f1}


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict:
    """验证"""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            input_features = batch["input_features"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            logits = model(input_features, attention_mask=attention_mask)
            loss = criterion(logits, labels)

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    # 计算指标
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "f1": f1,
        "predictions": all_preds,
        "labels": all_labels,
    }


def train_stage1(
    config: TrainingConfig,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    writer: SummaryWriter,
):
    """阶段1：冻结backbone，只训练分类头"""
    print("\n" + "=" * 50)
    print("Stage 1: Training classifier head only (backbone frozen)")
    print("=" * 50)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.classifier.parameters(),
        lr=config.learning_rate_stage1,
        weight_decay=config.weight_decay,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.num_epochs_stage1
    )

    best_f1 = 0.0
    patience = 3
    patience_counter = 0

    for epoch in range(1, config.num_epochs_stage1 + 1):
        # 训练
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch, stage=1
        )

        # 验证
        val_metrics = validate(model, val_loader, criterion, device)

        # 学习率调度
        scheduler.step()

        # 记录日志
        writer.add_scalar("Stage1/Train/Loss", train_metrics["loss"], epoch)
        writer.add_scalar(
            "Stage1/Train/Accuracy", train_metrics["accuracy"], epoch
        )
        writer.add_scalar("Stage1/Train/F1", train_metrics["f1"], epoch)
        writer.add_scalar("Stage1/Val/Loss", val_metrics["loss"], epoch)
        writer.add_scalar("Stage1/Val/Accuracy", val_metrics["accuracy"], epoch)
        writer.add_scalar("Stage1/Val/F1", val_metrics["f1"], epoch)
        writer.add_scalar(
            "Stage1/LearningRate", optimizer.param_groups[0]["lr"], epoch
        )

        print(f"Epoch {epoch}/{config.num_epochs_stage1}")
        print(
            f"  Train - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.4f}, F1: {train_metrics['f1']:.4f}"
        )
        print(
            f"  Val   - Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.4f}, F1: {val_metrics['f1']:.4f}"
        )

        # 保存最佳模型
        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            patience_counter = 0
            # 按模型名称创建子文件夹
            model_save_dir = os.path.join(config.save_dir, "whisper")
            os.makedirs(model_save_dir, exist_ok=True)
            save_path = os.path.join(model_save_dir, "stage1_best.pt")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_f1": best_f1,
                },
                save_path,
            )
            print(f"  Saved best model (F1: {best_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    return best_f1


def train_stage2(
    config: TrainingConfig,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    writer: SummaryWriter,
):
    """阶段2：解冻全模型微调"""
    print("\n" + "=" * 50)
    print("Stage 2: Fine-tuning entire model")
    print("=" * 50)

    # 解冻backbone
    for param in model.backbone.parameters():
        param.requires_grad = True
    print("Backbone parameters unfrozen")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.learning_rate_stage2,
        weight_decay=config.weight_decay,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.num_epochs_stage2
    )

    best_f1 = 0.0
    patience = 3
    patience_counter = 0

    for epoch in range(1, config.num_epochs_stage2 + 1):
        # 训练
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch, stage=2
        )

        # 验证
        val_metrics = validate(model, val_loader, criterion, device)

        # 学习率调度
        scheduler.step()

        # 记录日志
        writer.add_scalar("Stage2/Train/Loss", train_metrics["loss"], epoch)
        writer.add_scalar(
            "Stage2/Train/Accuracy", train_metrics["accuracy"], epoch
        )
        writer.add_scalar("Stage2/Train/F1", train_metrics["f1"], epoch)
        writer.add_scalar("Stage2/Val/Loss", val_metrics["loss"], epoch)
        writer.add_scalar("Stage2/Val/Accuracy", val_metrics["accuracy"], epoch)
        writer.add_scalar("Stage2/Val/F1", val_metrics["f1"], epoch)
        writer.add_scalar(
            "Stage2/LearningRate", optimizer.param_groups[0]["lr"], epoch
        )

        print(f"Epoch {epoch}/{config.num_epochs_stage2}")
        print(
            f"  Train - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.4f}, F1: {train_metrics['f1']:.4f}"
        )
        print(
            f"  Val   - Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.4f}, F1: {val_metrics['f1']:.4f}"
        )

        # 保存最佳模型
        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            patience_counter = 0
            # 按模型名称创建子文件夹
            model_save_dir = os.path.join(config.save_dir, "whisper")
            os.makedirs(model_save_dir, exist_ok=True)
            save_path = os.path.join(model_save_dir, "stage2_best.pt")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_f1": best_f1,
                },
                save_path,
            )
            print(f"  Saved best model (F1: {best_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    return best_f1


def main():
    # 加载配置
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/whisper_config.yaml",
        help="Path to config file",
    )
    args = parser.parse_args()

    if os.path.exists(args.config):
        config = TrainingConfig.from_yaml(args.config)
    else:
        # 使用默认配置
        config = TrainingConfig(
            train_jsonl="path/to/train/data.jsonl",
            test_jsonl="path/to/test/data.jsonl",
            model_name="openai/whisper-large-v3",
        )
        # 创建配置目录并保存
        os.makedirs("configs", exist_ok=True)
        config.to_yaml(args.config)
        print(f"Created default config file: {args.config}")

    # 设置随机种子
    set_seed(config.seed)

    # 创建保存目录
    os.makedirs(config.save_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)

    # 设备
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 加载数据集
    print("Loading datasets...")
    train_dataset = WhisperEmotionDataset(
        jsonl_path=config.train_jsonl,
        base_path=config.base_path,
        model_name=config.model_name,
        is_train=True,
    )

    # 划分训练集和验证集
    val_size = int(len(train_dataset) * config.train_val_split)
    train_size = len(train_dataset) - val_size
    train_dataset, val_dataset = random_split(
        train_dataset, [train_size, val_size]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        collate_fn=whisper_collate_fn,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=whisper_collate_fn,
        pin_memory=True,
    )

    print(
        f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}"
    )

    # 创建模型
    print("Creating model...")
    model = WhisperEmotionClassifier(
        model_name=config.model_name,
        num_labels=config.num_labels,
        pooling_type=config.pooling_type,
        freeze_backbone=True,  # 阶段1冻结
    ).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(
        f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}"
    )

    # TensorBoard - 按模型名称创建子文件夹
    tensorboard_dir = os.path.join(config.log_dir, "whisper")
    os.makedirs(tensorboard_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=tensorboard_dir)

    # 阶段1训练
    best_f1_stage1 = train_stage1(
        config, model, train_loader, val_loader, device, writer
    )

    # 加载阶段1最佳模型
    stage1_path = os.path.join(config.save_dir, "whisper", "stage1_best.pt")
    if os.path.exists(stage1_path):
        checkpoint = torch.load(stage1_path)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded stage1 best model (F1: {checkpoint['val_f1']:.4f})")

    # 阶段2训练
    best_f1_stage2 = train_stage2(
        config, model, train_loader, val_loader, device, writer
    )

    writer.close()

    print("\n" + "=" * 50)
    print("Training completed!")
    print(f"Stage 1 best F1: {best_f1_stage1:.4f}")
    print(f"Stage 2 best F1: {best_f1_stage2:.4f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
