"""
Stage 1训练脚本 - 纯文本输入LoRA训练
使用与音频训练相同的LoRA策略，但输入为纯文本
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from datetime import datetime
import json
from tqdm import tqdm
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from speech_sentiment.configs.config import get_config
from speech_sentiment.model import QwenOmniForSentimentClassification
from speech_sentiment.dataset_text import TextSentimentDataset, collate_text_fn
from speech_sentiment.evaluate import SentimentEvaluator


class Stage1TextTrainer:
    """Stage 1文本训练器（LoRA微调）"""

    def __init__(self, config, train_data_file=None):
        self.config = config
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # 设置随机种子（确保可复现性，与音频训练脚本一致）
        self._set_seed(config.seed)

        # 创建输出目录
        model_name = config.get_model_short_name()  # 例如: "3B" 或 "7B"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # 新命名规则: supervised_{参数量}_{输入类型}_{训练模式}
        # 文本训练目前只支持LoRA，所以固定为lora
        self.output_dir = (
            Path(config.output_dir)
            / f"supervised_{model_name}_text_lora"
            / timestamp
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"Stage 1文本训练（LoRA微调）")
        print(f"{'='*60}")
        print(f"模型: {config.model_type}")
        print(f"输出目录: {self.output_dir}")

        # 加载数据集（如果指定了train_data_file，使用它）
        self._load_datasets(train_data_file)

        # 初始化模型
        self._init_model()

        # 初始化优化器和调度器
        self._setup_optimizer()
        self._setup_scheduler()

        # 初始化评估器
        self.evaluator = SentimentEvaluator(
            class_names=config.class_names,
            result_dir=self.output_dir / "eval_reports",
        )

        # 训练状态
        self.global_step = 0
        self.best_f1 = 0.0
        self.best_acc = 0.0

        # Early Stopping配置
        self.early_stopping_enabled = getattr(
            config, "early_stopping_enabled", False
        )  # 默认禁用
        self.early_stopping_patience = getattr(
            config, "early_stopping_patience", 3
        )
        self.early_stopping_metric = getattr(
            config, "early_stopping_metric", "f1"
        )  # 'f1' 或 'accuracy'
        self.early_stopping_counter = 0
        self.early_stopping_best_metric = 0.0

        # TensorBoard
        from torch.utils.tensorboard import SummaryWriter

        self.writer = SummaryWriter(log_dir=self.output_dir / "tensorboard")

    def _set_seed(self, seed: int):
        """设置随机种子（确保可复现性，与音频训练脚本一致）"""
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        import numpy as np

        np.random.seed(seed)
        import random

        random.seed(seed)
        print(f"  ✓ 随机种子已设置: {seed}")

    def _load_datasets(self, train_data_file=None):
        """加载文本数据集"""
        print(f"\n加载文本数据集...")

        # 训练数据路径（优先使用传入的参数，否则使用默认路径）
        if train_data_file is None:
            train_data_file = "path/to/train/data.jsonl"

        if not Path(train_data_file).exists():
            raise FileNotFoundError(f"训练数据文件不存在: {train_data_file}")

        # 加载完整数据集
        full_dataset = TextSentimentDataset(
            data_file=train_data_file,
            label_names=self.config.class_names,
            is_labeled=True,
        )

        # 适配数据格式：input_text -> text
        # 在加载数据时统一字段名
        for sample in full_dataset.samples:
            if "input_text" in sample and "text" not in sample:
                sample["text"] = sample["input_text"]

        # 划分训练集和验证集
        from torch.utils.data import random_split

        val_size = int(len(full_dataset) * self.config.val_split_ratio)
        train_size = len(full_dataset) - val_size

        train_dataset, val_dataset = random_split(
            full_dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(self.config.val_split_seed),
        )

        print(f"  训练集: {len(train_dataset)} 样本")
        print(f"  验证集: {len(val_dataset)} 样本")

        # 创建DataLoader
        batch_size = self.config.stage1_batch_size
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=self.config.dataloader_num_workers,
            collate_fn=collate_text_fn,
            pin_memory=True,
        )

        self.val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=self.config.dataloader_num_workers,
            collate_fn=collate_text_fn,
            pin_memory=True,
        )

        # 测试集（如果有）- 文本训练使用benchmark_text.jsonl
        test_data_file = (
            getattr(self.config, "test_data_text", None)
            or self.config.test_data
        )
        if Path(test_data_file).exists():
            # 检查测试数据格式，如果是音频格式则跳过
            with open(test_data_file, "r") as f:
                first_line = f.readline()
                test_sample = json.loads(first_line)
                if "text" in test_sample or "input_text" in test_sample:
                    test_dataset = TextSentimentDataset(
                        data_file=test_data_file,
                        label_names=self.config.class_names,
                        is_labeled=True,
                    )
                    # 同样适配input_text字段
                    for sample in test_dataset.samples:
                        if "input_text" in sample and "text" not in sample:
                            sample["text"] = sample["input_text"]

                    self.test_loader = DataLoader(
                        test_dataset,
                        batch_size=batch_size,
                        shuffle=False,
                        num_workers=self.config.dataloader_num_workers,
                        collate_fn=collate_text_fn,
                        pin_memory=True,
                    )
                    print(f"  测试集: {len(test_dataset)} 样本")
                else:
                    self.test_loader = None
                    print(f"  测试集: 格式不匹配（跳过）")
        else:
            self.test_loader = None
            print(f"  测试集: 未找到（跳过）")

    def _init_model(self):
        """初始化模型（LoRA微调）"""
        print(f"\n初始化模型（LoRA微调）...")

        # 加载模型（模型初始化时会自动应用LoRA，如果config.use_lora=True）
        self.model = QwenOmniForSentimentClassification(
            config=self.config,
            model_path=self.config.model_path,
        )

        # 模型已经在初始化时应用了LoRA（在model.py的_setup_lora中）
        # 不需要再次应用LoRA

        self.model = self.model.to(self.device)

        # 启用梯度检查点（如果配置）
        # 注意：梯度检查点已经在model.py的初始化中启用了
        # 这里只需要确保模型在正确的设备上

        print(f"  模型已移动到: {self.device}")

    def _setup_optimizer(self):
        """设置优化器"""
        print(f"\n设置优化器...")

        # 只训练需要梯度的参数
        optimizer_params = [
            p for p in self.model.parameters() if p.requires_grad
        ]
        learning_rate = self.config.stage1_learning_rate

        print(f"  - 训练模式: LoRA微调")
        print(f"  - Batch size: {self.config.stage1_batch_size}")
        print(f"  - 学习率: {learning_rate}")
        print(f"  - 可训练参数数: {sum(p.numel() for p in optimizer_params):,}")

        if self.config.optimizer == "adamw":
            self.optimizer = torch.optim.AdamW(
                optimizer_params,
                lr=learning_rate,
                betas=(self.config.adam_beta1, self.config.adam_beta2),
                eps=self.config.adam_epsilon,
                weight_decay=self.config.stage1_weight_decay,
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.config.optimizer}")

        print(f"  - 优化器: {self.config.optimizer}")

    def _setup_scheduler(self):
        """设置学习率调度器（带warmup）"""
        epochs = self.config.stage1_epochs
        total_steps = len(self.train_loader) * epochs

        # 计算warmup步数
        warmup_ratio = getattr(self.config, "stage1_warmup_ratio", 0.1)
        warmup_steps = int(total_steps * warmup_ratio)

        if self.config.lr_scheduler_type == "cosine":
            from transformers import get_cosine_schedule_with_warmup

            self.scheduler = get_cosine_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
                num_cycles=0.5,
            )
        elif self.config.lr_scheduler_type == "linear":
            from transformers import get_linear_schedule_with_warmup

            self.scheduler = get_linear_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
            )
        else:
            self.scheduler = None

        print(f"  - 训练轮数: {epochs}")
        print(f"  - 学习率调度: {self.config.lr_scheduler_type} (带warmup)")
        print(
            f"  - Warmup步数: {warmup_steps} ({warmup_ratio*100:.0f}% of total)"
        )
        print(f"  - 总步数: {total_steps}")

    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch}/{self.config.stage1_epochs}",
            ncols=100,
        )

        for batch_idx, batch in enumerate(pbar):
            texts = batch["texts"]
            labels = batch["labels"].to(self.device)

            # 前向传播（使用forward_text）
            outputs = self.model.forward_text(texts=texts, labels=labels)
            loss = outputs["loss"]
            logits = outputs["logits"]

            # 反向传播
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.max_grad_norm
            )

            # 更新参数
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            self.optimizer.zero_grad()

            self.global_step += 1

            # 统计
            total_loss += loss.item()
            predictions = torch.argmax(logits, dim=-1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            # 更新进度条
            current_lr = self.optimizer.param_groups[0]["lr"]
            pbar.set_postfix(
                {
                    "loss": f"{total_loss / (batch_idx + 1):.4f}",
                    "acc": f"{100. * correct / total:.2f}%",
                    "lr": f"{current_lr:.2e}",
                }
            )

            # 记录到TensorBoard
            if self.global_step % self.config.logging_steps == 0:
                self.writer.add_scalar(
                    "train/loss", total_loss / (batch_idx + 1), self.global_step
                )
                self.writer.add_scalar(
                    "train/accuracy", 100.0 * correct / total, self.global_step
                )
                self.writer.add_scalar(
                    "train/learning_rate", current_lr, self.global_step
                )

            # 定期评估（训练过程中不检查Early Stopping，只在epoch结束后检查）
            if self.global_step % self.config.eval_steps == 0:
                self.evaluate(check_early_stopping=False)
                self.model.train()

            # 定期保存
            if self.global_step % self.config.save_steps == 0:
                self.save_checkpoint(f"step_{self.global_step}")

        return total_loss / len(self.train_loader)

    def evaluate(self, check_early_stopping=True):
        """在验证集上评估模型，返回是否应该early stop

        Args:
            check_early_stopping: 是否检查Early Stopping（训练过程中的定期评估设为False）
        """
        print("\n" + "=" * 70)
        print(f"验证集评估 (Step {self.global_step})")
        print("=" * 70)

        self.model.eval()
        all_predictions = []
        all_labels = []
        total_loss = 0.0

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="评估中"):
                texts = batch["texts"]
                labels = batch["labels"].to(self.device)

                outputs = self.model.forward_text(texts=texts, labels=labels)
                logits = outputs["logits"]
                loss = outputs["loss"]

                predictions = torch.argmax(logits, dim=-1)
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                total_loss += loss.item()

        # 计算指标
        from sklearn.metrics import (
            accuracy_score,
            f1_score,
            precision_score,
            recall_score,
        )

        accuracy = accuracy_score(all_labels, all_predictions)
        macro_f1 = f1_score(all_labels, all_predictions, average="macro")
        macro_precision = precision_score(
            all_labels, all_predictions, average="macro"
        )
        macro_recall = recall_score(
            all_labels, all_predictions, average="macro"
        )
        weighted_f1 = f1_score(all_labels, all_predictions, average="weighted")
        avg_loss = total_loss / len(self.val_loader)

        print(f"\n验证集指标:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Macro F1: {macro_f1:.4f}")
        print(f"  Macro Precision: {macro_precision:.4f}")
        print(f"  Macro Recall: {macro_recall:.4f}")
        print(f"  Weighted F1: {weighted_f1:.4f}")
        print(f"  Loss: {avg_loss:.4f}")

        # 记录到TensorBoard
        self.writer.add_scalar("eval/accuracy", accuracy, self.global_step)
        self.writer.add_scalar("eval/macro_f1", macro_f1, self.global_step)
        self.writer.add_scalar(
            "eval/macro_precision", macro_precision, self.global_step
        )
        self.writer.add_scalar(
            "eval/macro_recall", macro_recall, self.global_step
        )
        self.writer.add_scalar("eval/loss", avg_loss, self.global_step)

        # 保存最佳模型
        if macro_f1 > self.best_f1:
            self.best_f1 = macro_f1
            self.best_acc = accuracy
            self.save_checkpoint("best_f1")
            print(f"🎉 新的最佳F1: {self.best_f1:.4f}")
            print(f"🎉 新的最佳准确率: {self.best_acc:.4f}")

        # Early Stopping检查（只在epoch结束后检查，不在训练过程中检查）
        should_stop = False
        if check_early_stopping:
            current_metric = (
                macro_f1 if self.early_stopping_metric == "f1" else accuracy
            )
            if current_metric > self.early_stopping_best_metric:
                self.early_stopping_best_metric = current_metric
                self.early_stopping_counter = 0
                print(
                    f"✓ Early Stopping: 指标提升到 {current_metric:.4f}, 重置计数器"
                )
            else:
                self.early_stopping_counter += 1
                print(
                    f"⚠️  Early Stopping: 指标未提升 ({current_metric:.4f} <= {self.early_stopping_best_metric:.4f}), 计数器: {self.early_stopping_counter}/{self.early_stopping_patience}"
                )

            # 返回是否应该停止训练
            should_stop = (
                self.early_stopping_counter >= self.early_stopping_patience
            )
        else:
            # 训练过程中的定期评估：只更新best_metric，不检查Early Stopping
            current_metric = (
                macro_f1 if self.early_stopping_metric == "f1" else accuracy
            )
            if current_metric > self.early_stopping_best_metric:
                self.early_stopping_best_metric = current_metric
                self.early_stopping_counter = 0

        return should_stop

    def save_checkpoint(self, name: str):
        """保存checkpoint（保存LoRA权重、分类头和完整state_dict）"""
        checkpoint_dir = self.output_dir / "checkpoints" / name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # 保存LoRA权重（如果使用LoRA）
        if self.config.use_lora and not self.config.use_full_finetuning:
            # 只保存thinker的LoRA adapter，不保存完整模型
            lora_path = checkpoint_dir / "lora_weights"
            self.model.base_model.thinker.save_pretrained(str(lora_path))
            print(f"  ✓ LoRA权重已保存: {lora_path}")

        # 保存分类头
        classifier_path = checkpoint_dir / "classification_head.pt"
        torch.save(self.model.classification_head.state_dict(), classifier_path)
        print(f"  ✓ 分类头已保存: {classifier_path}")

        # 保存完整state_dict（合并后的LoRA权重，用于直接推理）
        if self.config.use_lora and not self.config.use_full_finetuning:
            try:
                from peft import PeftModel

                # 保存当前thinker的引用
                original_thinker = self.model.base_model.thinker

                # 如果是PeftModel，合并LoRA权重
                if isinstance(original_thinker, PeftModel):
                    # 关键：在合并之前，先获取base model的引用
                    # 这样我们可以在合并后从原始base model重新加载LoRA adapter
                    base_model = original_thinker.get_base_model()

                    # 合并LoRA权重到base model（这会修改thinker，但我们已经保存了LoRA adapter）
                    merged_thinker = original_thinker.merge_and_unload()

                    # 保存完整的state_dict（包括合并后的base model和classification_head）
                    full_state_dict = {
                        "base_model_thinker": merged_thinker.state_dict(),
                        "classification_head": self.model.classification_head.state_dict(),
                    }

                    full_model_path = checkpoint_dir / "full_model.pt"
                    torch.save(full_state_dict, full_model_path)
                    print(f"  ✓ 完整模型state_dict已保存: {full_model_path}")

                    # 重新加载LoRA adapter（恢复训练状态）
                    # 关键：从原始的base model重新加载，而不是从merged_thinker
                    # 这样可以确保LoRA adapter被正确加载，不会叠加权重
                    lora_path = checkpoint_dir / "lora_weights"
                    if lora_path.exists():
                        # 在重新加载之前，保存当前优化器的学习率（用于重新创建优化器）
                        current_lr = self.optimizer.param_groups[0]["lr"]

                        # 从原始base model重新加载LoRA adapter
                        self.model.base_model.thinker = (
                            PeftModel.from_pretrained(
                                base_model,
                                str(lora_path),
                            )
                        )
                        print(
                            f"  ✓ LoRA adapter已重新加载（从原始base model，恢复训练状态）"
                        )

                        # 关键修复：重新加载后，需要重新创建优化器
                        # 因为模型参数对象已被替换，直接更新param_groups会导致优化器state不一致
                        optimizer_params = [
                            p
                            for p in self.model.parameters()
                            if p.requires_grad
                        ]
                        if len(optimizer_params) > 0:
                            # 重新创建优化器，使用新的参数引用
                            if self.config.optimizer == "adamw":
                                self.optimizer = torch.optim.AdamW(
                                    optimizer_params,
                                    lr=current_lr,  # 保持当前学习率
                                    betas=(
                                        self.config.adam_beta1,
                                        self.config.adam_beta2,
                                    ),
                                    eps=self.config.adam_epsilon,
                                    weight_decay=self.config.stage1_weight_decay,
                                )
                                print(
                                    f"  ✓ 优化器已重新创建（{len(optimizer_params)} 个可训练参数，lr={current_lr:.2e}）"
                                )
                            else:
                                raise ValueError(
                                    f"Unknown optimizer: {self.config.optimizer}"
                                )
                    else:
                        # 如果lora_weights不存在，使用合并后的模型（但这不是PeftModel，可能影响训练）
                        self.model.base_model.thinker = merged_thinker
                        print(
                            f"  ⚠️ 警告: 无法重新加载LoRA adapter，使用合并后的模型"
                        )
                        # 即使使用merged_thinker，也需要重新创建优化器
                        current_lr = self.optimizer.param_groups[0]["lr"]
                        optimizer_params = [
                            p
                            for p in self.model.parameters()
                            if p.requires_grad
                        ]
                        if len(optimizer_params) > 0:
                            if self.config.optimizer == "adamw":
                                self.optimizer = torch.optim.AdamW(
                                    optimizer_params,
                                    lr=current_lr,
                                    betas=(
                                        self.config.adam_beta1,
                                        self.config.adam_beta2,
                                    ),
                                    eps=self.config.adam_epsilon,
                                    weight_decay=self.config.stage1_weight_decay,
                                )
                                print(
                                    f"  ✓ 优化器已重新创建（{len(optimizer_params)} 个可训练参数，lr={current_lr:.2e}）"
                                )

                    # 清理
                    del merged_thinker, full_state_dict
                else:
                    # 如果不是PeftModel，直接保存state_dict
                    full_state_dict = {
                        "base_model_thinker": original_thinker.state_dict(),
                        "classification_head": self.model.classification_head.state_dict(),
                    }
                    full_model_path = checkpoint_dir / "full_model.pt"
                    torch.save(full_state_dict, full_model_path)
                    print(f"  ✓ 完整模型state_dict已保存: {full_model_path}")

                import gc

                gc.collect()

            except Exception as e:
                print(f"  ⚠️ 保存完整state_dict失败: {e}")
                print(f"  将继续使用LoRA adapter（不影响训练）")
                import traceback

                traceback.print_exc()

        # 保存训练状态（不包含完整模型权重）
        import dataclasses

        config_dict = (
            dataclasses.asdict(self.config)
            if hasattr(self.config, "__dataclass_fields__")
            else None
        )

        torch.save(
            {
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": (
                    self.scheduler.state_dict() if self.scheduler else None
                ),
                "global_step": self.global_step,
                "best_f1": self.best_f1,
                "best_acc": self.best_acc,
                "config_dict": config_dict,
            },
            checkpoint_dir / "training_state.pt",
        )
        print(f"  ✓ 训练状态已保存: {checkpoint_dir / 'training_state.pt'}")

        print(f"✅ Checkpoint已保存: {checkpoint_dir}")

    def train(self):
        """开始训练"""
        epochs = self.config.stage1_epochs
        print(f"\n开始训练...")
        print(f"  - Epochs: {epochs}")
        if self.early_stopping_enabled:
            print(
                f"  - Early Stopping: 启用, patience={self.early_stopping_patience}, metric={self.early_stopping_metric}"
            )
        else:
            print(f"  - Early Stopping: 禁用（将训练满{epochs}个epoch）")
        print(f"  - Batch size: {self.config.stage1_batch_size}")
        print(f"  - 总步数: {len(self.train_loader) * epochs}")
        print()

        for epoch in range(1, epochs + 1):
            avg_loss = self.train_epoch(epoch)
            print(f"Epoch {epoch} 完成, 平均损失: {avg_loss:.4f}")

            # 每个epoch结束后评估
            should_stop = self.evaluate()
            self.model.train()

            # Early Stopping检查（如果启用）
            if self.early_stopping_enabled and should_stop:
                print(f"\n{'='*70}")
                print(f"Early Stopping触发!")
                print(
                    f"  连续 {self.early_stopping_patience} 个epoch验证集{self.early_stopping_metric}未提升"
                )
                print(
                    f"  最佳{self.early_stopping_metric}: {self.early_stopping_best_metric:.4f}"
                )
                print(f"  在第 {epoch} 个epoch停止训练")
                print(f"{'='*70}")
                break

        # 训练完成，在测试集上进行最终评估
        print(f"\n{'='*70}")
        print(f"训练完成! 现在在测试集上进行最终评估...")
        if (
            self.early_stopping_enabled
            and self.early_stopping_counter >= self.early_stopping_patience
        ):
            print(f"  (训练因Early Stopping提前结束)")
        print(f"{'='*70}\n")

        # 从checkpoint加载最佳模型状态进行测试集评估（确保与保存的checkpoint一致）
        # 关键修复：像评估脚本一样，从全新模型开始加载，而不是使用训练过程中的模型
        # 这样可以避免多个adapters的问题，确保与评估脚本的行为完全一致
        best_f1_checkpoint = self.output_dir / "checkpoints" / "best_f1"
        if best_f1_checkpoint.exists():
            print(f"从checkpoint加载最佳模型状态 (F1={self.best_f1:.4f})")
            print(f"Checkpoint路径: {best_f1_checkpoint}")
            print(f"  注意：从全新模型开始加载，确保与评估脚本的行为一致")

            # 从全新模型开始加载（与评估脚本完全一致）
            from speech_sentiment.model import (
                QwenOmniForSentimentClassification,
            )

            eval_model = QwenOmniForSentimentClassification(
                config=self.config,
                model_path=self.config.model_path,
            )

            # 从checkpoint加载模型（与评估脚本使用相同的方式）
            if self.config.use_lora and not self.config.use_full_finetuning:
                # LoRA模式：加载LoRA权重和分类头
                # 关键：使用与评估脚本完全相同的逻辑
                lora_path = best_f1_checkpoint / "lora_weights"
                if lora_path.exists():
                    print(f"  加载LoRA权重: {lora_path}")
                    from peft import (
                        PeftModel,
                        get_peft_model,
                        LoraConfig,
                        TaskType,
                    )

                    # 首先，检查model.base_model.thinker是否已经是PeftModel
                    # 新模型不会是PeftModel，所以会先转换（与评估脚本一致）
                    if not isinstance(eval_model.base_model.thinker, PeftModel):
                        print(
                            f"  将base_model.thinker转换为PeftModel（与评估脚本一致）..."
                        )
                        # 创建一个与训练时相同的LoRA配置
                        lora_config = LoraConfig(
                            r=self.config.lora_r,
                            lora_alpha=self.config.lora_alpha,
                            target_modules=self.config.lora_target_modules,
                            lora_dropout=self.config.lora_dropout,
                            bias="none",
                            task_type=TaskType.CAUSAL_LM,
                        )
                        eval_model.base_model.thinker = get_peft_model(
                            eval_model.base_model.thinker, lora_config
                        )
                        print(f"  ✓ base_model.thinker已转换为PeftModel")

                    # 现在，在PeftModel上加载保存的LoRA权重（与评估脚本的行为一致）
                    print(
                        f"  在PeftModel上加载保存的LoRA权重（与评估脚本一致）..."
                    )
                    eval_model.base_model.thinker = PeftModel.from_pretrained(
                        eval_model.base_model.thinker,
                        str(lora_path),
                    )
                    print(
                        f"  ✓ LoRA权重已加载（PeftModel模式，与评估脚本一致）"
                    )
                else:
                    print(f"  ⚠️  未找到LoRA权重目录 {lora_path}")

                classifier_path = best_f1_checkpoint / "classification_head.pt"
                if classifier_path.exists():
                    print(f"  加载分类头: {classifier_path}")
                    classifier_state = torch.load(
                        classifier_path, map_location="cpu", weights_only=False
                    )
                    eval_model.classification_head.load_state_dict(
                        classifier_state, strict=False
                    )
                    print(f"  ✓ 分类头已加载")
                else:
                    print(f"  ⚠️  未找到分类头文件 {classifier_path}")
            else:
                # 全量微调模式：从checkpoint加载完整模型
                print(f"  加载完整模型权重...")
                # 这里可以添加全量微调模式的加载逻辑
                pass

            # 将模型移动到正确的设备
            eval_model = eval_model.to(self.device)
            eval_model.eval()

            # 使用新加载的模型进行评估
            self.model = eval_model

            print(f"最佳验证集F1: {self.best_f1:.4f}")
            print(f"最佳验证集准确率: {self.best_acc:.4f}\n")
        else:
            print("⚠️ 警告: 未找到最佳模型checkpoint，使用当前模型状态进行评估")
            print(f"  这可能导致测试集评估结果不准确！")
            print(f"  最佳验证集F1: {self.best_f1:.4f}")
            print(f"  最佳验证集准确率: {self.best_acc:.4f}\n")
            # 确保模型在eval模式
            self.model.eval()

        # 在测试集上评估（如果有测试集）
        if self.test_loader is not None:
            print("\n" + "=" * 70)
            print("测试集最终评估")
            print("=" * 70)
            test_metrics = self.evaluator.evaluate(
                model=self.model,
                dataloader=self.test_loader,
                device="cuda",
            )

            # 打印测试集指标
            self.evaluator.print_metrics(test_metrics)

            # 生成测试集报告
            test_report_dir = self.output_dir / "test_reports"
            test_report_dir.mkdir(exist_ok=True)
            self.evaluator.generate_report(
                test_metrics,
                str(test_report_dir),
                prefix="final_test",
                add_timestamp=False,
            )

            print(f"\n{'='*70}")
            print(f"Stage 1文本训练完成!")
            print(f"\n验证集最佳指标:")
            print(f"  - 最佳F1: {self.best_f1:.4f}")
            print(f"  - 最佳准确率: {self.best_acc:.4f}")
            print(f"\n测试集最终指标:")
            print(f"  - 准确率: {test_metrics['accuracy']:.4f}")
            print(f"  - 宏平均F1: {test_metrics['macro_f1']:.4f}")
            print(f"\n输出目录: {self.output_dir}")
            print(f"  - 验证集报告: {self.output_dir}/eval_reports/")
            print(f"  - 测试集报告: {self.output_dir}/test_reports/")
            print(f"{'='*70}\n")
        else:
            print(f"\n{'='*70}")
            print(f"Stage 1文本训练完成!")
            print(f"\n验证集最佳指标:")
            print(f"  - 最佳F1: {self.best_f1:.4f}")
            print(f"  - 最佳准确率: {self.best_acc:.4f}")
            print(f"\n⚠️ 注意: 未找到测试集，跳过测试集评估")
            print(f"\n输出目录: {self.output_dir}")
            print(f"  - 验证集报告: {self.output_dir}/eval_reports/")
            print(f"{'='*70}\n")

        self.writer.close()


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="Stage 1文本训练（LoRA）")
    parser.add_argument(
        "--model_type",
        type=str,
        default=None,
        choices=["Qwen2.5-Omni-3B", "Qwen2.5-Omni-7B"],
        help="模型类型: Qwen2.5-Omni-3B 或 Qwen2.5-Omni-7B (默认使用config.py中的配置)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Batch size (默认使用config.py中的配置)",
    )
    parser.add_argument(
        "--train_data",
        type=str,
        default=None,
        help="训练数据文件路径（默认使用config.py中的配置）",
    )

    args = parser.parse_args()

    # 加载配置
    config = get_config()

    # 如果指定了模型类型，覆盖配置
    if args.model_type:
        config.model_type = args.model_type
        config.model_path = "path/to/model"
        print(f"使用指定的模型类型: {args.model_type}")

    # 如果指定了batch size，覆盖配置
    if args.batch_size:
        config.stage1_batch_size = args.batch_size
        print(f"使用指定的batch size: {args.batch_size}")

    # 如果指定了训练数据，传递给训练器
    if args.train_data:
        print(f"使用指定的训练数据: {args.train_data}")
        # 创建训练器时传入train_data_file参数
        trainer = Stage1TextTrainer(config, train_data_file=args.train_data)
    else:
        # 创建训练器（使用默认数据）
        trainer = Stage1TextTrainer(config)

    # 开始训练
    trainer.train()


if __name__ == "__main__":
    main()
