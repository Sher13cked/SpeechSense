import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import os
import sys
import argparse
from pathlib import Path
from tqdm import tqdm
import json
from datetime import datetime
import numpy as np


from speech_sentiment.configs.config import get_config
from speech_sentiment.dataset import create_dataloaders
from speech_sentiment.model import QwenOmniForSentimentClassification
from speech_sentiment.evaluate import SentimentEvaluator


class Trainer:
    """Stage 1训练器"""

    def __init__(self, config, args):
        self.config = config
        self.args = args

        # 设置随机种子
        self._set_seed(config.seed)

        # 创建输出目录（包含模型名称和训练模式）
        model_name = config.get_model_short_name()  # 例如: "3B" 或 "7B"
        training_mode = "full" if config.use_full_finetuning else "lora"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # 新命名规则: supervised_{参数量}_{输入类型}_{训练模式}
        self.output_dir = (
            Path(config.output_dir)
            / f"supervised_{model_name}_audio_{training_mode}"
            / timestamp
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 创建TensorBoard writer
        self.writer = SummaryWriter(
            log_dir=str(self.output_dir / "tensorboard")
        )

        # 保存配置
        self._save_config()

        # 加载数据
        print("\n加载数据...")
        self.train_loader, self.val_loader, _, self.test_loader = (
            create_dataloaders(config, stage="stage1", use_val_split=True)
        )

        # 加载模型
        print("\n加载模型...")
        self.model = QwenOmniForSentimentClassification(config)
        self.model = self.model.cuda()

        # 设置优化器
        self._setup_optimizer()

        # 设置学习率调度器
        self._setup_scheduler()

        # 评估器
        self.evaluator = SentimentEvaluator(config.class_names)

        # 训练状态
        self.global_step = 0
        self.best_f1 = 0.0
        self.best_acc = 0.0
        self.best_model_state = None  # 保存最佳模型状态

        # Early Stopping配置（默认禁用）
        self.early_stopping_enabled = getattr(
            config, "early_stopping_enabled", False
        )
        self.early_stopping_patience = getattr(
            config, "early_stopping_patience", 3
        )
        self.early_stopping_metric = getattr(
            config, "early_stopping_metric", "f1"
        )  # 'f1' 或 'accuracy'
        self.early_stopping_counter = 0
        self.early_stopping_best_metric = 0.0

        print(f"\n训练设置:")
        print(
            f"  - 训练模式: {'全量微调 (Full Fine-tuning)' if config.use_full_finetuning else 'LoRA微调'}"
        )
        print(f"  - 输出目录: {self.output_dir}")
        print(f"  - 训练批次数: {len(self.train_loader)}")
        print(f"  - 验证批次数: {len(self.val_loader)}")
        print(f"  - 测试批次数: {len(self.test_loader)} (仅最终评估)")
        print(
            f"  - 总训练步数: {len(self.train_loader) * config.stage1_epochs}"
        )

    def _set_seed(self, seed: int):
        """设置随机种子"""
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        import random

        random.seed(seed)

    def _save_config(self):
        """保存配置"""
        import dataclasses

        config_dict = dataclasses.asdict(self.config)

        with open(self.output_dir / "config.json", "w") as f:
            json.dump(config_dict, f, indent=2)

    def _setup_optimizer(self):
        """设置优化器"""
        # 根据训练模式选择学习率和梯度累积步数
        if self.config.use_full_finetuning:
            base_lr = self.config.stage1_learning_rate_full
            # 分类头使用更大的学习率（通常是base_lr的5-10倍）
            classifier_lr = self.config.stage1_learning_rate_full * 5
            gradient_accumulation_steps = (
                self.config.gradient_accumulation_steps_full
            )
            print(f"  - 训练模式: 全量微调")
            print(f"  - Batch size: {self.config.stage1_batch_size_full}")
            print(f"  - 梯度累积步数: {gradient_accumulation_steps}")
            if self.config.gradient_checkpointing:
                print(f"  - 梯度检查点: 已启用（节省显存）")

            # 分层学习率：base model和分类头使用不同的学习率
            base_params = []
            classifier_params = []
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                if "classification_head" in name:
                    classifier_params.append(param)
                else:
                    base_params.append(param)

            optimizer_params = [
                {"params": base_params, "lr": base_lr},
                {"params": classifier_params, "lr": classifier_lr},
            ]

            print(f"  - Base model学习率: {base_lr}")
            print(f"  - 分类头学习率: {classifier_lr} (5x base)")
            print(
                f"  - Base model参数数: {sum(p.numel() for p in base_params):,}"
            )
            print(
                f"  - 分类头参数数: {sum(p.numel() for p in classifier_params):,}"
            )
        else:
            learning_rate = self.config.stage1_learning_rate
            gradient_accumulation_steps = (
                self.config.gradient_accumulation_steps
            )
            print(f"  - 训练模式: LoRA微调")
            optimizer_params = [
                p for p in self.model.parameters() if p.requires_grad
            ]
            print(f"  - 学习率: {learning_rate}")
            print(
                f"  - 可训练参数数: {sum(p.numel() for p in optimizer_params):,}"
            )

        # 更新梯度累积步数（如果与配置不同）
        if (
            gradient_accumulation_steps
            != self.config.gradient_accumulation_steps
        ):
            self.config.gradient_accumulation_steps = (
                gradient_accumulation_steps
            )

        if self.config.optimizer == "adamw":
            # 全量微调使用更强的正则化
            weight_decay = (
                getattr(
                    self.config,
                    "stage1_weight_decay_full",
                    self.config.stage1_weight_decay,
                )
                if self.config.use_full_finetuning
                else self.config.stage1_weight_decay
            )
            self.optimizer = torch.optim.AdamW(
                optimizer_params,
                lr=(
                    base_lr
                    if self.config.use_full_finetuning
                    else learning_rate
                ),
                betas=(self.config.adam_beta1, self.config.adam_beta2),
                eps=self.config.adam_epsilon,
                weight_decay=weight_decay,
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.config.optimizer}")

        print(f"  - 优化器: {self.config.optimizer}")

    def _setup_scheduler(self):
        """设置学习率调度器"""
        total_steps = len(self.train_loader) * self.config.stage1_epochs

        if self.config.lr_scheduler_type == "cosine":
            from torch.optim.lr_scheduler import CosineAnnealingLR

            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=total_steps,
                eta_min=1e-6,
            )
        elif self.config.lr_scheduler_type == "linear":
            from torch.optim.lr_scheduler import LinearLR

            self.scheduler = LinearLR(
                self.optimizer,
                start_factor=1.0,
                end_factor=0.01,
                total_iters=total_steps,
            )
        else:
            self.scheduler = None

        print(f"  - 学习率调度: {self.config.lr_scheduler_type}")

    def train_epoch(self, epoch: int):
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
            # 准备数据
            waveforms = batch["waveforms"].cuda()
            labels = batch["labels"].cuda()
            audio_paths = batch["audio_paths"]

            # 前向传播（传递audio_paths以确保正确处理音频）
            outputs = self.model.forward(
                waveforms, labels, audio_paths=audio_paths
            )
            loss = outputs["loss"]
            logits = outputs["logits"]

            # 反向传播
            loss = loss / self.config.gradient_accumulation_steps
            loss.backward()

            # 梯度累积
            if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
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
            total_loss += loss.item() * self.config.gradient_accumulation_steps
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

            # 定期评估（训练过程中不检查Early Stopping）
            if self.global_step % self.config.eval_steps == 0:
                _, _ = self.evaluate(check_early_stopping=False)
                self.model.train()

            # 定期保存
            if self.global_step % self.config.save_steps == 0:
                self.save_checkpoint(f"step_{self.global_step}")

        return total_loss / len(self.train_loader)

    def evaluate(self, check_early_stopping: bool = True):
        """在验证集上评估模型

        Args:
            check_early_stopping: 是否检查Early Stopping（训练过程中的定期评估设为False）
        """
        print("\n" + "=" * 70)
        print(f"验证集评估 (Step {self.global_step})")
        print("=" * 70)

        metrics = self.evaluator.evaluate(
            model=self.model,
            dataloader=self.val_loader,
            device="cuda",
        )

        # 打印指标
        self.evaluator.print_metrics(metrics)

        # 记录到TensorBoard
        self.writer.add_scalar(
            "eval/accuracy", metrics["accuracy"], self.global_step
        )
        self.writer.add_scalar(
            "eval/macro_f1", metrics["macro_f1"], self.global_step
        )
        self.writer.add_scalar(
            "eval/macro_precision", metrics["macro_precision"], self.global_step
        )
        self.writer.add_scalar(
            "eval/macro_recall", metrics["macro_recall"], self.global_step
        )

        if "loss" in metrics:
            self.writer.add_scalar(
                "eval/loss", metrics["loss"], self.global_step
            )

        # 保存最佳模型
        if metrics["macro_f1"] > self.best_f1:
            self.best_f1 = metrics["macro_f1"]
            self.save_checkpoint("best_f1")
            # 保存最佳模型状态信息（用于日志显示）
            self.best_model_state = {
                "step": self.global_step,
                "f1": self.best_f1,
            }
            print(f"🎉 新的最佳F1: {self.best_f1:.4f}")

        if metrics["accuracy"] > self.best_acc:
            self.best_acc = metrics["accuracy"]
            self.save_checkpoint("best_accuracy")
            print(f"🎉 新的最佳准确率: {self.best_acc:.4f}")

        # Early Stopping检查
        should_stop = False
        if self.early_stopping_enabled and check_early_stopping:
            current_metric = (
                metrics["macro_f1"]
                if self.early_stopping_metric == "f1"
                else metrics["accuracy"]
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
            should_stop = (
                self.early_stopping_counter >= self.early_stopping_patience
            )
        elif not check_early_stopping:
            current_metric = (
                metrics["macro_f1"]
                if self.early_stopping_metric == "f1"
                else metrics["accuracy"]
            )
            if current_metric > self.early_stopping_best_metric:
                self.early_stopping_best_metric = current_metric
                self.early_stopping_counter = 0

        # 保存评估报告（训练中不添加时间戳，因为已经有step标识）
        self.evaluator.generate_report(
            metrics,
            output_dir=str(self.output_dir / "eval_reports"),
            prefix=f"step_{self.global_step}_",
            add_timestamp=False,
        )

        # 返回是否应该停止训练
        return metrics, should_stop

    def save_checkpoint(self, name: str):
        """保存检查点"""
        checkpoint_dir = self.output_dir / "checkpoints" / name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # 保存模型（LoRA adapter + 分类头）
        self.model.save_pretrained(str(checkpoint_dir))

        # 保存完整state_dict（合并后的LoRA权重，用于直接推理）
        if self.config.use_lora and not self.config.use_full_finetuning:
            try:
                from peft import PeftModel

                # 保存当前thinker的引用
                original_thinker = self.model.base_model.thinker

                # 如果是PeftModel，合并LoRA权重
                if isinstance(original_thinker, PeftModel):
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
                    # 从刚保存的lora_weights重新加载
                    lora_path = checkpoint_dir / "lora_weights"
                    if lora_path.exists():
                        self.model.base_model.thinker = (
                            PeftModel.from_pretrained(
                                merged_thinker,
                                str(lora_path),
                            )
                        )
                        print(f"  ✓ LoRA adapter已重新加载（恢复训练状态）")
                    else:
                        # 如果lora_weights不存在，使用合并后的模型（但这不是PeftModel，可能影响训练）
                        self.model.base_model.thinker = merged_thinker
                        print(
                            f"  ⚠️ 警告: 无法重新加载LoRA adapter，使用合并后的模型"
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

        # 保存训练状态
        state = {
            "global_step": self.global_step,
            "best_f1": self.best_f1,
            "best_acc": self.best_acc,
            "optimizer_state": self.optimizer.state_dict(),
        }

        if self.scheduler is not None:
            state["scheduler_state"] = self.scheduler.state_dict()

        torch.save(state, checkpoint_dir / "training_state.pt")

        print(f"✅ 检查点已保存到: {checkpoint_dir}")

    def train(self):
        """完整的训练流程"""
        epochs = self.config.stage1_epochs
        print(f"\n{'='*70}")
        print(f"开始Stage 1训练 - 监督学习")
        print(f"{'='*70}\n")
        print(f"训练配置:")
        print(f"  - Epochs: {epochs}")
        if self.early_stopping_enabled:
            print(
                f"  - Early Stopping: 启用, patience={self.early_stopping_patience}, metric={self.early_stopping_metric}"
            )
        else:
            print(f"  - Early Stopping: 禁用（将训练满{epochs}个epoch）")
        print()

        # 初始评估（不检查Early Stopping）
        print("初始评估...")
        metrics, _ = self.evaluate(check_early_stopping=False)

        # 训练循环
        for epoch in range(1, epochs + 1):
            epoch_loss = self.train_epoch(epoch)

            print(f"\nEpoch {epoch} 完成, 平均损失: {epoch_loss:.4f}")

            # Epoch结束后评估（检查Early Stopping）
            metrics, should_stop = self.evaluate(check_early_stopping=True)

            # 保存epoch检查点
            if epoch % 2 == 0:  # 每2个epoch保存一次
                self.save_checkpoint(f"epoch_{epoch}")

            # Early Stopping检查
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

        # 训练结束，在测试集上进行最终评估
        print(f"\n{'='*70}")
        print(f"训练完成! 现在在测试集上进行最终评估...")
        if (
            self.early_stopping_enabled
            and self.early_stopping_counter >= self.early_stopping_patience
        ):
            print(f"  (训练因Early Stopping提前结束)")
        print(f"{'='*70}\n")

        # 从checkpoint加载最佳模型状态进行测试集评估（确保与保存的checkpoint一致）
        # 使用与评估脚本完全相同的加载逻辑，确保结果一致
        best_f1_checkpoint = self.output_dir / "checkpoints" / "best_f1"
        if best_f1_checkpoint.exists():
            print(f"从checkpoint加载最佳模型状态 (F1={self.best_f1:.4f})")
            print(f"Checkpoint路径: {best_f1_checkpoint}")

            # 从checkpoint加载模型（与评估脚本使用相同的方式）
            if self.config.use_lora and not self.config.use_full_finetuning:
                # LoRA模式：加载LoRA权重和分类头
                # 关键：使用与评估脚本完全相同的逻辑，先检查并转换PeftModel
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
                    # 这与评估脚本的逻辑完全一致
                    if not isinstance(self.model.base_model.thinker, PeftModel):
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
                        self.model.base_model.thinker = get_peft_model(
                            self.model.base_model.thinker, lora_config
                        )
                        print(f"  ✓ base_model.thinker已转换为PeftModel")

                    # 现在，在PeftModel上加载保存的LoRA权重（与评估脚本的行为一致）
                    # 关键：这会替换现有的adapter，与评估脚本的行为一致
                    print(
                        f"  在PeftModel上加载保存的LoRA权重（与评估脚本一致）..."
                    )
                    self.model.base_model.thinker = PeftModel.from_pretrained(
                        self.model.base_model.thinker,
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
                    self.model.classification_head.load_state_dict(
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

            print(f"最佳验证集F1: {self.best_f1:.4f}")
            print(f"最佳验证集准确率: {self.best_acc:.4f}\n")
        else:
            print("⚠️ 警告: 未找到最佳模型checkpoint，使用当前模型状态进行评估")
            print(f"  这可能导致测试集评估结果不准确！")
            print(f"  最佳验证集F1: {self.best_f1:.4f}")
            print(f"  最佳验证集准确率: {self.best_acc:.4f}\n")

        # 确保模型在eval模式
        self.model.eval()

        # 在测试集上评估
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
        print(f"Stage 1训练完成!")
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

        self.writer.close()


def main():
    parser = argparse.ArgumentParser(description="Stage 1: 监督学习训练")
    parser.add_argument(
        "--resume", type=str, default=None, help="从检查点恢复训练"
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default=None,
        choices=["Qwen2.5-Omni-3B", "Qwen2.5-Omni-7B"],
        help="模型类型: Qwen2.5-Omni-3B 或 Qwen2.5-Omni-7B",
    )
    parser.add_argument(
        "--train_data",
        type=str,
        default=None,
        help="训练数据文件路径（默认使用config.py中的配置）",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Batch size（默认使用config.py中的stage1_batch_size）",
    )
    args = parser.parse_args()

    # 加载配置
    config = get_config()

    # 如果指定了模型类型，覆盖配置
    if args.model_type:
        config.model_type = args.model_type
        config.model_path = "path/to/model"
        print(f"使用指定的模型类型: {args.model_type}")

    # 如果指定了训练数据，覆盖配置
    if args.train_data:
        config.labeled_train_data = "path/to/train/data.jsonl"
        print(f"使用指定的训练数据: {args.train_data}")

    # 如果指定了batch size，覆盖配置
    if args.batch_size:
        config.stage1_batch_size = args.batch_size
        print(f"使用指定的Batch size: {args.batch_size}")

    # 检查并禁用flash_attention（如果未安装flash_attn包）
    try:
        import flash_attn

        print("✓ flash_attn 已安装，可以使用 FlashAttention2")
    except ImportError:
        if config.use_flash_attention:
            print("⚠️  警告: flash_attn 未安装，自动禁用 flash_attention")
            print(
                "⚠️  警告: flash_attn 未安装，自动禁用 flash_attention",
                flush=True,
            )
            config.use_flash_attention = False
            print(
                f"✓ flash_attention 已禁用，当前配置: use_flash_attention={config.use_flash_attention}",
                flush=True,
            )

    # 创建训练器
    trainer = Trainer(config, args)

    # 开始训练
    trainer.train()


if __name__ == "__main__":
    main()
