import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from pathlib import Path
from datetime import datetime
import json
from tqdm import tqdm
import sys
import os
import dataclasses

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from speech_sentiment.configs.config import get_config
from speech_sentiment.model import QwenInstructForSentimentClassification
from speech_sentiment.dataset_text import TextSentimentDataset, collate_text_fn
from speech_sentiment.evaluate import SentimentEvaluator


class TextLoRATrainer:
    """Qwen2.5-Instruct 文本LoRA训练器"""

    def __init__(self, config, train_data_file=None):
        self.config = config
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self._set_seed(config.seed)

        model_name = config.get_model_short_name()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = (
            Path(config.output_dir)
            / f"supervised_{model_name}_text_lora"
            / timestamp
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"Qwen2.5-Instruct 文本LoRA训练")
        print(f"{'='*60}")
        print(f"模型: {config.model_type}")
        print(f"输出目录: {self.output_dir}")

        self._load_datasets(train_data_file)
        self._init_model()
        self._setup_optimizer()
        self._setup_scheduler()

        self.evaluator = SentimentEvaluator(
            class_names=config.class_names,
            result_dir=self.output_dir / "eval_reports",
        )

        self.global_step = 0
        self.best_f1 = 0.0
        self.best_acc = 0.0

        self.early_stopping_enabled = config.early_stopping_enabled
        self.early_stopping_patience = config.early_stopping_patience
        self.early_stopping_metric = config.early_stopping_metric
        self.early_stopping_counter = 0
        self.early_stopping_best_metric = 0.0

        from torch.utils.tensorboard import SummaryWriter

        self.writer = SummaryWriter(log_dir=self.output_dir / "tensorboard")

    def _set_seed(self, seed: int):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        import numpy as np

        np.random.seed(seed)
        import random

        random.seed(seed)
        print(f"  随机种子已设置: {seed}")

    def _load_datasets(self, train_data_file=None):
        print(f"\n加载文本数据集...")

        if train_data_file is None:
            train_data_file = self.config.train_data

        if not Path(train_data_file).exists():
            raise FileNotFoundError(f"训练数据文件不存在: {train_data_file}")

        full_dataset = TextSentimentDataset(
            data_file=train_data_file,
            label_names=self.config.class_names,
            is_labeled=True,
        )

        val_size = int(len(full_dataset) * self.config.val_split_ratio)
        train_size = len(full_dataset) - val_size

        train_dataset, val_dataset = random_split(
            full_dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(self.config.val_split_seed),
        )

        print(f"  训练集: {len(train_dataset)} 样本")
        print(f"  验证集: {len(val_dataset)} 样本")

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

        # 加载测试集
        test_data_file = self.config.test_data_text
        self.test_loader = None
        if Path(test_data_file).exists():
            with open(test_data_file, "r") as f:
                first_line = f.readline()
                test_sample = json.loads(first_line)
                if "text" in test_sample or "input_text" in test_sample:
                    test_dataset = TextSentimentDataset(
                        data_file=test_data_file,
                        label_names=self.config.class_names,
                        is_labeled=True,
                    )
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
                    print(f"  测试集: 格式不匹配（跳过）")
        else:
            print(f"  测试集: 未找到 {test_data_file}（跳过）")

    def _init_model(self):
        print(f"\n初始化模型（LoRA微调）...")
        self.model = QwenInstructForSentimentClassification(
            config=self.config,
            model_path=self.config.model_path,
        )
        self.model = self.model.to(self.device)
        print(f"  模型已移动到: {self.device}")

    def _setup_optimizer(self):
        print(f"\n设置优化器...")
        optimizer_params = [
            p for p in self.model.parameters() if p.requires_grad
        ]
        lr = self.config.stage1_learning_rate

        print(f"  - 训练模式: LoRA微调")
        print(f"  - Batch size: {self.config.stage1_batch_size}")
        print(f"  - 学习率: {lr}")
        print(f"  - 可训练参数数: {sum(p.numel() for p in optimizer_params):,}")

        if self.config.optimizer == "adamw":
            self.optimizer = torch.optim.AdamW(
                optimizer_params,
                lr=lr,
                betas=(self.config.adam_beta1, self.config.adam_beta2),
                eps=self.config.adam_epsilon,
                weight_decay=self.config.stage1_weight_decay,
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.config.optimizer}")

    def _setup_scheduler(self):
        epochs = self.config.stage1_epochs
        total_steps = len(self.train_loader) * epochs
        warmup_ratio = self.config.stage1_warmup_ratio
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

            outputs = self.model.forward_text(texts=texts, labels=labels)
            loss = outputs["loss"]
            logits = outputs["logits"]

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.max_grad_norm
            )

            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            self.optimizer.zero_grad()

            self.global_step += 1

            total_loss += loss.item()
            predictions = torch.argmax(logits, dim=-1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            current_lr = self.optimizer.param_groups[0]["lr"]
            pbar.set_postfix(
                {
                    "loss": f"{total_loss / (batch_idx + 1):.4f}",
                    "acc": f"{100. * correct / total:.2f}%",
                    "lr": f"{current_lr:.2e}",
                }
            )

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

            if self.global_step % self.config.eval_steps == 0:
                self.evaluate(check_early_stopping=False)
                self.model.train()

            if self.global_step % self.config.save_steps == 0:
                self.save_checkpoint(f"step_{self.global_step}")

        return total_loss / len(self.train_loader)

    def evaluate(self, check_early_stopping=True):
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

        self.writer.add_scalar("eval/accuracy", accuracy, self.global_step)
        self.writer.add_scalar("eval/macro_f1", macro_f1, self.global_step)
        self.writer.add_scalar(
            "eval/macro_precision", macro_precision, self.global_step
        )
        self.writer.add_scalar(
            "eval/macro_recall", macro_recall, self.global_step
        )
        self.writer.add_scalar("eval/loss", avg_loss, self.global_step)

        if macro_f1 > self.best_f1:
            self.best_f1 = macro_f1
            self.best_acc = accuracy
            self.save_checkpoint("best_f1")
            print(f"  新的最佳F1: {self.best_f1:.4f}")
            print(f"  新的最佳准确率: {self.best_acc:.4f}")

        should_stop = False
        if check_early_stopping:
            current_metric = (
                macro_f1 if self.early_stopping_metric == "f1" else accuracy
            )
            if current_metric > self.early_stopping_best_metric:
                self.early_stopping_best_metric = current_metric
                self.early_stopping_counter = 0
            else:
                self.early_stopping_counter += 1
            should_stop = (
                self.early_stopping_counter >= self.early_stopping_patience
            )
        else:
            current_metric = (
                macro_f1 if self.early_stopping_metric == "f1" else accuracy
            )
            if current_metric > self.early_stopping_best_metric:
                self.early_stopping_best_metric = current_metric
                self.early_stopping_counter = 0

        return should_stop

    def save_checkpoint(self, name: str):
        checkpoint_dir = self.output_dir / "checkpoints" / name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # 保存LoRA权重
        if self.config.use_lora and not self.config.use_full_finetuning:
            lora_path = checkpoint_dir / "lora_weights"
            self.model.base_model.save_pretrained(str(lora_path))
            print(f"  LoRA权重已保存: {lora_path}")

        # 保存分类头
        classifier_path = checkpoint_dir / "classification_head.pt"
        torch.save(self.model.classification_head.state_dict(), classifier_path)
        print(f"  分类头已保存: {classifier_path}")

        # 保存完整模型state_dict (LoRA合并版)
        if self.config.use_lora and not self.config.use_full_finetuning:
            try:
                from peft import PeftModel

                original_model = self.model.base_model
                if isinstance(original_model, PeftModel):
                    base_model_ref = original_model.get_base_model()

                    merged_model = original_model.merge_and_unload()
                    full_state_dict = {
                        "base_model": merged_model.state_dict(),
                        "classification_head": self.model.classification_head.state_dict(),
                    }
                    full_model_path = checkpoint_dir / "full_model.pt"
                    torch.save(full_state_dict, full_model_path)
                    print(f"  完整模型state_dict已保存: {full_model_path}")

                    # 重新加载LoRA adapter恢复训练状态
                    lora_path = checkpoint_dir / "lora_weights"
                    if lora_path.exists():
                        current_lr = self.optimizer.param_groups[0]["lr"]

                        self.model.base_model = PeftModel.from_pretrained(
                            base_model_ref,
                            str(lora_path),
                        )

                        optimizer_params = [
                            p
                            for p in self.model.parameters()
                            if p.requires_grad
                        ]
                        if (
                            len(optimizer_params) > 0
                            and self.config.optimizer == "adamw"
                        ):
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
                            print(f"  优化器已重新创建 (lr={current_lr:.2e})")

                    del merged_model, full_state_dict
                    import gc

                    gc.collect()

            except Exception as e:
                print(f"  保存完整state_dict失败: {e}")
                import traceback

                traceback.print_exc()

        # 保存训练状态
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
        print(f"  Checkpoint已保存: {checkpoint_dir}")

    def _load_best_for_eval(self):
        """从best_f1 checkpoint加载全新模型用于最终评估"""
        best_f1_checkpoint = self.output_dir / "checkpoints" / "best_f1"
        if not best_f1_checkpoint.exists():
            print("  未找到最佳模型checkpoint，使用当前模型状态")
            self.model.eval()
            return

        print(f"从checkpoint加载最佳模型 (F1={self.best_f1:.4f})")
        from speech_sentiment.model import (
            QwenInstructForSentimentClassification,
        )
        from peft import PeftModel
        import copy

        eval_config = copy.deepcopy(self.config)
        eval_config.use_lora = False

        eval_model = QwenInstructForSentimentClassification(
            config=eval_config,
            model_path=self.config.model_path,
        )

        if self.config.use_lora and not self.config.use_full_finetuning:
            lora_path = best_f1_checkpoint / "lora_weights"
            if lora_path.exists():
                eval_model.base_model = PeftModel.from_pretrained(
                    eval_model.base_model,
                    str(lora_path),
                )
                print(f"  LoRA权重已加载（单层 adapter）")

            classifier_path = best_f1_checkpoint / "classification_head.pt"
            if classifier_path.exists():
                classifier_state = torch.load(
                    classifier_path, map_location="cpu", weights_only=False
                )
                eval_model.classification_head.load_state_dict(
                    classifier_state, strict=False
                )
                print(f"  分类头已加载")

        eval_model = eval_model.to(self.device)
        eval_model.eval()
        self.model = eval_model

    def train(self):
        epochs = self.config.stage1_epochs
        print(f"\n开始训练...")
        print(f"  - Epochs: {epochs}")
        if self.early_stopping_enabled:
            print(
                f"  - Early Stopping: 启用, patience={self.early_stopping_patience}"
            )
        else:
            print(f"  - Early Stopping: 禁用（训练满{epochs}个epoch）")
        print(f"  - Batch size: {self.config.stage1_batch_size}")
        print(f"  - 总步数: {len(self.train_loader) * epochs}")
        print()

        for epoch in range(1, epochs + 1):
            avg_loss = self.train_epoch(epoch)
            print(f"Epoch {epoch} 完成, 平均损失: {avg_loss:.4f}")

            should_stop = self.evaluate()
            self.model.train()

            if self.early_stopping_enabled and should_stop:
                print(f"\nEarly Stopping触发! 在第 {epoch} 个epoch停止")
                break

        # 最终评估
        print(f"\n{'='*70}")
        print(f"训练完成! 加载最佳模型进行测试集评估...")
        print(f"{'='*70}\n")

        self._load_best_for_eval()

        if self.test_loader is not None:
            print("\n" + "=" * 70)
            print("测试集最终评估")
            print("=" * 70)
            test_metrics = self.evaluator.evaluate(
                model=self.model,
                dataloader=self.test_loader,
                device="cuda",
            )
            self.evaluator.print_metrics(test_metrics)

            test_report_dir = self.output_dir / "test_reports"
            test_report_dir.mkdir(exist_ok=True)
            self.evaluator.generate_report(
                test_metrics,
                str(test_report_dir),
                prefix="final_test",
                add_timestamp=False,
            )

            print(f"\n{'='*70}")
            print(f"训练完成!")
            print(f"\n验证集最佳指标:")
            print(f"  - 最佳F1: {self.best_f1:.4f}")
            print(f"  - 最佳准确率: {self.best_acc:.4f}")
            print(f"\n测试集最终指标:")
            print(f"  - 准确率: {test_metrics['accuracy']:.4f}")
            print(f"  - 宏平均F1: {test_metrics['macro_f1']:.4f}")
            print(f"\n输出目录: {self.output_dir}")
            print(f"{'='*70}\n")
        else:
            print(f"\n{'='*70}")
            print(f"训练完成!")
            print(f"  - 最佳F1: {self.best_f1:.4f}")
            print(f"  - 最佳准确率: {self.best_acc:.4f}")
            print(f"  - 未找到测试集，跳过测试集评估")
            print(f"\n输出目录: {self.output_dir}")
            print(f"{'='*70}\n")

        self.writer.close()


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Qwen2.5-Instruct 文本LoRA训练"
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default=None,
        choices=["Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct"],
        help="模型类型",
    )
    parser.add_argument(
        "--batch_size", type=int, default=None, help="Batch size"
    )
    parser.add_argument(
        "--train_data", type=str, default=None, help="训练数据文件路径"
    )
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数")
    parser.add_argument("--lr", type=float, default=None, help="学习率")
    parser.add_argument(
        "--warmup_ratio", type=float, default=None, help="Warmup比例"
    )
    parser.add_argument(
        "--early_stopping", action="store_true", help="启用 early stopping"
    )

    args = parser.parse_args()

    config = get_config()

    if args.model_type:
        config.model_type = args.model_type
        config.model_path = f"path/to/model"
        print(f"使用模型: {args.model_type}")

    if args.batch_size:
        config.stage1_batch_size = args.batch_size
        print(f"Batch size: {args.batch_size}")

    if args.epochs:
        config.stage1_epochs = args.epochs
        print(f"Epochs: {args.epochs}")

    if args.lr:
        config.stage1_learning_rate = args.lr
        print(f"学习率: {args.lr}")

    if args.warmup_ratio is not None:
        config.stage1_warmup_ratio = args.warmup_ratio
        print(f"Warmup比例: {args.warmup_ratio}")

    if args.early_stopping:
        config.early_stopping_enabled = True
        print(f"Early stopping: 启用")

    train_data_file = args.train_data if args.train_data else None
    if train_data_file:
        print(f"训练数据: {train_data_file}")

    trainer = TextLoRATrainer(config, train_data_file=train_data_file)
    trainer.train()


if __name__ == "__main__":
    main()
