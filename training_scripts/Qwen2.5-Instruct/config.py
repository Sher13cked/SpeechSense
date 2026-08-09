from dataclasses import dataclass, field
from typing import List


@dataclass
class SentimentConfig:
    """文本情感分类任务配置（Qwen2.5-Instruct）"""

    # ========== 任务配置 ==========
    task_name: str = "text_sentiment_classification"
    num_classes: int = 8
    class_names: List[str] = field(
        default_factory=lambda: [
            "confident",
            "nervous",
            "warm",
            "apathetic",
            "passionate",
            "impatient",
            "sarcastic",
            "neutral",
        ]
    )

    # ========== 模型配置 ==========
    model_type: str = "Qwen2.5-7B-Instruct"
    model_path: str = "./models/Qwen2.5-7B-Instruct"
    use_flash_attention: bool = True

    def get_model_short_name(self) -> str:
        if "3B" in self.model_type:
            return "3B"
        elif "7B" in self.model_type:
            return "7B"
        return "unknown"

    # ========== 训练模式 ==========
    use_full_finetuning: bool = False
    use_lora: bool = True

    # ========== LoRA配置（与Omni版完全一致）==========
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )

    # ========== 数据配置 ==========
    train_data: str = "path/to/train/data.jsonl"
    test_data_text: str = "path/to/test/data.jsonl"

    val_split_ratio: float = 0.2
    val_split_seed: int = 42

    # ========== 训练超参（与Omni版完全一致）==========
    stage1_epochs: int = 10
    stage1_batch_size: int = 4
    stage1_learning_rate: float = 2e-4
    stage1_warmup_ratio: float = 0.1
    stage1_weight_decay: float = 0.01

    # ========== 优化器 ==========
    optimizer: str = "adamw"
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0

    # ========== 学习率调度 ==========
    lr_scheduler_type: str = "cosine"

    # ========== 评估和保存 ==========
    eval_steps: int = 50
    save_steps: int = 100
    save_total_limit: int = 3
    logging_steps: int = 10

    # ========== 输出路径 ==========
    output_dir: str = "path/to/checkpoints"
    log_dir: str = "path/to/logs"

    # ========== 其他 ==========
    seed: int = 42
    fp16: bool = False
    bf16: bool = True
    gradient_accumulation_steps: int = 2
    gradient_checkpointing: bool = True
    dataloader_num_workers: int = 4

    # ========== Early Stopping ==========
    early_stopping_enabled: bool = False
    early_stopping_patience: int = 3
    early_stopping_metric: str = "f1"


def get_config() -> SentimentConfig:
    return SentimentConfig()
