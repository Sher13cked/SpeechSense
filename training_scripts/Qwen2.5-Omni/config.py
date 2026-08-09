"""
配置文件：包含所有训练和模型的超参数
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class SentimentConfig:
    """语音情感分类任务配置"""

    # ========== 任务配置 ==========
    task_name: str = "speech_sentiment_classification"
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
    # 可选: "Qwen2.5-Omni-3B" 或 "Qwen2.5-Omni-7B"
    model_type: str = "Qwen2.5-Omni-7B"  # 使用7B模型进行端到端训练（方案D）
    model_name: str = f"Qwen/{model_type}"
    model_path: str = "path/to/model"
    use_flash_attention: bool = True

    def get_model_short_name(self) -> str:
        """返回模型简称，如 '3B' 或 '7B'"""
        if "3B" in self.model_type:
            return "3B"
        elif "7B" in self.model_type:
            return "7B"
        else:
            return "unknown"

    # ========== 训练模式配置 ==========
    use_full_finetuning: bool = False  # 使用LoRA微调（和3B训练一致）

    # ========== LoRA配置 ==========
    use_lora: bool = True  # 当use_full_finetuning=False时生效
    lora_r: int = 16  # LoRA秩
    lora_alpha: int = 32  # LoRA缩放参数
    lora_dropout: float = 0.05
    # 对Thinker的text部分的注意力层应用LoRA
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )

    # ========== 数据配置 ==========
    # 数据路径 - 使用真实数据集 (my_dataset)
    labeled_train_data: str = "path/to/train/data.jsonl"
    unlabeled_train_data: str = "path/to/unlabeled/data.jsonl"
    # 测试集 - 使用真人标注的benchmark数据集
    test_data: str = "path/to/test/data.jsonl"  # 音频训练使用
    test_data_text: str = "path/to/test/data.jsonl"  # 文本训练使用

    # 数据划分
    val_split_ratio: float = 0.2  # 从训练集中切分20%作为验证集
    val_split_seed: int = 42  # 验证集切分的随机种子

    # 音频参数
    max_audio_length: float = 10.0  # 最大音频长度（秒）
    audio_sample_rate: int = 16000

    # 数据增强
    use_audio_augmentation: bool = True  # 7B模型重新启用数据增强
    augmentation_prob: float = 0.3

    # ========== 训练配置 - 阶段1（监督学习）==========
    stage1_epochs: int = 10
    stage1_epochs_classifier_only: int = 20  # 只训练分类头时使用更多轮数
    stage1_batch_size: int = 4  # 7B LoRA模式使用较小batch（避免OOM）
    stage1_batch_size_full: int = 2  # 全量微调模式建议使用较小batch（避免OOM）
    stage1_learning_rate: float = 2e-4  # LoRA模式的学习率
    stage1_learning_rate_classifier_only: float = (
        5e-5  # 只训练分类头时使用更小的学习率
    )
    stage1_learning_rate_full: float = (
        1e-5  # 全量微调模式的学习率（降低到1e-5以提高稳定性）
    )
    stage1_warmup_steps: int = 100
    stage1_warmup_ratio: float = 0.1  # Warmup比例（前10%步数）
    stage1_weight_decay: float = 0.01
    stage1_weight_decay_full: float = 0.05  # 全量微调使用更强的正则化

    # ========== 训练配置 - 阶段2（半监督学习）==========
    stage2_epochs: int = 5
    stage2_batch_size: int = 8
    stage2_learning_rate: float = 1e-4
    stage2_pseudo_label_threshold: float = 0.8  # 伪标签置信度阈值
    stage2_unlabeled_ratio: float = 3.0  # 无标签:有标签 = 3:1

    # ========== 优化器配置 ==========
    optimizer: str = "adamw"
    weight_decay: float = 0.01  # 权重衰减
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0

    # ========== 学习率调度 ==========
    lr_scheduler_type: str = "cosine"  # ["linear", "cosine", "constant"]

    # ========== 评估和保存 ==========
    eval_steps: int = 50  # 每N步评估一次
    save_steps: int = 100  # 每N步保存一次
    save_total_limit: int = 3  # 最多保存N个checkpoint
    logging_steps: int = 10

    # ========== 输出路径 ==========
    output_dir: str = "path/to/checkpoints"
    log_dir: str = "path/to/logs"
    result_dir: str = "path/to/results"

    # ========== 其他 ==========
    seed: int = 42
    fp16: bool = False
    bf16: bool = True  # 使用bf16精度
    gradient_accumulation_steps: int = 2  # LoRA模式
    gradient_accumulation_steps_full: int = 8  # 全量微调模式建议增加梯度累积
    gradient_checkpointing: bool = (
        True  # 梯度检查点，可以节省显存但会减慢训练速度（全量微调建议开启）
    )
    dataloader_num_workers: int = 4

    # ========== Zero-shot评估配置 ==========
    zero_shot_prompt_template: str = (
        "Listen to this audio and identify the speaker's emotional tone. "
        "Choose one from: {labels}. "
        "Answer with only one word."
    )


@dataclass
class DataConfig:
    """数据格式说明

    labeled_train.json / test.json 格式:
    [
        {
            "audio_path": "/path/to/audio.wav",
            "label": "confident",
            "label_id": 0,
            "duration": 5.2  # optional
        },
        ...
    ]

    unlabeled_train.json 格式:
    [
        {
            "audio_path": "/path/to/audio.wav",
            "duration": 4.8  # optional
        },
        ...
    ]
    """

    pass


def get_config() -> SentimentConfig:
    """获取默认配置"""
    return SentimentConfig()


if __name__ == "__main__":
    # 打印配置示例
    config = get_config()
    print("=" * 50)
    print("语音情感分类配置")
    print("=" * 50)
    print(f"任务: {config.task_name}")
    print(f"类别数: {config.num_classes}")
    print(f"类别名称: {config.class_names}")
    print(f"模型路径: {config.model_path}")
    print(
        f"训练模式: {'全量微调' if config.use_full_finetuning else 'LoRA微调'}"
    )
    if not config.use_full_finetuning and config.use_lora:
        print(f"  - LoRA rank: {config.lora_r}")
        print(f"  - LoRA alpha: {config.lora_alpha}")
    if config.use_full_finetuning:
        print(f"  - 学习率: {config.stage1_learning_rate_full}")
    else:
        print(f"  - 学习率: {config.stage1_learning_rate}")
