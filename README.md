# SpeechSense

[![ACM MM 2026](https://img.shields.io/badge/ACM%20MM-2026-blue)](https://2026.acmmm.org/)
[![arXiv](https://img.shields.io/badge/arXiv-2608.17931-b31b1b.svg)](https://arxiv.org/abs/2608.17931)
[![Test Set](https://img.shields.io/badge/🤗%20Test%20Set-SpeechSense-yellow)](https://huggingface.co/datasets/BruceW13/SpeechSense)
[![Training Set](https://img.shields.io/badge/🤗%20Training%20Set-SpeechSense--Training-yellow)](https://huggingface.co/datasets/BruceW13/SpeechSense-Training)

**A Paralinguistic-Focused Dataset for Fine-Grained Speech Sentiment Analysis**

## News

- **[2026-07]** 🎉🎉🎉 SpeechSense has been accepted to the **ACM Multimedia 2026** Dataset Track!

## Overview

Most speech emotion datasets label *basic emotions* such as happy or sad. SpeechSense instead targets **interpersonal stances** — the attitudes a speaker conveys toward a listener — which are carried primarily by prosody rather than by word choice.

Carrier sentences are generated to be semantically neutral, so the sentiment lives entirely in *how* something is said. Models with acoustic access reach 53–57% macro F1 on the benchmark, while text-only models collapse to 5–22%, confirming that the task cannot be solved from transcripts alone.

## Taxonomy

Eight labels, organised into four contrastive pairs:

| Group | Labels |
|---|---|
| Internal Certainty | Confident · Nervous |
| High-Energy Valence | Passionate · Impatient |
| Social Connection | Warm · Apathetic |
| Prosodic Deviation | Sarcastic · Neutral |

## Dataset

SpeechSense is released in two partitions, hosted on Hugging Face:

| Partition | Clips | Text Source | Link |
|---|---|---|---|
| Test Set | 669 | Qwen3-Max | [BruceW13/SpeechSense](https://huggingface.co/datasets/BruceW13/SpeechSense) |
| Training Set | 1,522 | Gemini 3 Pro | [BruceW13/SpeechSense-Training](https://huggingface.co/datasets/BruceW13/SpeechSense-Training) |

## Repository Contents

```
results/
├── per_class_f1_audio.csv         Per-class F1 for the five audio models
├── per_class_f1_text.csv          Per-class F1 for the four text-only models
├── prediction_dist_audio.csv      Share of test clips assigned to each class
├── prediction_dist_text.csv       Same, for text-only models
└── confusion_matrices/            Raw counts and heatmaps, all nine configurations

synthesis_directives/              Role-play style prompts passed to the TTS engine
training_scripts/                  Fine-tuning code for each model family
HYPERPARAMETERS.md                 Training configuration for all nine models
```

## Citation

If you find this dataset useful, please consider citing our paper:

```bibtex
@misc{ma2026speechsenseparalinguisticfocuseddatasetfinegrained,
      title={SpeechSense: A Paralinguistic-Focused Dataset for Fine-Grained Speech Sentiment Analysis}, 
      author={Shicheng Ma and Wenqian Cui and Irwin King},
      year={2026},
      eprint={2608.17931},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2608.17931}, 
      note={Accepted to ACM MM 2026}
}
```