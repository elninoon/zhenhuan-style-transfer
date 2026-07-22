# 甄嬛体文本风格迁移

> NLP 课程大作业 · 中文文本风格迁移（现代汉语 → 甄嬛体）

## 项目简介

本项目实现了**现代汉语到"甄嬛体"（宫廷古风）的文本风格迁移**，对比了四种不同的技术方案：

| 方案 | 技术路线 | 特点 |
|------|---------|------|
| **Rule Baseline** | 词典替换 + 词性分析 + 句式模板 | 无需训练，基于规则 |
| **Seq2Seq LSTM** | BiLSTM Encoder-Decoder + Attention | 经典序列到序列模型 |
| **T5-base-Chinese** | 预训练 T5 微调 | 基于 Transformer 的 Seq2Seq |
| **Qwen2.5-3B + LoRA** | 大语言模型 + 参数高效微调 | 当前 SOTA 方案 |

## 目录结构

```
.
├── README.md                              # 项目说明
├── .gitignore                             # Git 忽略规则
├── 10225000410_杨喆昊.pdf                  # 课程报告
│
├── data/
│   ├── raw_data/                          # 原始剧本（甄嬛传 76 集）
│   │   ├── 甄嬛传剧本01-10.txt
│   │   ├── 甄嬛传剧本11-20.txt
│   │   └── ...                            # 共 8 个文件
│   └── processed_data/                    # 处理后的平行语料
│       ├── zhenhuan_dialogue.xlsx         # 提取的台词
│       ├── zhenhuan_parallel_final.xlsx   # 现代汉语↔甄嬛体平行语料
│       ├── full_zhenhuan_dialogue.xlsx    # 完整对话
│       ├── train.xlsx / valid.xlsx / test.xlsx  # 训练/验证/测试集
│
└── scripts/
    ├── data_process/                      # 数据预处理
    │   ├── data_process.py                # 剧本清洗、说话人消歧、格式整理
    │   ├── rewrite_dialogue.py            # 生成现代汉语→甄嬛体平行语料
    │   ├── excel_to_jsonl.py              # Excel → JSONL 格式转换
    │   └── train_test_split.py            # 数据集划分
    │
    ├── evaluate_metrics.py                # 评估脚本（BERTScore + PPL）
    ├── style_score.py                     # 风格分类器评分（RoBERTa 微调）
    │
    ├── rule_baseline/                     # 方案一：规则基线
    │   └── rule_baseline.py               # 词典替换 + 词性分析 + 句式模板
    │
    ├── lstm/                              # 方案二：Seq2Seq LSTM
    │   └── seq2seq_baseline.py            # BiLSTM Encoder-Decoder + Attention
    │
    ├── t5/                                # 方案三：T5 微调
    │   ├── train_t5.py                    # T5-base-Chinese 训练
    │   ├── predict.py                     # 推理（单句/批量/交互模式）
    │   ├── check_checkpoint.py            # Checkpoint 检查
    │   ├── diagnose.py                    # 诊断工具
    │   ├── requirements.txt               # Python 依赖
    │   ├── README.md                      # 详细说明
    │   └── data/
    │       ├── train.csv / valid.csv / test.csv
    │
    └── qwen_lora/                         # 方案四：Qwen2.5 LoRA
        ├── train_qwen_lora.py             # LoRA 微调 + 推理
        ├── evaluate.py                    # BLEU / ROUGE / BERTScore 评估
        ├── requirements.txt               # Python 依赖
        ├── README.md                      # 详细说明
        └── data/
            ├── train.jsonl / valid.jsonl / test.jsonl
```

## 快速开始

### 环境要求

- Python 3.10+
- CUDA 11.8+ / 12.1（GPU 训练）
- 显存：8GB（T5）~ 20GB（Qwen2.5-3B LoRA）

### 1. 数据预处理

```bash
cd scripts/data_process

# 从原始剧本提取台词
python data_process.py

# 生成平行语料（现代汉语 ← → 甄嬛体）
python rewrite_dialogue.py

# 划分训练/验证/测试集
python train_test_split.py

# 转换为模型所需格式
python excel_to_jsonl.py
```

### 2. 运行各方案

#### Rule Baseline（无需 GPU）

```bash
cd scripts/rule_baseline
python rule_baseline.py
```

#### Seq2Seq LSTM

```bash
cd scripts/lstm
python seq2seq_baseline.py
```

#### T5 微调

```bash
cd scripts/t5
pip install -r requirements.txt
python train_t5.py          # 训练
python predict.py --text "今天下雨了"   # 推理
```

#### Qwen2.5 LoRA 微调

```bash
cd scripts/qwen_lora
pip install -r requirements.txt

# 训练
python train_qwen_lora.py

# 推理
python train_qwen_lora.py --mode infer --text "今天天气真好"

# 评估
python evaluate.py --test_file data/test.jsonl
```

### 3. 模型评估

```bash
cd scripts

# 计算 BERTScore + PPL
python evaluate_metrics.py --input ../output/all_predictions.xlsx

# 计算风格分类器得分
python style_score.py
```

## 评估指标

| 指标 | 说明 |
|------|------|
| **BLEU-4** | n-gram 精确率，衡量翻译质量 |
| **ROUGE-L** | 最长公共子序列，衡量语义保持度 |
| **BERTScore** | 基于 BERT 的语义相似度（P/R/F1） |
| **PPL** | 困惑度，衡量生成文本流畅度 |
| **Style Score** | 微调 RoBERTa 分类器，判断文本"甄嬛体"程度 |

## 模型训练产物

训练过程会生成以下文件，已通过 `.gitignore` 排除，不会上传至 GitHub：

- `output/` — 模型预测结果（xlsx/csv）
- `scripts/qwen_lora/qwen_lora_output/` — Qwen LoRA 训练 checkpoint
- `scripts/qwen_lora/qwen_lora_adapter/` — 最终 LoRA adapter 权重
- `*.pt / *.pth / *.pkl / *.safetensors` — 模型权重文件

## 参考资料

- [Qwen2.5 官方文档](https://qwen.readthedocs.io)
- [PEFT 文档](https://huggingface.co/docs/peft)
- [TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer)
- [LoRA 论文](https://arxiv.org/abs/2106.09685)
- [T5 论文](https://arxiv.org/abs/1910.10683)
- [BERTScore](https://github.com/Tiiiger/bert_score)
