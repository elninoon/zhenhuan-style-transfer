# Qwen2.5 LoRA 微调工作流

> 中文文本风格迁移任务（现代汉语 → 甄嬛体）
> 基于 Qwen2.5-3B-Instruct + LoRA + SFTTrainer

---

## 项目结构

```
qwen-lora-finetune/
├── train_qwen_lora.py      # 主训练脚本（训练 + 推理一体）
├── evaluate.py             # 评估脚本（BLEU / ROUGE / BERTScore）
├── requirements.txt        # Python 依赖
├── data/
│   ├── train.jsonl         # 训练集（你的数据放这里）
│   └── val.jsonl           # 验证集（可选，没有会自动切分）
├── qwen_lora_output/       # 训练过程 checkpoint（自动生成）
└── qwen_lora_adapter/      # 最终 LoRA adapter（自动生成）
```

---

## 环境要求

| 项目 | 要求 |
|------|------|
| Python | 3.10+ |
| CUDA | 11.8 / 12.1 |
| 显存 | 16–20 GB（3080/4060Ti 等） |
| 磁盘 | ≥ 20 GB（模型权重约 6 GB） |

---

## 快速开始

### 1. 安装依赖

```bash
# 先单独安装 PyTorch（选择适合你 CUDA 版本的命令）
# CUDA 12.1:
pip install torch --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8:
pip install torch --index-url https://download.pytorch.org/whl/cu118

# 再安装其余依赖
pip install -r requirements.txt
```

### 2. 准备数据

数据格式为 JSONL，每行一条样本：

```jsonl
{"instruction": "请转换为甄嬛体", "input": "今天下雨了", "output": "今儿个天色阴沉，细雨绵绵，倒是别有一番景致。"}
{"instruction": "请转换为甄嬛体", "input": "我很开心",   "output": "臣妾心下欢喜，犹如春日暖阳，照得人心生暖意。"}
```

将文件保存为 `data/train.jsonl`（验证集可选，脚本会自动从训练集切 10%）。

> 没有数据？运行脚本时若找不到数据文件，会自动生成 100 条示例数据供调试。

### 3. 训练

```bash
python train_qwen_lora.py --mode train
```

训练完成后，adapter 权重保存于 `qwen_lora_adapter/`（约 50–100 MB）。

### 4. 推理测试

```bash
python train_qwen_lora.py --mode infer --text "今天天气真好，我心情很好。"
```

### 5. 批量评估

```bash
python evaluate.py \
    --test_file data/test.jsonl \
    --adapter_dir qwen_lora_adapter \
    --output_file eval_results.json
```

---

## 训练配置说明

核心超参均集中在 `train_qwen_lora.py` 顶部的 `CONFIG` 字典，无需深入代码即可修改：

```python
CONFIG = {
    "model_name": "Qwen/Qwen2.5-3B-Instruct",  # 换 7B 只需改这一行
    "lora_r": 16,                                # LoRA rank，越大参数越多
    "num_train_epochs": 3,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 8,            # 等效 batch_size = 16
    "learning_rate": 2e-4,
    "max_seq_length": 512,
    ...
}
```

### 显存不足时的调整方案

| 显存 | 调整方法 |
|------|---------|
| 12 GB | `batch_size=1`，`gradient_accumulation=16` |
| 8 GB  | 改用 `Qwen2.5-1.5B` 或开启 4bit（需安装 `bitsandbytes`） |

---

## 完整工作流

```
原始数据
   │
   ▼
数据清洗 & 格式化 → data/train.jsonl
   │
   ▼
python train_qwen_lora.py --mode train
   │  (自动切分验证集 / Early Stopping / 保存最优 checkpoint)
   ▼
qwen_lora_adapter/
   │
   ▼
python evaluate.py  →  BLEU / ROUGE / BERTScore
   │
   ▼
python train_qwen_lora.py --mode infer --text "..."
```

---

## 评估指标

| 指标 | 说明 | 参考范围 |
|------|------|---------|
| BLEU-4 | n-gram 精确率 | 风格迁移任务 0.1–0.3 属正常 |
| ROUGE-L | 最长公共子序列 | 语义保持度参考 |
| BERTScore | 语义相似度（F1） | > 0.85 表示语义保持较好 |

---

## 常见问题

**Q：下载模型很慢怎么办？**

```bash
# 使用 HuggingFace 镜像（国内推荐）
export HF_ENDPOINT=https://hf-mirror.com
python train_qwen_lora.py --mode train
```

**Q：出现 `CUDA out of memory` 怎么办？**

在 `CONFIG` 中将 `per_device_train_batch_size` 改为 1，`gradient_accumulation_steps` 改为 16。

**Q：想换成 Qwen2.5-7B 怎么操作？**

只需修改 `CONFIG["model_name"] = "Qwen/Qwen2.5-7B-Instruct"`，16GB 显存配合 batch_size=1 可以跑通。

**Q：如何合并 LoRA adapter 到基础模型？**

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
model = PeftModel.from_pretrained(base, "./qwen_lora_adapter")
merged = model.merge_and_unload()          # 合并权重
merged.save_pretrained("./qwen_merged")    # 保存完整模型（约 6 GB）
```

---

## 参考资料

- [Qwen2.5 官方文档](https://qwen.readthedocs.io)
- [PEFT 文档](https://huggingface.co/docs/peft)
- [TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer)
- [LoRA 论文](https://arxiv.org/abs/2106.09685)
