"""
甄嬛体风格迁移 —— T5-base-Chinese 微调训练脚本
================================================
功能：
  - Seq2Seq 训练（现代汉语 → 甄嬛体）
  - 每个 epoch 用验证集计算 BLEU 指标
  - 自动保存 BLEU 最高的 checkpoint
  - 训练结束后在测试集上汇报最终结果

⚠️ 相对原版的关键修复（排查记录）：
  1. tokenizer 必须用 BertTokenizer，不能用 T5Tokenizer！
     uer/t5-base-chinese-cluecorpussmall 用的是 WordPiece 词表（跟 bert-base-chinese 一样），
     不是标准 T5 的 SentencePiece。用 T5Tokenizer 加载会得到一个只有 107 个 token 的残缺词表，
     所有汉字都变成 [UNK]，模型完全学不到东西（之前 eval_bleu 一直是 0 的根因）。
  2. BertTokenizer 默认会多返回一个 token_type_ids 字段，T5 不认这个参数，
     encode 时要加 return_token_type_ids=False，否则 predict_with_generate 评估阶段会直接报错崩掉。
  3. compute_metrics 里原来调用了没有 import 的 sacrebleu，改成用已经
     evaluate.load("bleu") 加载好的 bleu_metric，避免每次评估都报错。
  4. Seq2SeqTrainer 补上 tokenizer 参数，确保中间 checkpoint 也能正确保存完整词表
     （新版 transformers 如果提示这个参数名过时，换成 processing_class=tokenizer）。
  5. 【新增】生成阶段加了 no_repeat_ngram_size / repetition_penalty / beam search，
     防止之前观察到的"不是不是不是…"这种重复崩坏输出。这些设置写在 model.generation_config 上，
     trainer.save_model() 会把它一起存进 generation_config.json，之后任何脚本用
     from_pretrained() 加载这个 checkpoint 再 generate()，都会自动带上这些防重复设置，
     不需要在推理脚本里重复写一遍。

运行方式：
  python train_t5.py
"""

import os
import pandas as pd
import jieba
import evaluate

from datasets import Dataset

from transformers import (
    BertTokenizer,
    T5ForConditionalGeneration,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)

# ======================
# 超参数配置
# ======================

DATA_DIR       = "大作业/scripts/t5/t5_style_transfer/t5_style_transfer/data"
OUTPUT_DIR     = "大作业/scripts/t5/t5_style_transfer/t5_style_transfer/output"
FINAL_MODEL    = "大作业/scripts/t5/t5_style_transfer/t5_style_transfer/output/final_model"

# ⚠️ 改成本地路径：先用下面的命令把模型下载到本地，再指向那个文件夹
#   huggingface-cli download uer/t5-base-chinese-cluecorpussmall \
#       --local-dir autodl-tmp/t5-base-chinese-cluecorpussmall --local-dir-use-symlinks False
MODEL_NAME = "autodl-tmp/t5-base-chinese-cluecorpussmall"
# 显存不足时换成小模型（同样先下载到本地）：
# MODEL_NAME = "./models/t5-small-chinese-cluecorpussmall"

MAX_SOURCE_LEN = 64
MAX_TARGET_LEN = 128

BATCH_SIZE     = 8        # 显存不足可改为 4
EPOCHS         = 10
LR             = 3e-5
WEIGHT_DECAY   = 0.01

# gradient_accumulation_steps：
#   等效 batch_size = BATCH_SIZE × GRAD_ACCUM
#   显存紧张时设 4，等效 batch 32
GRAD_ACCUM     = 1

# ======================
# 读取数据
# ======================

print("📂 读取数据集...")

train_df = pd.read_excel(os.path.join(DATA_DIR, "train.xlsx"))
valid_df = pd.read_excel(os.path.join(DATA_DIR, "valid.xlsx"))
test_df  = pd.read_excel(os.path.join(DATA_DIR, "test.xlsx"))

train_dataset = Dataset.from_pandas(train_df)
valid_dataset = Dataset.from_pandas(valid_df)
test_dataset  = Dataset.from_pandas(test_df)

print(f"  训练集：{len(train_dataset)} 条")
print(f"  验证集：{len(valid_dataset)} 条")
print(f"  测试集：{len(test_dataset)} 条")

# ======================
# Tokenizer
# ======================

print(f"\n🔧 加载 tokenizer：{MODEL_NAME}")
# ⚠️ 必须用 BertTokenizer，不能用 T5Tokenizer（见文件开头说明，这是之前 BLEU 恒为 0 的根因）
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

# BertTokenizer 默认没有 eos_token（它用 [SEP]），手动补上，方便后面解码判断结束
if tokenizer.eos_token is None:
    tokenizer.eos_token = tokenizer.sep_token

# ======================
# 数据预处理
# ======================

def preprocess(examples):
    """给 source 加任务前缀，然后分别对 source/target 编码"""
    inputs = [
        "style transfer: " + text
        for text in examples["source"]
    ]

    model_inputs = tokenizer(
        inputs,
        max_length=MAX_SOURCE_LEN,
        truncation=True,
        padding=False,
        return_token_type_ids=False,   # ⚠️ 必须关掉，否则评估阶段 generate() 会报错
    )

    # text_target 让 tokenizer 用 decoder 端处理
    labels = tokenizer(
        text_target=examples["target"],
        max_length=MAX_TARGET_LEN,
        truncation=True,
        padding=False,
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


print("\n🔄 预处理数据集...")
# 用 column_names 整体替换，比手写 ["source", "target"] 更稳妥
# （万一 Excel 里还有其它列，比如 来源文件/集数/幕数 等，会一起被清掉，不留隐患）
train_dataset = train_dataset.map(preprocess, batched=True, remove_columns=train_dataset.column_names)
valid_dataset = valid_dataset.map(preprocess, batched=True, remove_columns=valid_dataset.column_names)
test_dataset  = test_dataset.map(preprocess,  batched=True, remove_columns=test_dataset.column_names)

# ======================
# 模型
# ======================

print(f"\n📦 加载模型：{MODEL_NAME}")
model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)

# ----------------------
# ⚠️ 防重复崩坏设置（新增）
# ----------------------
# 之前的 checkpoint 解码时容易卷进"不是不是不是…"这种重复循环（贪心解码 + 某个高频
# token 条件概率偏高时很容易发生）。这里直接写在 model.generation_config 上：
#   - num_beams=4          ：用 beam search 代替贪心解码，整体更稳
#   - no_repeat_ngram_size=3：禁止同一个 3-gram 在生成结果里出现两次，直接掐断"AAAA…"式重复
#   - repetition_penalty=1.3：对已经出现过的 token 做惩罚，进一步降低再次选中它的概率
#   - early_stopping=True   ：beam 全部到 EOS 就提前停止，避免硬跑满 max_length
# 这是 generation_config 而不是普通模型权重，save_model() 时会一起存成 generation_config.json，
# 后续推理脚本只要用 from_pretrained() 加载这个 checkpoint 调 generate()，就会自动带上这些参数。
model.generation_config.num_beams = 4
model.generation_config.no_repeat_ngram_size = 3
model.generation_config.repetition_penalty = 1.3
model.generation_config.early_stopping = True
model.generation_config.max_length = MAX_TARGET_LEN

# ======================
# DataCollator
# ======================

data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    label_pad_token_id=-100,   # -100 在 loss 中会被忽略
    pad_to_multiple_of=8,      # fp16 对齐
)

# ======================
# BLEU 评估函数
# ======================

bleu_metric = evaluate.load("bleu")

def compute_metrics(eval_preds):
    import numpy as np
    preds, labels = eval_preds
    
    # 1. 兼容性处理：有些模型 generate 返回的是 tuple，提取真实的预测 ID
    if isinstance(preds, tuple):
        preds = preds[0]

    # 2. 核心修复：把 preds 和 labels 里的 -100 都替换成 pad_token_id
    # 这一步必须在 batch_decode 之前执行！
    preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

    # 3. 现在再 decode 就绝对不会出现 OverflowError 了
    decoded_preds_raw = tokenizer.batch_decode(preds, skip_special_tokens=True)
    decoded_labels_raw = tokenizer.batch_decode(labels, skip_special_tokens=True)

    decoded_preds, decoded_labels = [], []
    for p, l in zip(decoded_preds_raw, decoded_labels_raw):
        p, l = p.strip(), l.strip()
        if not p or not l:
            continue
            
        # 顺手把 [unused1] (UER 设置的 eos) 过滤掉，防止影响 BLEU 计算
        p = p.replace("[unused1]", "").strip()
        l = l.replace("[unused1]", "").strip()
        
        decoded_preds.append(" ".join(jieba.lcut(p)))
        decoded_labels.append(" ".join(jieba.lcut(l)))

    if not decoded_labels:
        return {"bleu": 0.0}

    result = bleu_metric.compute(
        predictions=decoded_preds,
        references=[[l] for l in decoded_labels],
    )
    return {"bleu": result["bleu"] * 100}

# ======================
# TrainingArguments
# ======================

training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,

    # ---------- 评估 & 保存策略 ----------
    eval_strategy="epoch",
    save_strategy="epoch",

    # ---------- 选择最优模型的指标 ----------
    metric_for_best_model="bleu",   # 用 BLEU 而非 loss 选模型
    greater_is_better=True,
    load_best_model_at_end=True,

    # ---------- 训练超参 ----------
    learning_rate=LR,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    weight_decay=WEIGHT_DECAY,
    gradient_accumulation_steps=GRAD_ACCUM,

    # ---------- 生成式评估（必须开启才能用 compute_metrics） ----------
    predict_with_generate=True,
    generation_max_length=MAX_TARGET_LEN,
    generation_num_beams=4,   # 跟上面 model.generation_config 保持一致，避免训练时验证用的是贪心解码

    # ---------- 混合精度 ----------
    # T5 用 fp16 容易出现 loss 变 nan；如果遇到这个问题，改成 bf16=True（A100/30xx/40xx 都支持）
    # 或者直接 fp16=False 纯 fp32 训练
    fp16=True,

    # ---------- 日志 ----------
    logging_steps=10,
    logging_dir=os.path.join(OUTPUT_DIR, "logs"),

    # ---------- checkpoint 管理 ----------
    save_total_limit=3,      # 只保留最近 3 个 checkpoint + best

    # ---------- 其他 ----------
    report_to="none",        # 不上传 wandb/tensorboard（有需要自行改）
    seed=42,
)

# ======================
# Trainer
# ======================

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,

    train_dataset=train_dataset,
    eval_dataset=valid_dataset,

    data_collator=data_collator,

    compute_metrics=compute_metrics,

    processing_class=tokenizer,   # ⚠️ 补上这个，保证中间 checkpoint 也能存完整词表
                           # 如果新版本 transformers 提示这个参数已弃用，改成 processing_class=tokenizer
)

# ======================
# 开始训练
# ======================

print("\n🚀 开始训练...\n")
trainer.train()

# ======================
# 保存最终模型
# ======================

print(f"\n💾 保存最终模型到 {FINAL_MODEL}")
trainer.save_model(FINAL_MODEL)
tokenizer.save_pretrained(FINAL_MODEL)

# ======================
# 在测试集上汇报最终结果
# ======================

print("\n📊 在测试集上评估...")
test_results = trainer.predict(test_dataset)
test_bleu = compute_metrics(
    (test_results.predictions, test_results.label_ids)
)

print("\n" + "=" * 40)
print("  测试集最终结果")
print("=" * 40)
for k, v in test_bleu.items():
    print(f"  {k}: {v}")
print("=" * 40)
print("\n✅ 训练完成！")