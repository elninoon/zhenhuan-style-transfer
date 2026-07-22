"""
甄嬛体风格迁移 —— 全面诊断脚本
================================
整合检查：
  1. 关键 token id 含义确认（pad / eos / decoder_start，以及生成结果里出现的可疑 id）
  2. 抽查预处理后的训练数据（确认 source/target 预处理没问题）
  3. 微调后 checkpoint 的生成测试
  4. 跟原始预训练模型对比生成结果，判断微调到底有没有真正生效

用法：
  python diagnose.py --checkpoint ./output/checkpoint-500
  python diagnose.py --checkpoint ./output/checkpoint-500 --data_dir ./data --text "今天天气不错"

  # 如果机器没有外网/不想重新下载原始预训练模型，可以跳过对比：
  python diagnose.py --checkpoint ./output/checkpoint-500 --skip_base_compare
"""

import argparse
import os
import torch
import pandas as pd
from datasets import Dataset
from transformers import BertTokenizer, T5ForConditionalGeneration

BASE_MODEL = "uer/t5-base-chinese-cluecorpussmall"
MAX_SOURCE_LEN = 64
MAX_TARGET_LEN = 128


def load_model_and_tokenizer(model_path, tokenizer_path, device):
    """
    model_path 和 tokenizer_path 分开传，是为了绕开一个常见坑：
    Seq2SeqTrainer 如果没传 tokenizer 参数，自动保存的中间 checkpoint
    文件夹里往往没有完整词表文件，从那里直接加载 tokenizer 会得到一个
    残缺的、只剩特殊符号的 tokenizer（所有真实汉字都变成 [UNK]）。
    所以这里 tokenizer 默认始终从原始预训练模型（词表完整）加载，
    model 权重才从你指定的 checkpoint 加载。
    """
    print(f"📦 加载模型权重：{model_path}")
    print(f"📦 加载 tokenizer：{tokenizer_path}")
    tokenizer = BertTokenizer.from_pretrained(tokenizer_path)
    model = T5ForConditionalGeneration.from_pretrained(model_path)
    model.to(device)
    model.eval()
    return tokenizer, model


# ======================
# 第 1 步：token id 检查
# ======================

def check_token_ids(tokenizer, model):
    print("\n" + "=" * 50)
    print("第 1 步：关键 token id 检查")
    print("=" * 50)
    print(f"tokenizer 词表大小（含特殊符号）: {len(tokenizer)}")
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id
    sep_id = tokenizer.sep_token_id
    cls_id = tokenizer.cls_token_id
    start_id = model.config.decoder_start_token_id
    cfg_eos_id = model.config.eos_token_id

    print(f"tokenizer.pad_token_id              : {pad_id}")
    print(f"tokenizer.eos_token_id              : {eos_id}  (BertTokenizer 默认没有 eos，这里是 None 是正常的)")
    print(f"tokenizer.sep_token_id              : {sep_id}")
    print(f"tokenizer.cls_token_id              : {cls_id}")
    print(f"model.config.decoder_start_token_id : {start_id}")
    print(f"model.config.eos_token_id           : {cfg_eos_id}")

    # BertTokenizer 默认没注册 eos_token，用 [SEP] 顶上，方便后面判断生成是否正常结束
    if eos_id is None and sep_id is not None:
        tokenizer.eos_token = tokenizer.sep_token
        eos_id = tokenizer.eos_token_id
        print(f"\n（已将 tokenizer.eos_token 设为 [SEP]，id={eos_id}，方便后续判断生成结束）")

    if start_id == cfg_eos_id:
        print("⚠️  decoder_start_token_id == model.config.eos_token_id，可能导致生成立刻终止！")

    ids_to_show = sorted(set(i for i in [pad_id, eos_id, start_id, cfg_eos_id] if i is not None))
    print("\n这些 id 对应的 token：", dict(zip(ids_to_show, tokenizer.convert_ids_to_tokens(ids_to_show))))


# ======================
# 第 2 步：抽查预处理后的训练数据
# ======================

def inspect_training_data(tokenizer, data_dir, n=3):
    print("\n" + "=" * 50)
    print("第 2 步：抽查预处理后的训练数据")
    print("=" * 50)

    train_path = os.path.join(data_dir, "train.xlsx")
    if not os.path.exists(train_path):
        print(f"⚠️  找不到 {train_path}，跳过这一步")
        return

    df = pd.read_excel(train_path)
    print(f"训练集共 {len(df)} 条，列名：{list(df.columns)}")

    if "source" not in df.columns or "target" not in df.columns:
        print("⚠️  没有找到 'source' / 'target' 列，请确认实际列名是否一致！")
        print(df.head(3))
        return

    dataset = Dataset.from_pandas(df)

    def preprocess(examples):
        inputs = ["style transfer: " + str(t) for t in examples["source"]]
        model_inputs = tokenizer(inputs, max_length=MAX_SOURCE_LEN, truncation=True, padding=False,
                                  return_token_type_ids=False)
        labels = tokenizer(
            text_target=[str(t) for t in examples["target"]],
            max_length=MAX_TARGET_LEN, truncation=True, padding=False,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    processed = dataset.map(preprocess, batched=True)

    for i in range(min(n, len(processed))):
        sample = processed[i]
        decoded_input = tokenizer.decode(sample["input_ids"])
        decoded_labels = tokenizer.decode(
            [t if t != -100 else tokenizer.pad_token_id for t in sample["labels"]]
        )
        print(f"\n--- 样本 {i} ---")
        print(f"原始 source           : {df.iloc[i]['source']}")
        print(f"原始 target           : {df.iloc[i]['target']}")
        print(f"预处理后 input 解码    : {decoded_input}")
        print(f"预处理后 labels 解码   : {decoded_labels}")
        print(f"input_ids 长度: {len(sample['input_ids'])}, labels 长度: {len(sample['labels'])}")


# ======================
# 第 3 / 4 步：生成测试
# ======================

def test_generate(tokenizer, model, text, device, label=""):
    print(f"\n----- 生成测试 {label} -----")
    inputs = tokenizer("style transfer: " + text, return_tensors="pt", return_token_type_ids=False).to(device)
    out = model.generate(**inputs, max_new_tokens=50, do_sample=False, num_beams=1)
    decoded_skip = tokenizer.decode(out[0], skip_special_tokens=True)
    decoded_raw = tokenizer.decode(out[0], skip_special_tokens=False)
    print(f"token ids         : {out[0].tolist()}")
    print(f"解码(去特殊符号)  : {repr(decoded_skip)}")
    print(f"解码(保留特殊符号): {repr(decoded_raw)}")
    return out


def main():
    parser = argparse.ArgumentParser(description="甄嬛体训练全面诊断")
    parser.add_argument("--checkpoint", required=True, help="微调后 checkpoint 路径，如 ./output/checkpoint-500")
    parser.add_argument("--tokenizer", default=BASE_MODEL,
                         help="tokenizer 来源，默认用原始预训练模型（词表完整）。"
                              "如果你确认某个 checkpoint/final_model 文件夹里的 tokenizer 是完整保存的，也可以指向那里。")
    parser.add_argument("--data_dir", default="./data", help="训练数据目录（需要 train.xlsx）")
    parser.add_argument("--text", default="今天天气不错", help="测试句子")
    parser.add_argument("--skip_data_check", action="store_true", help="跳过训练数据抽查")
    parser.add_argument("--skip_base_compare", action="store_true", help="跳过和原始预训练模型的对比（没外网时用这个）")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🖥️  使用设备：{device}")

    # ---- 加载微调后的 checkpoint（tokenizer 单独指定来源，避免用残缺词表）----
    tokenizer, model = load_model_and_tokenizer(args.checkpoint, args.tokenizer, device)

    check_token_ids(tokenizer, model)

    if not args.skip_data_check:
        inspect_training_data(tokenizer, args.data_dir)
    else:
        print("\n（跳过训练数据抽查）")

    print("\n" + "=" * 50)
    print("第 3 步：生成测试 —— 微调后的 checkpoint")
    print("=" * 50)
    out_finetuned = test_generate(tokenizer, model, args.text, device, label="(微调 checkpoint)")

    suspicious_ids = sorted(set(out_finetuned[0].tolist()))
    print(f"\n本次生成出现过的 token id：{suspicious_ids}")
    print("对应含义：", tokenizer.convert_ids_to_tokens(suspicious_ids))

    if not args.skip_base_compare:
        print("\n" + "=" * 50)
        print(f"第 4 步：对比原始预训练模型 {BASE_MODEL}")
        print("=" * 50)
        del model
        torch.cuda.empty_cache()
        base_tokenizer, base_model = load_model_and_tokenizer(BASE_MODEL, BASE_MODEL, device)
        out_base = test_generate(base_tokenizer, base_model, args.text, device, label="(原始预训练模型)")

        same = out_finetuned[0].tolist() == out_base[0].tolist()
        print(f"\n👉 微调模型 与 原始预训练模型 生成结果是否完全相同：{same}")
        if same:
            print("   完全相同 —— 强烈说明微调没有对模型产生实质性影响")
            print("   （可能：训练没真正生效 / checkpoint 保存或加载有问题 / 学习率太低导致几乎没更新）。")
        else:
            print("   不完全相同 —— 说明微调确实改变了模型行为，只是目前还没学会产出正常中文。")
            print("   建议结合第 2 步的数据检查结果，以及后续更多 epoch 的 eval_loss 趋势继续排查。")
    else:
        print("\n（跳过与原始预训练模型对比）")

    print("\n✅ 诊断完成。")


if __name__ == "__main__":
    main()