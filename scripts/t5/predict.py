"""
用训练好的 T5 final_model 在测试集上跑生成，输出预测结果。
输出格式跟 all_predictions.xlsx 保持一致 (input / reference / t5 三列)，
方便你之后直接把 t5 列合并回 all_predictions.xlsx，替换掉旧 checkpoint 生成的那一版。

用法：
    python predict_t5.py \
        --model ./output/final_model \
        --test_file ./data/test.xlsx \
        --output t5_predictions.xlsx

依赖：跟 train_t5.py 一样
    pip install pandas openpyxl torch transformers tqdm --break-system-packages

测试集 xlsx 需要有 'source' 列（输入），如果也有 'target' 列会一起带出来当 reference 对照。
"""

import argparse

import pandas as pd
import torch
from tqdm import tqdm
from transformers import BertTokenizer, T5ForConditionalGeneration


def generate_batch(texts, model, tokenizer, device, max_source_len, max_target_len, batch_size):
    outputs = []
    for i in tqdm(range(0, len(texts), batch_size), desc="生成中"):
        batch = texts[i : i + batch_size]
        inputs = ["style transfer: " + t for t in batch]

        enc = tokenizer(
            inputs,
            max_length=max_source_len,
            truncation=True,
            padding=True,
            return_token_type_ids=False,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            # beam search / no_repeat_ngram_size / repetition_penalty 已经写在
            # model.generation_config 里（训练脚本里设置过、随 checkpoint 一起保存），
            # from_pretrained() 加载后这里不用重复传，会自动生效。
            gen_ids = model.generate(**enc, max_length=max_target_len)

        decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        # 清理 uer 词表里用作 eos 的 [unused1]，以及解码出来的多余空格
        decoded = [d.replace("[unused1]", "").replace(" ", "").strip() for d in decoded]
        outputs.extend(decoded)
    return outputs


def main():
    parser = argparse.ArgumentParser(description="T5 测试集生成")
    parser.add_argument("--model", default="./output/final_model", help="训练好的模型目录")
    parser.add_argument("--test_file", default="./data/test.xlsx", help="测试集 xlsx 路径")
    parser.add_argument("--output", default="t5_predictions.xlsx", help="输出文件路径")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_source_len", type=int, default=64)
    parser.add_argument("--max_target_len", type=int, default=128)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    print(f"加载模型: {args.model}")
    tokenizer = BertTokenizer.from_pretrained(args.model)
    model = T5ForConditionalGeneration.from_pretrained(args.model).to(device)
    model.eval()

    print(f"读取测试集: {args.test_file}")
    df = pd.read_excel(args.test_file)
    if "source" not in df.columns:
        raise ValueError("测试集需要有 'source' 列，请检查文件结构")

    sources = df["source"].astype(str).tolist()
    print(f"共 {len(sources)} 条，开始生成...")
    preds = generate_batch(
        sources, model, tokenizer, device, args.max_source_len, args.max_target_len, args.batch_size
    )

    out_df = pd.DataFrame(
        {
            "input": sources,
            "reference": df["target"].astype(str).tolist() if "target" in df.columns else "",
            "t5": preds,
        }
    )
    out_df.to_excel(args.output, index=False)
    print(f"\n已保存到: {args.output}")
    print(out_df.head(10).to_string())


if __name__ == "__main__":
    main()