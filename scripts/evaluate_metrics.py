"""
计算四个模型（rule / seq2seq / t5 / qwen_lora）生成的甄嬛体文本的:
  1. BERTScore (Precision / Recall / F1)  —— 衡量生成结果与 reference 的语义相似度
  2. PPL (困惑度)                          —— 衡量生成文本本身的流畅度

用法示例：
    python evaluate_metrics.py --input all_predictions.xlsx --output metrics_results.csv

依赖安装（在有 GPU / 能访问 HuggingFace 的机器上，例如你的 AutoDL 环境）：
    pip install pandas openpyxl bert-score torch transformers tqdm --break-system-packages

默认使用的模型：
  - BERTScore: lang="zh"，bert_score 库会自动使用其默认中文模型 (bert-base-chinese)。
    如果想换成别的模型（比如你之前用过的 hfl/chinese-roberta-wwm-ext），用 --bert_model 指定即可。
  - PPL: uer/gpt2-chinese-cluecorpussmall（中文 GPT2，字符级），可用 --ppl_model 换成别的中文语言模型。

注意：
  - 表格里 t5 列有部分生成为空（训练早期 collapse 导致），脚本会自动跳过空值样本，
    并在结果里报告每个模型实际参与计算的样本数 n，方便你判断指标是否可比。
  - 这两个指标含义不同：BERTScore 需要 reference，衡量"翻译/改写得准不准"；
    PPL 不需要 reference，衡量"这句话本身读起来通不通顺"，两者结合着看才完整。
"""

import argparse
import math
import warnings

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

warnings.filterwarnings("ignore")


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    if "reference" not in df.columns:
        raise ValueError("输入文件缺少 'reference' 列，无法计算 BERTScore")
    return df


def compute_bertscore(model_cols, df, bert_model, lang, device, batch_size=32):
    """对每个模型列，用 (该列 vs reference) 计算 BERTScore P/R/F1。"""
    from bert_score import score as bert_score_fn

    results = {}
    for col in model_cols:
        mask = df[col].notna() & df["reference"].notna()
        cands = df.loc[mask, col].astype(str).tolist()
        refs = df.loc[mask, "reference"].astype(str).tolist()

        if len(cands) == 0:
            results[col] = {"P": float("nan"), "R": float("nan"), "F1": float("nan"), "n": 0}
            continue

        kwargs = dict(device=device, batch_size=batch_size, verbose=False)
        if bert_model:
            kwargs["model_type"] = bert_model
        else:
            kwargs["lang"] = lang

        P, R, F1 = bert_score_fn(cands, refs, **kwargs)
        results[col] = {
            "P": P.mean().item(),
            "R": R.mean().item(),
            "F1": F1.mean().item(),
            "n": len(cands),
        }
    return results


@torch.no_grad()
def sentence_ppl(text, model, tokenizer, device, max_length=512):
    """用因果语言模型计算单句 PPL = exp(平均 token 交叉熵)。"""
    text = text.strip()
    if len(text) == 0:
        return None

    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = enc["input_ids"].to(device)

    if input_ids.shape[1] < 2:
        return None

    outputs = model(input_ids, labels=input_ids)
    loss = outputs.loss.item()  # 已是 token 级别的平均交叉熵（自然对数底）
    return math.exp(loss)


def compute_ppl(model_cols, df, ppl_model_name, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(ppl_model_name)
    model = AutoModelForCausalLM.from_pretrained(ppl_model_name).to(device)
    model.eval()

    results = {}
    for col in model_cols:
        texts = df[col].dropna().astype(str).tolist()
        ppls = []
        for t in tqdm(texts, desc=f"PPL[{col}]"):
            p = sentence_ppl(t, model, tokenizer, device)
            if p is not None and not math.isinf(p) and not math.isnan(p):
                ppls.append(p)
        results[col] = {
            "PPL_mean": float(np.mean(ppls)) if ppls else float("nan"),
            "PPL_median": float(np.median(ppls)) if ppls else float("nan"),
            "n": len(ppls),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description="计算 BERTScore 和 PPL")
    parser.add_argument("--input", default="all_predictions.xlsx", help="输入 xlsx 文件路径")
    parser.add_argument("--output", default="metrics_results.csv", help="结果输出 csv 路径")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["rule", "seq2seq", "t5", "qwen_lora"],
        help="要评估的模型列名",
    )
    parser.add_argument("--bert_model", default=None, help="BERTScore 使用的模型 (如 hfl/chinese-roberta-wwm-ext)；不填则用 lang=zh 的默认模型")
    parser.add_argument("--lang", default="zh", help="BERTScore 默认模型对应语言")
    parser.add_argument("--ppl_model", default="uer/gpt2-chinese-cluecorpussmall", help="计算 PPL 用的中文语言模型")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--no_bertscore", action="store_true", help="跳过 BERTScore 计算")
    parser.add_argument("--no_ppl", action="store_true", help="跳过 PPL 计算")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    df = load_data(args.input)
    print(f"共加载 {len(df)} 条样本，评估列: {args.models}")

    bs_results, ppl_results = {}, {}

    if not args.no_bertscore:
        print("\n=== 计算 BERTScore ===")
        bs_results = compute_bertscore(args.models, df, args.bert_model, args.lang, device, args.batch_size)
        for col, r in bs_results.items():
            print(f"[{col}] P={r['P']:.4f}  R={r['R']:.4f}  F1={r['F1']:.4f}  (n={r['n']})")

    if not args.no_ppl:
        print("\n=== 计算 PPL ===")
        ppl_results = compute_ppl(args.models, df, args.ppl_model, device)
        for col, r in ppl_results.items():
            print(f"[{col}] PPL_mean={r['PPL_mean']:.2f}  PPL_median={r['PPL_median']:.2f}  (n={r['n']})")

    rows = []
    for col in args.models:
        row = {"model": col}
        if col in bs_results:
            row.update(
                {
                    "BERTScore_P": bs_results[col]["P"],
                    "BERTScore_R": bs_results[col]["R"],
                    "BERTScore_F1": bs_results[col]["F1"],
                    "bertscore_n": bs_results[col]["n"],
                }
            )
        if col in ppl_results:
            row.update(
                {
                    "PPL_mean": ppl_results[col]["PPL_mean"],
                    "PPL_median": ppl_results[col]["PPL_median"],
                    "ppl_n": ppl_results[col]["n"],
                }
            )
        rows.append(row)

    result_df = pd.DataFrame(rows)
    result_df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"\n结果已保存至: {args.output}")
    print(result_df.to_string(index=False))


if __name__ == "__main__":
    main()
