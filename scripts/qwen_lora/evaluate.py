"""
evaluate.py —— 批量评估微调后模型的输出质量
指标：BLEU-4 / ROUGE-L / BERTScore（中文）

用法：
    python evaluate.py \
        --test_file data/val.jsonl \
        --adapter_dir qwen_lora_adapter \
        --output_file eval_results.json
"""

import argparse
import json
import os
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ── 评估库 ───────────────────────────────────────────────────
try:
    import sacrebleu
except ImportError:
    raise ImportError("请先安装：pip install sacrebleu")

try:
    from rouge_score import rouge_scorer
except ImportError:
    raise ImportError("请先安装：pip install rouge-score")

try:
    from bert_score import score as bert_score
except ImportError:
    raise ImportError("请先安装：pip install bert-score")

try:
    import jieba
except ImportError:
    raise ImportError("请先安装：pip install jieba")


# ── 参数 ─────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="评估 Qwen LoRA 微调结果")
    parser.add_argument("--test_file",   default="data/val.jsonl",      help="测试集路径")
    parser.add_argument("--adapter_dir", default="qwen_lora_adapter",   help="LoRA adapter 路径")
    parser.add_argument("--base_model",  default="/root/autodl-tmp/Qwen2.5-3B-Instruct", help="基础模型名称")
    parser.add_argument("--output_file", default="eval_results.json",   help="评估结果保存路径")
    parser.add_argument("--max_samples", type=int, default=None,        help="最多评估多少条（调试用）")
    parser.add_argument("--max_new_tokens", type=int, default=128,      help="生成最大 token 数")
    return parser.parse_args()


# ── 模型加载 ──────────────────────────────────────────────────
def load_model(base_model_name: str, adapter_dir: str):
    print(f"[加载] 基础模型：{base_model_name}")
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)

    base = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    print("[加载] 完成")
    return model, tokenizer


# ── 推理 ──────────────────────────────────────────────────────
def generate_one(model, tokenizer, instruction: str, input_text: str, max_new_tokens: int) -> str:
    user_content = instruction
    if input_text.strip():
        user_content = f"{instruction}\n{input_text}"

    messages = [{"role": "user", "content": user_content}]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,            # 评估时用 greedy，保证可复现
            repetition_penalty=1.1,
        )

    generated = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)
    return generated.strip()


# ── 指标计算 ──────────────────────────────────────────────────
def tokenize_zh(text: str) -> str:
    """jieba 分词，用空格连接，供 sacrebleu 使用"""
    return " ".join(jieba.cut(text))


def compute_bleu(hypotheses: list, references: list) -> float:
    """BLEU-4（字符级 tokenize）"""
    hyps = [tokenize_zh(h) for h in hypotheses]
    refs = [[tokenize_zh(r)] for r in references]
    result = sacrebleu.corpus_bleu(hyps, list(zip(*refs)))
    return round(result.score, 4)


def compute_rouge(hypotheses: list, references: list) -> dict:
    """ROUGE-1 / ROUGE-2 / ROUGE-L"""
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    scores = {"rouge1": [], "rouge2": [], "rougeL": []}
    for hyp, ref in zip(hypotheses, references):
        s = scorer.score(ref, hyp)
        for k in scores:
            scores[k].append(s[k].fmeasure)
    return {k: round(sum(v) / len(v), 4) for k, v in scores.items()}


def compute_bert_score(hypotheses: list, references: list) -> float:
    """BERTScore F1（使用 bert-base-chinese）"""
    print("[BERTScore] 计算中（首次运行会下载 bert-base-chinese）...")
    P, R, F = bert_score(
        hypotheses,
        references,
        lang="zh",
        model_type="bert-base-chinese",
        verbose=False,
    )
    return round(F.mean().item(), 4)


# ── 主流程 ────────────────────────────────────────────────────
def main():
    args = parse_args()

    # 读取测试集
    with open(args.test_file, "r", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]

    if args.max_samples:
        samples = samples[: args.max_samples]

    print(f"[评估] 共 {len(samples)} 条样本")

    model, tokenizer = load_model(args.base_model, args.adapter_dir)

    hypotheses, references = [], []
    details = []

    for s in tqdm(samples, desc="生成中"):
        pred = generate_one(
            model, tokenizer,
            s.get("instruction", "请转换为甄嬛体"),
            s.get("input", ""),
            args.max_new_tokens,
        )
        ref = s["output"]
        hypotheses.append(pred)
        references.append(ref)
        details.append({"input": s.get("input", ""), "reference": ref, "prediction": pred})

    # 计算指标
    bleu   = compute_bleu(hypotheses, references)
    rouge  = compute_rouge(hypotheses, references)
    bscore = compute_bert_score(hypotheses, references)

    metrics = {
        "num_samples": len(samples),
        "BLEU-4":      bleu,
        "ROUGE-1":     rouge["rouge1"],
        "ROUGE-2":     rouge["rouge2"],
        "ROUGE-L":     rouge["rougeL"],
        "BERTScore-F1": bscore,
    }

    print("\n" + "=" * 40)
    print("评估结果")
    print("=" * 40)
    for k, v in metrics.items():
        print(f"  {k:<18}: {v}")
    print("=" * 40)

    # 保存结果
    output = {"metrics": metrics, "details": details}
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\n[完成] 详细结果已保存至 {args.output_file}")


if __name__ == "__main__":
    main()
