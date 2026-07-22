"""
甄嬛体风格迁移 —— Checkpoint 诊断脚本
======================================
用于排查"训练后 generate() 输出全空、eval_bleu 恒为 0"的问题。
会检查 pad/eos/decoder_start_token_id 是否冲突，并实际跑两次 generate()
（一次不限制最短长度，一次强制 min_new_tokens=5）来对比。

用法：
  python check_checkpoint.py --checkpoint ./output/checkpoint-125
  python check_checkpoint.py --checkpoint ./output/final_model --text "你今天心情如何"
"""

import argparse
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration


def main():
    parser = argparse.ArgumentParser(description="诊断 T5 checkpoint 的生成问题")
    parser.add_argument("--checkpoint", required=True, help="checkpoint 路径，例如 ./output/checkpoint-125")
    parser.add_argument("--text", default="今天天气不错", help="测试用的输入句子")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🖥️  使用设备：{device}")

    print(f"📦 加载 checkpoint：{args.checkpoint}")
    tokenizer = T5Tokenizer.from_pretrained(args.checkpoint)
    model = T5ForConditionalGeneration.from_pretrained(args.checkpoint)
    model.to(device)
    model.eval()

    # ---------- Token ID 检查 ----------
    print("\n===== Token ID 检查 =====")
    print("pad_token_id           :", tokenizer.pad_token_id, "/ model.config:", model.config.pad_token_id)
    print("eos_token_id           :", tokenizer.eos_token_id, "/ model.config:", model.config.eos_token_id)
    print("decoder_start_token_id :", model.config.decoder_start_token_id)

    if model.config.decoder_start_token_id == model.config.eos_token_id:
        print("⚠️  decoder_start_token_id 和 eos_token_id 相同！这很可能是 generate() 输出全空的根因。")
    if tokenizer.pad_token_id == tokenizer.eos_token_id:
        print("⚠️  pad_token_id 和 eos_token_id 相同！")

    # ---------- 生成测试 1：不限制最短长度 ----------
    print("\n===== 生成测试 1（不限制最短长度） =====")
    inputs = tokenizer("style transfer: " + args.text, return_tensors="pt").to(device)
    out1 = model.generate(**inputs, max_new_tokens=50, do_sample=False, num_beams=1)
    print("原始 token ids:", out1.tolist())
    print("解码结果:", repr(tokenizer.decode(out1[0], skip_special_tokens=True)))

    # ---------- 生成测试 2：强制 min_new_tokens=5，排除提前停止 ----------
    print("\n===== 生成测试 2（强制 min_new_tokens=5） =====")
    out2 = model.generate(**inputs, max_new_tokens=50, min_new_tokens=5, do_sample=False, num_beams=1)
    print("原始 token ids:", out2.tolist())
    print("解码结果:", repr(tokenizer.decode(out2[0], skip_special_tokens=True)))

    # ---------- 结论 ----------
    print("\n===== 诊断结论 =====")
    len1 = out1.shape[1]
    len2 = out2.shape[1]

    if len1 <= 2 and len2 > 2:
        print("👉 不限制长度时几乎立即停止，但强制 min_new_tokens 后能输出内容。")
        print("   更像是模型还在训练早期，倾向于优先预测 eos（损失最小的'安全策略'），")
        print("   建议继续训练几个 epoch 观察 eval_bleu 是否开始 > 0。")
    elif len1 <= 2 and len2 <= 2:
        print("👉 即使强制 min_new_tokens=5，仍然几乎没有任何实际内容输出。")
        print("   更像是 token id 配置冲突导致的结构性问题（参考上面的 ⚠️ 提示），")
        print("   需要先解决 token id 配置，再继续训练，否则跑多少个 epoch 都没用。")
    else:
        print("👉 两种情况都有正常长度的输出，说明 generate() 本身没问题。")
        print("   之前观察到的空白，可能是评估阶段用的具体输入/checkpoint 跟这里测的不一致，")
        print("   建议直接拿验证集里的真实样本再测一次。")


if __name__ == "__main__":
    main()