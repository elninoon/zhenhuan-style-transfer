"""
Qwen2.5-3B-Instruct LoRA 微调脚本
适配环境：16-20GB 显存，1000-5000 条训练数据
任务示例：现代汉语 → 甄嬛体风格迁移
用法：python train_qwen_lora.py
"""

# ============================================================
# 0. 依赖安装（首次运行前执行）
# pip install torch transformers datasets peft trl accelerate
# ============================================================

import os
import json
import torch
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTConfig, SFTTrainer

# ============================================================
# 1. 全局配置（按需修改这里）
# ============================================================

CONFIG = {
    # 模型
    "model_name": "/root/autodl-tmp/Qwen2.5-3B-Instruct",   # 也可换成 7B，显存够的话

    # 数据路径（jsonl 格式，字段见下方说明）
    "train_file": "train.jsonl",
    "val_file": "val.jsonl",          # 没有验证集时设为 None

    # 输出目录
    "output_dir": "./qwen_lora_output",
    "adapter_dir": "./qwen_lora_adapter",

    # LoRA 超参
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,

    # 训练超参（16-20GB 显存推荐值）
    "num_train_epochs": 3,
    "per_device_train_batch_size": 2,
    "per_device_eval_batch_size": 2,
    "gradient_accumulation_steps": 8,   # 等效 batch_size = 2 * 8 = 16
    "learning_rate": 2e-4,
    "warmup_ratio": 0.05,
    "lr_scheduler_type": "cosine",
    "max_seq_length": 512,              # 甄嬛体任务一般用不到太长

    # 日志与保存
    "logging_steps": 10,
    "save_steps": 50,
    "eval_steps": 50,
    "save_total_limit": 3,

    # 精度（16-20GB 推荐 bf16；如果不支持 bf16 改为 fp16=True）
    "bf16": True,
    "fp16": False,
}

# ============================================================
# 2. 数据格式说明
# ============================================================
# train.jsonl 每行一个 JSON，包含以下字段：
#   {"instruction": "请转换为甄嬛体", "input": "今天下雨了", "output": "今儿个天色阴沉，细雨绵绵。"}
#
# 若没有 input 字段，可以只用 instruction + output：
#   {"instruction": "请转换为甄嬛体：今天下雨了", "output": "今儿个天色阴沉，细雨绵绵。"}
#
# 下方提供生成示例数据的函数，用于快速测试

def make_sample_data(path: str, n: int = 10):
    """生成 n 条示例数据，用于调试流程（实际训练请替换为真实数据）"""
    samples = [
        {"instruction": "请转换为甄嬛体", "input": "今天下雨了",   "output": "今儿个天色阴沉，细雨绵绵，倒是别有一番景致。"},
        {"instruction": "请转换为甄嬛体", "input": "我很开心",     "output": "臣妾心下欢喜，犹如春日暖阳，照得人心生暖意。"},
        {"instruction": "请转换为甄嬛体", "input": "我困了",       "output": "臣妾身子略感疲乏，想早些安置。"},
        {"instruction": "请转换为甄嬛体", "input": "吃饭了吗",     "output": "不知爷可用过膳了？"},
        {"instruction": "请转换为甄嬛体", "input": "你好漂亮",     "output": "姐姐容颜倾城，当真令人见之忘俗。"},
        {"instruction": "请转换为甄嬛体", "input": "别理我",       "output": "臣妾心绪不宁，还望爷恕罪，暂且回避片刻。"},
        {"instruction": "请转换为甄嬛体", "input": "我生气了",     "output": "臣妾心中积郁，委实难以自持。"},
        {"instruction": "请转换为甄嬛体", "input": "好冷啊",       "output": "这天寒地冻的，冷意直往骨子里钻。"},
        {"instruction": "请转换为甄嬛体", "input": "我想你了",     "output": "每每念及，心下便是一阵惆怅，不知爷可安好。"},
        {"instruction": "请转换为甄嬛体", "input": "今天真热",     "output": "今儿个暑气逼人，热得人昏昏沉沉的。"},
    ]
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            f.write(json.dumps(samples[i % len(samples)], ensure_ascii=False) + "\n")
    print(f"[数据] 已生成示例数据 → {path}（共 {n} 条，仅供调试）")


# ============================================================
# 3. 数据预处理
# ============================================================

def build_prompt(example: dict, tokenizer) -> dict:
    """将一条数据构造为 Qwen Chat Template 格式"""
    user_content = example["instruction"]
    if example.get("input", "").strip():
        user_content = f"{example['instruction']}\n{example['input']}"

    messages = [
        {"role": "user",      "content": user_content},
        {"role": "assistant", "content": example["output"]},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text}


def load_and_preprocess(tokenizer):
    """加载并预处理数据集"""
    train_file = CONFIG["train_file"]
    val_file   = CONFIG["val_file"]

    # 如果训练文件不存在，生成示例数据
    if not os.path.exists(train_file):
        print(f"[警告] 未找到 {train_file}，自动生成 100 条示例数据用于测试")
        make_sample_data(train_file, n=100)

    data_files = {"train": train_file}
    if val_file and os.path.exists(val_file):
        data_files["validation"] = val_file

    raw = load_dataset("json", data_files=data_files)

    # 若没有验证集，从训练集分割 10%
    if "validation" not in raw:
        split = raw["train"].train_test_split(test_size=0.1, seed=42)
        raw["train"]      = split["train"]
        raw["validation"] = split["test"]
        print(f"[数据] 自动切分验证集：train={len(raw['train'])}，val={len(raw['validation'])}")

    # 构造 prompt
    fn = lambda ex: build_prompt(ex, tokenizer)
    raw = raw.map(fn, remove_columns=raw["train"].column_names)

    print(f"[数据] 训练集：{len(raw['train'])} 条，验证集：{len(raw['validation'])} 条")
    print(f"[数据] 示例 prompt：\n{raw['train'][0]['text'][:300]}\n...")
    return raw


# ============================================================
# 4. 模型与 LoRA
# ============================================================

def load_model_and_tokenizer():
    model_name = CONFIG["model_name"]
    print(f"[模型] 加载 {model_name} ...")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        padding_side="right",   # SFT 训练时右填充
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if CONFIG["bf16"] else torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False          # 训练时关闭 kv-cache

    return model, tokenizer


def build_lora_config():
    return LoraConfig(
        r=CONFIG["lora_r"],
        lora_alpha=CONFIG["lora_alpha"],
        lora_dropout=CONFIG["lora_dropout"],
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )


# ============================================================
# 5. 训练
# ============================================================

def train():
    # 加载模型
    model, tokenizer = load_model_and_tokenizer()

    # 打印可训练参数量
    lora_config = build_lora_config()
    peft_model  = get_peft_model(model, lora_config)
    peft_model.print_trainable_parameters()

    # 加载数据
    dataset = load_and_preprocess(tokenizer)

    # 训练参数
    training_args = SFTConfig(
        output_dir=CONFIG["output_dir"],

        num_train_epochs=CONFIG["num_train_epochs"],
        per_device_train_batch_size=CONFIG["per_device_train_batch_size"],
        per_device_eval_batch_size=CONFIG["per_device_eval_batch_size"],
        gradient_accumulation_steps=CONFIG["gradient_accumulation_steps"],

        learning_rate=CONFIG["learning_rate"],
        warmup_ratio=CONFIG["warmup_ratio"],
        lr_scheduler_type=CONFIG["lr_scheduler_type"],
        weight_decay=0.01,

        bf16=CONFIG["bf16"],
        fp16=CONFIG["fp16"],

        logging_steps=CONFIG["logging_steps"],
        eval_strategy="steps",
        eval_steps=CONFIG["eval_steps"],
        save_strategy="steps",
        save_steps=CONFIG["save_steps"],
        save_total_limit=CONFIG["save_total_limit"],

        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        report_to="none",            # 不上报 wandb；需要的话改为 "wandb"
        dataloader_num_workers=2,
        #group_by_length=True,        # 相似长度的样本分组，减少 padding
        dataset_text_field="text",
        #max_seq_length=CONFIG["max_seq_length"],
        
    )

    trainer = SFTTrainer(
        model=peft_model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        #peft_config=lora_config,
        #max_seq_length=CONFIG["max_seq_length"],
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    print("[训练] 开始训练 ...")
    trainer.train()

    # 保存 adapter
    trainer.model.save_pretrained(CONFIG["adapter_dir"])
    tokenizer.save_pretrained(CONFIG["adapter_dir"])
    print(f"[完成] LoRA adapter 已保存至 {CONFIG['adapter_dir']}")


# ============================================================
# 6. 推理（训练完成后调用）
# ============================================================

def inference(text_input: str, adapter_dir: str = None):
    """
    用微调后的模型做一次推理
    adapter_dir: LoRA adapter 路径，默认使用 CONFIG['adapter_dir']
    """
    from peft import PeftModel

    if adapter_dir is None:
        adapter_dir = CONFIG["adapter_dir"]

    model_name = CONFIG["model_name"]
    print(f"[推理] 加载基础模型 + adapter ...")

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()

    messages = [{"role": "user", "content": f"请转换为甄嬛体\n{text_input}"}]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
        )

    # 只截取新生成的部分
    input_len = inputs["input_ids"].shape[1]
    generated = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)
    print(f"\n输入：{text_input}")
    print(f"输出：{generated}")
    return generated


# ============================================================
# 7. 入口
# ============================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Qwen2.5 LoRA 微调脚本")
    parser.add_argument(
        "--mode",
        choices=["train", "infer"],
        default="train",
        help="train: 训练模式；infer: 推理模式",
    )
    parser.add_argument(
        "--text",
        type=str,
        default="今天天气真好，我心情很好。",
        help="推理模式下的输入文本",
    )
    args = parser.parse_args()

    if args.mode == "train":
        train()
    else:
        inference(args.text)
