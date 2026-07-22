import pandas as pd
import time
import os
from openai import OpenAI
from tqdm import tqdm

# ========== 1. API ==========
client = OpenAI(
    api_key="sk-e271d3552fda4cb2960eb672edc5e83d",
    base_url="https://api.deepseek.com"
)

# ========== 2. 读取数据 ==========
df = pd.read_excel(r"D:\学习资料\NLP\大作业\data\processed_data\zhenhuan_dialogue.xlsx")

# ========== 3. checkpoint文件 ==========
ckpt_file = "checkpoint.csv"

if os.path.exists(ckpt_file):
    ckpt = pd.read_csv(ckpt_file)
    print("加载断点文件")
else:
    ckpt = df.copy()
    ckpt["现代汉语"] = ""
    ckpt["状态"] = "pending"
    ckpt.to_csv(ckpt_file, index=False)

# ========== 4. prompt函数 ==========
def build_prompt(text):
    return f"""
请将下面的《甄嬛传》台词改写成现代日常口语。

要求：
1. 保持原意
2. 不要文言文
3. 不要宫廷称谓
4. 使用现代中国人日常说话方式
5. 只输出改写结果

原句：
{text}
"""

# ========== 5. 主循环 ==========
for i in tqdm(range(len(ckpt))):

    # 已完成跳过
    if ckpt.loc[i, "状态"] == "done":
        continue

    text = str(ckpt.loc[i, "台词"])

    prompt = build_prompt(text)

    success = False

    for retry in range(3):   # ===== 重试机制 =====
        try:
            response = client.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                timeout=30
            )

            result = response.choices[0].message.content.strip()

            ckpt.loc[i, "现代汉语"] = result
            ckpt.loc[i, "状态"] = "done"

            success = True
            break

        except Exception as e:
            print(f"第{i}条，第{retry}次失败：", e)
            time.sleep(2 + retry * 2)  # 递增等待

    # 如果失败
    if not success:
        ckpt.loc[i, "状态"] = "failed"

    # ===== 每一条都保存（关键！）=====
    if i % 5 == 0:
        ckpt.to_csv(ckpt_file, index=False)

    # ===== 限速（防止API爆）=====
    time.sleep(0.3)

# 最终保存
ckpt.to_csv("zhenhuan_parallel_final.csv", index=False)

print("全部完成")