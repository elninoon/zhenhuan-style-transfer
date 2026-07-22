import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split

# ==========================================
# 1. ⚙️ 配置區：請根據你的兩個 Excel 實際情況修改
# ==========================================

# ----- EXCEL 1: 訓練語料庫（用來訓練 RoBERTa 分類器） -----
TRAIN_EXCEL_PATH = "data/processed_data/zhenhuan_parallel_final.xlsx"  # 👈 改成你第一個 Excel 的檔名
TRAIN_SHEET_NAME = "Sheet1"                # 👈 如果有特定的 工作表 名字請修改，預設為 Sheet1
ZHENHUAN_COL_NAME = "台词"               # 👈 甄嬛體台詞所在的列名
MODERN_COL_NAME = "现代汉语"                 # 👈 現代白話文所在的列名

# ----- EXCEL 2: 模型測試域（四個模型生成的待評估數據） -----
EVAL_EXCEL_PATH = "output/all_predictions.xlsx"   # 👈 改成你第二個 Excel 的檔名
EVAL_SHEET_NAME = "Sheet1"                 # 👈 如果有特定的 工作表 名字請修改
# 假設你的第二個 Excel 裡有 4 列分別對應 4 個模型的改寫結果，請把列名精準填在這裡：
MODEL_COLUMNS = ["rule", "seq2seq", "t5", "qwen_lora"] 

# ==========================================
# 2. 📊 讀取第一個 Excel 並構建分類訓練集
# ==========================================
print("📂 正在讀取 Excel 1 (訓練語料庫)...")
df_train = pd.read_excel(TRAIN_EXCEL_PATH, sheet_name=TRAIN_SHEET_NAME)

# 清理空值並轉化為 Python 列表
zhenhuan_texts = df_train[ZHENHUAN_COL_NAME].dropna().astype(str).tolist()
modern_texts = df_train[MODERN_COL_NAME].dropna().astype(str).tolist()

print(f"✅ 成功加載訓練語料：甄嬛體 {len(zhenhuan_texts)} 條，現代文 {len(modern_texts)} 條。")

# 標籤映射：1 代表甄嬛體，0 代表現代文
texts = zhenhuan_texts + modern_texts
labels = [1] * len(zhenhuan_texts) + [0] * len(modern_texts)

# 劃分訓練集與驗證集 (80% 訓練, 20% 驗證)
train_texts, val_texts, train_labels, val_labels = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)

# ==========================================
# 3. 🧠 構建 Dataset 與加載 RoBERTa 架構
# ==========================================
class StyleDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=64):
        self.encodings = tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

    def __len__(self):
        return len(self.labels)

# 使用標準中文 BERT 基底（若要換成哈工大 RoBERTa 可改為 "hfl/chinese-roberta-wwm-ext"）
MODEL_NAME = "bert-base-chinese"  
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

train_dataset = StyleDataset(train_texts, train_labels, tokenizer)
val_dataset = StyleDataset(val_texts, val_labels, tokenizer)

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    preds = np.argmax(predictions, axis=1)
    return {"accuracy": np.sum(preds == labels) / len(labels)}

# ==========================================
# 4. 🚀 啟動分類器微調（Fine-Tuning）
# ==========================================
training_args = TrainingArguments(
    output_dir="./roberta_style_classifier",
    num_train_epochs=3,              # 3 輪即可讓模型具備極強的判別能力
    per_device_train_batch_size=8,   # 根據顯存大小調整，小顯卡 8-16 即可
    per_device_eval_batch_size=8,
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    report_to="none"
)

trainer = Trainer(
    model=model, args=training_args,
    train_dataset=train_dataset, eval_dataset=val_dataset,
    compute_metrics=compute_metrics
)

print("\n🔥 開始微調 RoBERTa 甄嬛體風格分類器...")
trainer.train()
print("🎉 分類器訓練完成！驗證集最佳 ACC 已鎖定。")

# ==========================================
# 5. 🔮 讀取第二個 Excel 並批量評估 4 個模型
# ==========================================
def predict_style_score(text_list, model, tokenizer):
    model.eval()
    scores = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    with torch.no_grad():
        for text in text_list:
            if not isinstance(text, str) or text.strip() == "":
                scores.append(0.0)
                continue
            inputs = tokenizer(text, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
            scores.append(probs[1])  # 屬於標籤 1 (甄嬛體) 的概率得分
    return np.mean(scores)

print("\n📂 正在讀取 Excel 2 (待評估的模型生成結果)...")
df_eval = pd.read_excel(EVAL_EXCEL_PATH, sheet_name=EVAL_SHEET_NAME)

final_results = {}
for model_col in MODEL_COLUMNS:
    if model_col in df_eval.columns:
        generated_texts = df_eval[model_col].dropna().astype(str).tolist()
        # 批量計算該模型所有生成文本的平均風格置信度
        mean_score = predict_style_score(generated_texts, model, tokenizer)
        final_results[model_col] = mean_score
        print(f"📊 模型 [{model_col}] 評估完成 --> 👑 平均風格得分: {mean_score:.4f}")
    else:
        print(f"⚠️ 警告: Excel 2 中未找到列名 [{model_col}]，請檢查配置。")

# ==========================================
# 6. 📋 打印直接複製到論文的 Markdown 表格
# ==========================================
print("\n✨ 論文專屬【風格遷移準確率對比表】(直接複製到你的大作業):")
print("| 評估模型方案 | 風格相似度得分 (Style Accuracy) ↑ |")
print("| :--- | :---: |")
for m_name, score in final_results.items():
    print(f"| {m_name} | {score*100:.2f}% |")