# 甄嬛体风格迁移 · T5-base-Chinese 微调

NLP 课程大作业 · Seq2Seq 风格迁移

---

## 项目结构

```
t5_style_transfer/
├── data/
│   ├── train.csv          # 训练集
│   ├── valid.csv          # 验证集
│   └── test.csv           # 测试集
│
├── train_t5.py            # 训练脚本（含 BLEU 验证 + 自动选最优模型）
├── predict.py             # 推理脚本（单句 / 批量 / 交互模式）
├── evaluate_model.py      # 评估脚本（BLEU + ROUGE-L + BERTScore）
├── requirements.txt
└── output/                # 训练产物（自动生成）
    └── final_model/       # 最终模型
```

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备数据

`data/train.csv` / `valid.csv` / `test.csv` 格式：

```
source,target
今天下雨了,今日这天色阴沉得很，想来是要落雨了。
我饿了,本宫这腹中倒是空落落的，竟有些饥饿起来。
```

建议比例：Train 80% / Valid 10% / Test 10%

### 3. 训练

```bash
python train_t5.py
```

训练过程中每个 epoch 自动计算验证集 BLEU，训练结束后加载 **BLEU 最高** 的 checkpoint。

### 4. 推理

```bash
# 单句
python predict.py --text "今天下雨了"

# 批量（每行一句）
python predict.py --file ./data/test_raw.txt --output ./output/results.txt

# 交互模式
python predict.py
```

### 5. 评估

```bash
python evaluate_model.py
```

输出：

```
==================================================
  模型：./output/final_model
==================================================
  指标              值
------------------------------
  BLEU            25.30
  ROUGE-L         38.10
  BERTScore-F1    91.00
==================================================
```

---

## 显存不足时的调整方案

| 设备        | 建议修改                                      |
|------------|----------------------------------------------|
| 6G 显存     | `MODEL_NAME = "uer/t5-small-chinese-cluecorpussmall"` |
| 8G 显存     | `BATCH_SIZE = 4` + `GRAD_ACCUM = 2`          |
| CPU 训练    | `fp16 = False`                                |

---

## 论文实验表格参考

| Model           | BLEU  | ROUGE-L | BERTScore-F1 |
|----------------|-------|---------|--------------|
| BiLSTM+Attn    | 12.4  | 21.8    | 81.00        |
| Transformer    | 18.7  | 29.5    | 86.00        |
| T5-base-Chinese| 25.3  | 38.1    | 91.00        |
