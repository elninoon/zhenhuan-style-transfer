"""
excel_to_jsonl.py —— Excel 转 JSONL 训练数据

支持三种常见表格布局（用 --mode 指定）：

  Mode A（三列）：instruction | input | output
  Mode B（两列）：input | output   （instruction 用 --instruction 参数统一指定）
  Mode C（单列）：只有 output      （把整列作为无条件生成数据）

用法示例：
  python excel_to_jsonl.py data.xlsx --mode a --output train.jsonl
  python excel_to_jsonl.py data.xlsx --mode b --instruction "请转换为甄嬛体" --output train.jsonl
  python excel_to_jsonl.py data.xlsx --mode b --input_col source --output_col target --output train.jsonl
  python excel_to_jsonl.py data.xlsx --mode a --sheet Sheet2 --split --val_ratio 0.1
"""

import argparse
import json
import os
import sys
import pandas as pd
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Excel → JSONL 转换工具")
    p.add_argument("excel_file",          help="Excel 文件路径（.xlsx / .xls）")
    p.add_argument("--mode",      default="b",
                   choices=["a", "b", "c"],
                   help="a=三列(instruction/input/output)  b=两列(input/output)  c=单列(output)")
    p.add_argument("--sheet",     default=0,   help="Sheet 名称或索引，默认第一张")
    p.add_argument("--header",    type=int, default=0,
                   help="标题行所在行号（0-indexed），默认 0")

    # 列名映射（默认值覆盖不了就用位置）
    p.add_argument("--instruction_col", default="instruction", help="Mode A：instruction 列名")
    p.add_argument("--input_col",       default="input",       help="Mode A/B：input 列名")
    p.add_argument("--output_col",      default="output",      help="所有 mode：output 列名")

    # Mode B 固定 instruction
    p.add_argument("--instruction", default="请转换为甄嬛体",
                   help="Mode B/C：统一的 instruction 字符串")

    # 数据清洗
    p.add_argument("--drop_empty", action="store_true", default=True,
                   help="丢弃 output 为空的行（默认开启）")
    p.add_argument("--min_output_len", type=int, default=2,
                   help="output 最短字符数，过短的行会被过滤")

    # 切分
    p.add_argument("--split",     action="store_true", help="是否切分 train/val")
    p.add_argument("--val_ratio", type=float, default=0.1, help="验证集比例，默认 0.1")
    p.add_argument("--seed",      type=int,   default=42)

    # 输出
    p.add_argument("--output",    default="train.jsonl", help="输出文件路径")

    return p.parse_args()


# ── 工具函数 ──────────────────────────────────────────────────

def find_col(df: pd.DataFrame, name: str, fallback_idx: int) -> str:
    """按列名查找，找不到就用位置索引"""
    if name in df.columns:
        return name
    cols = list(df.columns)
    if fallback_idx < len(cols):
        print(f"  [提示] 未找到列 '{name}'，使用第 {fallback_idx+1} 列 '{cols[fallback_idx]}'")
        return cols[fallback_idx]
    raise ValueError(f"找不到列 '{name}'，且表格只有 {len(cols)} 列")


def clean(val) -> str:
    if pd.isna(val):
        return ""
    return str(val).strip()


def to_jsonl(records: list, path: str):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  → 已写入 {len(records)} 条  [{path}]")


# ── 主逻辑 ────────────────────────────────────────────────────

def convert(args):
    # 读取 Excel
    sheet = int(args.sheet) if str(args.sheet).isdigit() else args.sheet
    df = pd.read_excel(args.excel_file, sheet_name=sheet, header=args.header, dtype=str)
    df = df.fillna("")
    print(f"[读取] {args.excel_file}  共 {len(df)} 行，{len(df.columns)} 列")
    print(f"       列名：{list(df.columns)}")

    records = []

    if args.mode == "a":
        ic = find_col(df, args.instruction_col, 0)
        inc = find_col(df, args.input_col,       1)
        oc  = find_col(df, args.output_col,       2)
        for _, row in df.iterrows():
            inst = clean(row[ic])
            inp  = clean(row[inc])
            out  = clean(row[oc])
            if not out or len(out) < args.min_output_len:
                continue
            records.append({"instruction": inst, "input": inp, "output": out})

    elif args.mode == "b":
        inc = find_col(df, args.input_col,  0)
        oc  = find_col(df, args.output_col, 1)
        for _, row in df.iterrows():
            inp = clean(row[inc])
            out = clean(row[oc])
            if not out or len(out) < args.min_output_len:
                continue
            records.append({"instruction": args.instruction, "input": inp, "output": out})

    elif args.mode == "c":
        oc = find_col(df, args.output_col, 0)
        for _, row in df.iterrows():
            out = clean(row[oc])
            if not out or len(out) < args.min_output_len:
                continue
            records.append({"instruction": args.instruction, "input": "", "output": out})

    print(f"[清洗] 保留 {len(records)} 条（过滤掉 {len(df)-len(records)} 条空行/过短行）")

    # 切分
    if args.split:
        import random
        random.seed(args.seed)
        random.shuffle(records)
        n_val = max(1, int(len(records) * args.val_ratio))
        val_records   = records[:n_val]
        train_records = records[n_val:]

        base = Path(args.output).stem
        out_dir = Path(args.output).parent
        to_jsonl(train_records, str(out_dir / f"{base}_train.jsonl"))
        to_jsonl(val_records,   str(out_dir / f"{base}_val.jsonl"))
    else:
        to_jsonl(records, args.output)

    # 预览前 2 条
    print("\n[预览] 前 2 条样本：")
    for r in records[:2]:
        print(" ", json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    args = parse_args()
    if not os.path.exists(args.excel_file):
        print(f"[错误] 找不到文件：{args.excel_file}")
        sys.exit(1)
    convert(args)
