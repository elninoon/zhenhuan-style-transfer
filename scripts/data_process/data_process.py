import os
import re
import glob
import pandas as pd
import cn2an

# 1. 设定你的原始数据文件夹路径
input_folder = r"D:\学习资料\NLP\大作业\data\raw_data"
file_pattern = os.path.join(input_folder, "甄嬛传剧本*.txt")
file_list = glob.glob(file_pattern)

print(f"共找到 {len(file_list)} 个剧本文件：")
for f in file_list:
    print(f" - {os.path.basename(f)}")

# 2. 说话人映射与消歧字典
speaker_mapping = {
    # 核心主角及后宫小主
    "莞贵人": "甄嬛", "莞嫔": "甄嬛", "熹妃": "甄嬛", "熹贵妃": "甄嬛", "钮祜禄氏": "甄嬛",
    "眉庄": "沈眉庄", "沈贵人": "沈眉庄", "惠贵人": "沈眉庄", "惠嫔": "沈眉庄", "惠妃": "沈眉庄",
    "陵容": "安陵容", "安答应": "安陵容", "安常在": "安陵容", "安嫔": "安陵容", "鹂妃": "安陵容",
    "华妃": "华妃", "华贵妃": "华妃", "年妃": "华妃", "年世兰": "华妃", "年答应": "华妃",
    "敬嫔": "敬妃", "敬贵妃": "敬妃", "敬贵太妃": "敬妃",
    "端妃": "端妃", "端皇贵妃": "端妃",
    "文鸳": "祺嫔", "瓜尔佳文鸳": "祺嫔",
    "欣常在": "欣贵人", "欣嫔": "欣贵人", "欣太嫔": "欣贵人",
    "曹贵人": "曹贵人", "襄嫔": "曹贵人",
    "叶澜依": "叶澜依", "澜依": "叶澜依",
    "淳儿": "方淳意", "淳常在": "方淳意", "淳贵人": "方淳意",
    "青樱": "青樱", "富察氏青樱": "青樱",
    "皇帝": "皇上", "雍正": "皇上", "四阿哥": "皇上", 
    "皇帝，": "皇上",

    # 皇室宗亲与皇子
    "弘历": "四阿哥弘历", "弘时": "三阿哥弘时", "弘曕": "六阿哥弘曕",
    "允礼": "果郡王", "十七阿哥": "果郡王",
    "允禧": "慎郡王", "二十一阿哥": "慎郡王",
    "敦亲王福晋": "敦亲王福晋", "敦福晋": "敦亲王福晋",

    # 甄嬛家族
    "甄远道": "甄远道", "甄父": "甄远道", "甄母": "甄母", "玉娆": "甄玉娆",
    "甄父甄母": "甄远道一家", "甄远道一家": "甄远道一家",

    # 医疗与玄学
    "江诚": "江太医", "江慎": "江太医",
    "钦天监正使": "季惟生", "正使": "季惟生",

    # 寺庙尼姑
    "静岸": "静岸师太", "静白": "静白师太", "莫言": "莫言师太",

    # 多人合称标准化
    "甄嬛眉庄": "甄嬛/沈眉庄", "敬嫔眉庄": "敬妃/沈眉庄", "敬妃甄嬛": "敬妃/甄嬛",
    "敬妃甄嬛欣常在": "敬妃/甄嬛/欣贵人", "敬妃眉庄陵容": "敬妃/沈眉庄/安陵容",
    "敬妃浣碧": "敬妃/浣碧", "甄嬛陵容": "甄嬛/安陵容", "甄嬛淳儿": "甄嬛/方淳意",
    "皇后陵容": "皇后/安陵容", "皇后敬贵妃": "皇后/敬妃", "甄嬛敬贵妃": "甄嬛/敬妃",
    "流朱浣碧": "流朱/浣碧", "浣碧流朱": "流朱/浣碧", "眉庄富察陵容": "沈眉庄/富察贵人/安陵容",
    "甄嬛眉庄富察陵容": "甄嬛/沈眉庄/富察贵人/安陵容", "隆科多张廷玉": "隆科多/张廷玉",
    "大臣甲乙": "大臣们", "采月采星": "采月/采星", "小印子小荷子": "小印子/小荷子",
    "温实初的跟班": "温实初跟班", "跟班": "温实初跟班",

    # 彻底的脏数据（打上删除标记）
    "朕今日过来，是有个打算想告诉你": "REMOVE_LINE",
    "既然": "REMOVE_LINE",
    "三人": "REMOVE_LINE",
    "甲乙": "REMOVE_LINE",
    "众": "REMOVE_LINE"
}

data = []

# 3. 提取并转换数字的辅助函数
def extract_number(text):
    if not text:
        return 0
    match = re.search(r'第\s*([0-9一二三四五六七八九十百零〇]+)\s*[集幕]', text)
    if match:
        num_str = match.group(1)
        try:
            return cn2an.cn2an(num_str, "smart")
        except:
            if num_str.isdigit():
                return int(num_str)
    return 0

# 4. 循环遍历处理每一个 txt 文件
for file_path in file_list:
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 这里初始化为整数 0，避免未识别时写入字符串导致后期排序报错
    current_episode = 0
    current_scene = 0

    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        # 自动更新集数和幕数
        if "第" in line and "集" in line:
            current_episode = extract_number(line)
            continue
        if "第" in line and "幕" in line:
            current_scene = extract_number(line)
            continue
            
        # 过滤掉纯旁白或场景描写
        if line.startswith(('（', '(')) and line.endswith(('）', ')')):
            continue
            
        # 解析说话人和台词
        if '：' in line:
            speaker, line_text = line.split('：', 1)
            
            # 清洗名字和台词中的动作注释
            speaker = re.sub(r'（.*?）|\(.*?\)', '', speaker).strip()
            line_text = re.sub(r'（.*?）|\(.*?\)', '', line_text).strip()
            
            # 【新增强化】说话人映射消歧逻辑
            # 如果在字典里，进行替换；如果不在，保持原样（如苏培盛、槿汐等）
            mapped_speaker = speaker_mapping.get(speaker, speaker)
            
            # 如果命中脏数据标记，直接跳过本行
            if mapped_speaker == "REMOVE_LINE":
                continue

            if len(line_text) <= 8:
                continue
            
            # 过滤掉空白台词（保留短台词如“赏赐！”、“放肆！”）
            if line_text:
                data.append({
                    "来源文件": os.path.basename(file_path),
                    "集数": current_episode,
                    "幕数": current_scene,
                    "原始说话人": speaker,          # 保留原始对照，方便Debug
                    "说话人": mapped_speaker,       # 统一后的标准发言人
                    "台词": line_text
                })

# 5. 统一导出为一个 Excel 文件
if data:
    df = pd.DataFrame(data)
    
    sample_df = df.sample(
    n=5000,
    random_state=42)

    # 按照纯数值的集数和幕数进行精确排序
    df.sort_values(by=["集数", "幕数"], inplace=True)
    
    output_path = r"D:\学习资料\NLP\大作业\data\processed_data\full_zhenhuan_dialogue.xlsx"
    
    # 自动创建不存在的输出目录
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    df.to_excel(output_path, index=False)
    print(f"\n🎉 搞定！7个文件的语料已成功合并、消歧并清洗！")
    print(f"数据已保存在：{output_path}")
else:
    print("\n❌ 未能提取到任何有效数据，请检查 txt 格式或路径是否正确。")