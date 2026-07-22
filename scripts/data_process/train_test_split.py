import pandas as pd
from sklearn.model_selection import train_test_split

# 读取数据
df = pd.read_excel(r"D:\学习资料\NLP\大作业\data\processed_data\zhenhuan_parallel_final.xlsx")

# 先划分训练集和临时集
train_df, temp_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42
)

# 再将临时集平分成验证集和测试集
valid_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=42
)

print("Train:", len(train_df))
print("Valid:", len(valid_df))
print("Test :", len(test_df))

train_df.to_excel(r"大作业\data\processed_data\train.xlsx", index=False)
valid_df.to_excel(r"大作业\data\processed_data\valid.xlsx", index=False)
test_df.to_excel(r"大作业\data\processed_data\test.xlsx", index=False)