import pandas as pd
import jieba
import torch
import torch.nn as nn
from collections import Counter
from torch.utils.data import Dataset, DataLoader

# =====================
# 参数
# =====================
TRAIN = False


BATCH_SIZE = 32
EMBED_DIM = 256
HIDDEN_DIM = 512
NUM_EPOCHS = 20
MAX_LEN = 50

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

# =====================
# 读取数据
# =====================

train_df = pd.read_excel(r"D:\学习资料\NLP\大作业\data\processed_data\train.xlsx")
valid_df = pd.read_excel(r"D:\学习资料\NLP\大作业\data\processed_data\valid.xlsx")
test_df = pd.read_excel(r"D:\学习资料\NLP\大作业\output\examples.xlsx")

# =====================
# 分词
# =====================

def tokenize(text):
    return jieba.lcut(str(text))

train_src = [tokenize(x) for x in train_df["现代汉语"]]
train_tgt = [tokenize(x) for x in train_df["台词"]]

valid_src = [tokenize(x) for x in valid_df["现代汉语"]]
valid_tgt = [tokenize(x) for x in valid_df["台词"]]

# =====================
# 建词表
# =====================

counter = Counter()

for sent in train_src + train_tgt:
    counter.update(sent)

PAD = "<pad>"
SOS = "<sos>"
EOS = "<eos>"
UNK = "<unk>"

vocab = {
    PAD:0,
    SOS:1,
    EOS:2,
    UNK:3
}

for word,count in counter.items():
    vocab[word] = len(vocab)

idx2word = {
    v:k for k,v in vocab.items()
}

VOCAB_SIZE = len(vocab)

print("Vocab Size:", VOCAB_SIZE)

# =====================
# 编码函数
# =====================

def encode(tokens):

    return [
        vocab.get(w,vocab[UNK])
        for w in tokens
    ]

# =====================
# Dataset
# =====================

class DialogueDataset(Dataset):

    def __init__(self, src, tgt):

        self.src = src
        self.tgt = tgt

    def __len__(self):
        return len(self.src)

    def __getitem__(self, idx):

        src = encode(self.src[idx])

        tgt = (
            [vocab[SOS]]
            + encode(self.tgt[idx])
            + [vocab[EOS]]
        )

        return src, tgt

# =====================
# Padding
# =====================

def collate_fn(batch):

    src_batch = []
    tgt_batch = []

    for src,tgt in batch:

        src = src[:MAX_LEN]
        tgt = tgt[:MAX_LEN]

        src_batch.append(src)
        tgt_batch.append(tgt)

    src_max = max(len(x) for x in src_batch)
    tgt_max = max(len(x) for x in tgt_batch)

    padded_src = []
    padded_tgt = []

    for src,tgt in zip(src_batch,tgt_batch):

        padded_src.append(
            src +
            [vocab[PAD]]*(src_max-len(src))
        )

        padded_tgt.append(
            tgt +
            [vocab[PAD]]*(tgt_max-len(tgt))
        )

    return (
        torch.tensor(padded_src),
        torch.tensor(padded_tgt)
    )

# =====================
# DataLoader
# =====================

train_loader = DataLoader(
    DialogueDataset(train_src,train_tgt),
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)

# =====================
# Encoder
# =====================

class Encoder(nn.Module):

    def __init__(self):

        super().__init__()

        self.embedding = nn.Embedding(
            VOCAB_SIZE,
            EMBED_DIM,
            padding_idx=vocab[PAD]
        )

        self.lstm = nn.LSTM(
            EMBED_DIM,
            HIDDEN_DIM,
            batch_first=True
        )

    def forward(self,x):

        emb = self.embedding(x)

        _, (hidden,cell) = self.lstm(emb)

        return hidden,cell

# =====================
# Decoder
# =====================

class Decoder(nn.Module):

    def __init__(self):

        super().__init__()

        self.embedding = nn.Embedding(
            VOCAB_SIZE,
            EMBED_DIM,
            padding_idx=vocab[PAD]
        )

        self.lstm = nn.LSTM(
            EMBED_DIM,
            HIDDEN_DIM,
            batch_first=True
        )

        self.fc = nn.Linear(
            HIDDEN_DIM,
            VOCAB_SIZE
        )

    def forward(
        self,
        x,
        hidden,
        cell
    ):

        x = x.unsqueeze(1)

        emb = self.embedding(x)

        output,(hidden,cell) = self.lstm(
            emb,
            (hidden,cell)
        )

        pred = self.fc(
            output.squeeze(1)
        )

        return pred,hidden,cell

# =====================
# Seq2Seq
# =====================

class Seq2Seq(nn.Module):

    def __init__(
        self,
        encoder,
        decoder
    ):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder

    def forward(
        self,
        src,
        tgt
    ):

        batch_size = tgt.shape[0]
        tgt_len = tgt.shape[1]

        outputs = torch.zeros(
            batch_size,
            tgt_len,
            VOCAB_SIZE
        ).to(device)

        hidden,cell = self.encoder(src)

        input_word = tgt[:,0]

        for t in range(1,tgt_len):

            output,hidden,cell = self.decoder(
                input_word,
                hidden,
                cell
            )

            outputs[:,t,:] = output

            input_word = tgt[:,t]

        return outputs

# =====================
# 初始化模型
# =====================

encoder = Encoder()
decoder = Decoder()

model = Seq2Seq(
    encoder,
    decoder
).to(device)

criterion = nn.CrossEntropyLoss(
    ignore_index=vocab[PAD]
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3
)

# =====================
# 训练
# =====================
if TRAIN:
    for epoch in range(NUM_EPOCHS):

        model.train()

        total_loss = 0

        for src,tgt in train_loader:

            src = src.to(device)
            tgt = tgt.to(device)

            optimizer.zero_grad()

            output = model(src,tgt)

            output = output[:,1:,:].reshape(
                -1,
                VOCAB_SIZE
            )

            target = tgt[:,1:].reshape(-1)

            loss = criterion(
                output,
                target
           )

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        print(
            f"Epoch {epoch+1}:",
            total_loss/len(train_loader)
        )

# =====================
# 保存模型
# =====================

    import pickle

    torch.save(
        model.state_dict(),
        "seq2seq_lstm.pt"
    )
    with open("vocab.pkl","wb") as f:
        pickle.dump(vocab,f)
    with open("idx2word.pkl","wb") as f:
        pickle.dump(idx2word,f)
    
    print("训练完成")

def translate(text,max_len=30):

    model.eval()

    tokens = jieba.lcut(str(text))

    src = encode(tokens)

    src = src[:MAX_LEN]

    src = torch.tensor(
        [src],
        dtype=torch.long
    ).to(device)

    with torch.no_grad():

        hidden,cell = model.encoder(src)

        current = torch.tensor(
            [vocab[SOS]],
            dtype=torch.long
        ).to(device)

        result = []

        for _ in range(max_len):

            output,hidden,cell = model.decoder(
                current,
                hidden,
                cell
            )

            pred = output.argmax(1).item()

            if pred == vocab[EOS]:
                break

            if pred == vocab[PAD]:
                break

            result.append(
                idx2word.get(pred,"")
            )

            current = torch.tensor(
                [pred],
                dtype=torch.long
            ).to(device)

    return "".join(result)

if not TRAIN:

    import pickle

    with open("vocab.pkl","rb") as f:
        vocab = pickle.load(f)

    with open("idx2word.pkl","rb") as f:
        idx2word = pickle.load(f)

    model.load_state_dict(
        torch.load(
            "seq2seq_lstm.pt",
            map_location=device
        )
    )

    model.eval()

    test_df["rule_output"] = test_df["现代汉语"].apply(translate)

    test_df.to_excel(r'D:\学习资料\NLP\大作业\output\seq2seq_example.xlsx', index=False)