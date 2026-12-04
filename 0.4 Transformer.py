'''
手撕Transformer，用于学习目的：把德语翻译成英语
当然，主要还是靠AI，毕竟语法层面的东西有了AI之后就用得少了，过几天就忘了……


其他情况无需造轮子，直接调库，比如：
torch.nn.MultiheadAttention
torch.nn.TransformerEncoderLayer
torch.nn.TransformerDecoderLayer
torch.nn.TransformerEncoder
torch.nn.TransformerDecoder
torch.nn.Transformer
torch.nn.Embedding
torch.nn.LayerNorm
……等

位置编码似乎没有库，需要自己实现

'''



import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
import os
import time
import matplotlib.pyplot as plt

# Hugging Face 国内镜像站（必须在 import datasets 之前设置才生效；
# 如果网络可直连 huggingface.co 或已自行配置代理，可删除本行）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


from datasets import load_dataset  # Hugging Face datasets
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from huggingface_hub import hf_hub_download







#一些简单的超参数

num_layers = 2       # 层数，原论文为6
d_model = 16         # 嵌入的维度，原论文为512
dff = 32             # 前馈网络的维度，原论文为2048
num_heads = 4        # 注意力头数，原论文为8
dropout_rate = 0.1   # dropout率

# 划分数据集：前2048个作为训练集，接下来256个作为验证集 —— 为了加快训练速度，只使用了部分数据
train_size = 2048
val_size = 256

VOCAB_SIZE = 10240# 词汇表大小
MAX_TOKENS = 128  # 每条序列的最大长度
BATCH_SIZE = 16   # 每个批次的样本数
EPOCHS = 64       # 训练轮数
WARMUP_STEPS = 512  # 预热步数
LR = 2.0            # Adam参数之学习率







# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

torch.manual_seed(42)
torch.cuda.manual_seed(42)


# 加载 OPUS Books 德英翻译数据集
# 首次运行自动下载到本地 .\dataset 目录，之后离线加载
# 翻译方向：德语 → 英语

# 数据集本地存放路径
local_parquet_path = Path("./dataset/huggingface/opus_books/de-en/train-00000-of-00001.parquet")

# 本地不存在则从 Hugging Face 下载（约 10MB），已存在则跳过
if not local_parquet_path.exists():
    print(f"本地未找到数据集，开始下载到 {local_parquet_path} ...")
    hf_hub_download(
        repo_id="Helsinki-NLP/opus_books",
        filename="de-en/train-00000-of-00001.parquet",
        repo_type="dataset",
        local_dir="./dataset/huggingface/opus_books",
    )
    print("下载完成")

# 从本地 parquet 文件加载数据集
full_train = load_dataset("parquet", data_files=str(local_parquet_path), split="train")



train_examples = full_train.select(range(min(train_size, len(full_train))))
val_examples = full_train.select(range(train_size, min(train_size + val_size, len(full_train))))

print(f"训练样本数: {len(train_examples)}")
print(f"验证样本数: {len(val_examples)}")
print(f"示例数据格式: {train_examples[100]}")





'''
原论文的共享 BPE 是为 WMT 基准做的性能优化选择；
本代码用两个独立分词器是简化，两个独立分词器的代码逻辑对称、直白：train_tokenizer 调两次即可。
两者对 Transformer 模型的结构、数学原理没有任何影响，只是数据处理策略不同。
'''


# 使用 Hugging Face tokenizers 库训练 BPE（Byte-Pair Encoding，字节对编码）分词器
# 定义特殊标记
SPECIAL_TOKENS = ['[PAD]', '[UNK]', '[START]', '[END]']

# 为德语和英语创建分词器的辅助函数
def train_tokenizer(texts, vocab_size=VOCAB_SIZE):
    """训练一个BPE分词器"""
    tokenizer = Tokenizer(BPE(unk_token='[UNK]'))
    tokenizer.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=2,
        show_progress=False   # 关闭进度条
    )

    # 从文本迭代器训练
    tokenizer.train_from_iterator(texts, trainer=trainer)
    return tokenizer #返回训练好的分词器

# 准备训练数据 - 注意 OPUS Books 的数据格式使用 'translation' 字典
de_texts = [example['translation']['de'] for example in train_examples]
en_texts = [example['translation']['en'] for example in train_examples]
print(f"德语示例 (源语言): {de_texts[100][:80]}...")
print(f"英语示例 (目标语言): {en_texts[100][:80]}...")


print("正在训练德语分词器（源语言）...")
tokenizer_de = train_tokenizer(de_texts)
print("正在训练英语分词器（目标语言）...")
tokenizer_en = train_tokenizer(en_texts)
print("分词器训练完成！")

# 保存分词器（分别保存 tokenizer_de.json / tokenizer_en.json）
save_path = './tokenizer'
os.makedirs(save_path, exist_ok=True)
tokenizer_de.save(os.path.join(save_path, 'tokenizer_de.json'))
tokenizer_en.save(os.path.join(save_path, 'tokenizer_en.json'))
print(f"分词器已保存到: {save_path}")



# 验证分词效果
# 注意：未设置后处理器，后续构造训练数据时需手动在首尾添加 [START]/[END]
print(f"\n德语词表大小: {tokenizer_de.get_vocab_size()}")
print(f"英语词表大小: {tokenizer_en.get_vocab_size()}")
print(f"特殊符号 id: PAD={tokenizer_de.token_to_id('[PAD]')}, "
      f"UNK={tokenizer_de.token_to_id('[UNK]')}, "
      f"START={tokenizer_de.token_to_id('[START]')}, "
      f"END={tokenizer_de.token_to_id('[END]')}")

sample_text = train_examples[100]['translation']['de']
encoded = tokenizer_de.encode(sample_text)
print(f"\n原始句子: {sample_text[:80]}...")
print(f"子词 tokens: {encoded.tokens[:20]}")
print(f"token ids:  {encoded.ids[:20]}")








'''
修剪长句子：
    如果把 max_length 设成最大值，99% 以上的句子都要补一大堆 [PAD]，严重浪费计算和显存（Transformer 注意力复杂度是长度的平方）。
    合理做法是取 100~150：覆盖 99%+ 的样本，极少数超长句子直接过滤掉，换来训练效率的大幅提升。
填充：
    是把长短不一的句子拼成矩形张量，可以一次性送进 GPU 并行计算，填充值通过 mask 被模型忽略，不影响训练结果。

'''




# ============================================================
# 构造训练数据：编码 -> 过滤 -> 批内填充
# 注意：tokenizer 未设置后处理器，需手动在首尾添加 [START]/[END]
# ============================================================

start_id = tokenizer_de.token_to_id('[START]')
end_id = tokenizer_de.token_to_id('[END]')
pad_id = tokenizer_de.token_to_id('[PAD]')   # 0

# 1) 逐条编码并过滤超长句子，得到三个并列的列表（每个元素是一个一维 LongTensor）
train_de_list = []         # 德语源序列
train_de_list_en_inputs = []  # 英语解码器输入：去掉末尾 [END]
train_de_list_en_labels = []  # 英语标签：去掉开头 [START]

# 批量分词：encode_batch 在 Rust 侧并行编码，比逐条 encode 快很多，结果完全一致
train_de_encoded = tokenizer_de.encode_batch(de_texts)
train_en_encoded = tokenizer_en.encode_batch(en_texts)

for de_enc, en_enc in zip(train_de_encoded, train_en_encoded):
    # 首尾加 [START]/[END]
    de_tokens = [start_id] + de_enc.ids + [end_id]
    en_tokens = [start_id] + en_enc.ids + [end_id]

    # 过滤超长句子：按"进入模型的实际序列长度"统一限制为 MAX_TOKENS
    # 德语整段进编码器；英语错位成输入/标签后少一个 token，故按 len(en_tokens) - 1 判断
    if len(de_tokens) > MAX_TOKENS or len(en_tokens) - 1 > MAX_TOKENS:
        continue

    # 英语输入（去掉最后一个token，即[END]）/ 英语标签（去掉第一个token，即[START]）
    train_de_list.append(torch.tensor(de_tokens, dtype=torch.long))
    train_de_list_en_inputs.append(torch.tensor(en_tokens[:-1], dtype=torch.long))
    train_de_list_en_labels.append(torch.tensor(en_tokens[1:], dtype=torch.long))

print(f"已处理训练样本数: {len(train_de_list)}。序列长度超过MAX_TOKENS={MAX_TOKENS}的样本直接过滤掉")
print(f"第100条德语长度: {len(train_de_list[100])}, 英语输入长度: {len(train_de_list_en_inputs[100])}, 英语标签长度: {len(train_de_list_en_labels[100])}")


# 验证集做同样的编码/过滤/错位
val_de_list = []
val_de_list_en_inputs = []
val_de_list_en_labels = []

val_de_encoded = tokenizer_de.encode_batch([ex['translation']['de'] for ex in val_examples])
val_en_encoded = tokenizer_en.encode_batch([ex['translation']['en'] for ex in val_examples])

for de_enc, en_enc in zip(val_de_encoded, val_en_encoded):
    de_tokens = [start_id] + de_enc.ids + [end_id]
    en_tokens = [start_id] + en_enc.ids + [end_id]

    # 过滤超长句子（同训练集：按进入模型的实际序列长度判断）
    if len(de_tokens) > MAX_TOKENS or len(en_tokens) - 1 > MAX_TOKENS:
        continue

    val_de_list.append(torch.tensor(de_tokens, dtype=torch.long))
    val_de_list_en_inputs.append(torch.tensor(en_tokens[:-1], dtype=torch.long))
    val_de_list_en_labels.append(torch.tensor(en_tokens[1:], dtype=torch.long))

print(f"已处理验证样本数: {len(val_de_list)}。序列长度超过MAX_TOKENS={MAX_TOKENS}的样本直接过滤掉")


# 2) 打包成样本字典列表：DataLoader 可直接把 list 当数据集，按索引取出字典交给 collate_fn


train_dataset = [{'de': d, 'en_inputs': i, 'en_labels': l}
                 for d, i, l in zip(train_de_list, train_de_list_en_inputs, train_de_list_en_labels)]
val_dataset = [{'de': d, 'en_inputs': i, 'en_labels': l}
               for d, i, l in zip(val_de_list, val_de_list_en_inputs, val_de_list_en_labels)]

def collate_fn(batch):
    """将批次中的样本填充到相同长度"""
    de_batch = [item['de'] for item in batch]
    en_inputs_batch = [item['en_inputs'] for item in batch]
    en_labels_batch = [item['en_labels'] for item in batch]

    # 使用 [PAD]（pad_id）进行填充
    de_padded = nn.utils.rnn.pad_sequence(de_batch, batch_first=True, padding_value=pad_id)
    en_inputs_padded = nn.utils.rnn.pad_sequence(en_inputs_batch, batch_first=True, padding_value=pad_id)
    en_labels_padded = nn.utils.rnn.pad_sequence(en_labels_batch, batch_first=True, padding_value=pad_id)

    return (de_padded, en_inputs_padded), en_labels_padded

# 3) 用 DataLoader 创建训练/验证批迭代器
train_batches = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                           collate_fn=collate_fn, num_workers=0,
                           pin_memory=True if torch.cuda.is_available() else False)
val_batches = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                         collate_fn=collate_fn, num_workers=0,
                         pin_memory=True if torch.cuda.is_available() else False)

print(f"训练批次数: {len(train_batches)}, 验证批次数: {len(val_batches)}")

# 取一个批次验证形状
(de_b, en_in_b), en_lab_b = next(iter(train_batches))
print(f"批次形状示例: de={de_b.shape}, en_inputs={en_in_b.shape}, en_labels={en_lab_b.shape}")


'''
train_batches / val_batches 是 DataLoader（惰性迭代器）：
    len() 返回批次数，批次张量只在迭代时才由 collate_fn 生成；
    每次迭代吐出一个元素，结构为 ((de_padded, en_inputs_padded), en_labels_padded)。

对应训练循环：
    for (de, en_inputs), en_labels in train_batches:
        ...
    三个张量形状均为 [BATCH_SIZE, seq_len]（seq_len 各批不同，≤ MAX_TOKENS），
    张量里每个元素是 long 整数，即 token id（范围 0~VOCAB_SIZE-1）。

训练集 shuffle=True（每个 epoch 重新打乱），验证集 shuffle=False（评估可复现）。




至此，数据集已准备完毕：训练集为 train_batches，验证集为 val_batches。

'''















def positional_encoding(length, depth):
    """
    生成位置编码矩阵
    
    参数:
        length: 序列最大长度
        depth: 嵌入维度 (d_model)
    
    返回:
        位置编码张量，形状 (length, depth)
    """
    depth = depth / 2
    
    positions = np.arange(length)[:, np.newaxis]     # (序列长度, 1)
    depths = np.arange(depth)[np.newaxis, :] / depth  # (1, 深度)
    
    angle_rates = 1 / (10000 ** depths)         # (1, 深度)
    angle_rads = positions * angle_rates        # (位置, 深度)
    
    pos_encoding = np.concatenate(
        [np.sin(angle_rads), np.cos(angle_rads)],
        axis=-1)
    
    return torch.tensor(pos_encoding, dtype=torch.float32, device=device)


class PositionalEmbedding(nn.Module):
    """
    位置嵌入层，结合词嵌入和位置编码
    
    参数:
        vocab_size: 词汇表大小
        d_model: 嵌入维度
    """
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.scale = math.sqrt(d_model)  # 预计算缩放因子，避免每次 forward 重复计算
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        # 位置编码不参与训练：它是sin/cos算出来的固定值，不需要梯度更新 → 所以不能用 nn.Parameter
        self.register_buffer('pos_encoding', positional_encoding(length=2048, depth=d_model))
    
    def forward(self, x):
        """
        参数:
            x: 输入token ID，形状 (batch_size, seq_len)
        返回:
            嵌入向量，形状 (batch_size, seq_len, d_model)
        """
        seq_len = x.size(1)
        # 获取词嵌入
        x = self.embedding(x)
        # 缩放嵌入（论文中的做法）
        x = x * self.scale
        # 添加位置编码
        x = x + self.pos_encoding[:seq_len, :]
        return x
















class CrossAttention(nn.Module):
    """
    交叉注意力层，用于连接编码器和解码器
    
    参数:
        d_model: 模型维度
        num_heads: 注意力头数
        dropout: dropout率
    """
    def __init__(self, d_model, num_heads, dropout=0.0):
        super().__init__()
        self.mha = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.layernorm = nn.LayerNorm(d_model)
        self.last_attn_scores = None
    
    def forward(self, x, context, key_padding_mask=None, return_attn=False):
        """
        参数:
            x: 查询序列 (batch, target_seq_len, d_model)
            context: 上下文序列 (batch, source_seq_len, d_model)
            key_padding_mask: 源序列的填充掩码
            return_attn: 是否返回并缓存注意力分数（绘图时开启；
                训练时保持 False 以走 SDPA/FlashAttention 快速路径）
        返回:
            输出张量，形状与x相同
        """
        attn_output, attn_scores = self.mha(
            query=x,
            key=context,
            value=context,
            key_padding_mask=key_padding_mask,
            need_weights=return_attn
        )

        # 仅在需要绘图时缓存注意力分数（detach 避免保留计算图、浪费显存）
        if return_attn:
            self.last_attn_scores = attn_scores.detach()
        else:
            self.last_attn_scores = None

        # 残差连接和层归一化
        x = self.layernorm(x + attn_output)
        return x








class GlobalSelfAttention(nn.Module):
    """
    全局自注意力层，用于编码器中处理上下文序列
    
    参数:
        d_model: 模型维度
        num_heads: 注意力头数
        dropout: dropout率
    """
    def __init__(self, d_model, num_heads, dropout=0.0):
        super().__init__()
        self.mha = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.layernorm = nn.LayerNorm(d_model)
    
    def forward(self, x, key_padding_mask=None):
        """
        参数:
            x: 输入序列 (batch, seq_len, d_model)
            key_padding_mask: 填充掩码
        返回:
            输出张量，形状与x相同
        """
        attn_output, _ = self.mha(
            query=x,
            key=x,
            value=x,
            key_padding_mask=key_padding_mask,
            need_weights=False  # 走 SDPA/FlashAttention 快速路径
        )
        # 残差连接和层归一化
        x = self.layernorm(x + attn_output)
        return x








class CausalSelfAttention(nn.Module):
    """
    因果自注意力层
    
    参数:
        d_model: 模型维度
        num_heads: 注意力头数
        dropout: dropout率
    """
    def __init__(self, d_model, num_heads, dropout=0.0):
        super().__init__()
        self.mha = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.layernorm = nn.LayerNorm(d_model)
        self._causal_mask = None  # 因果掩码缓存，避免每次 forward 重复分配
    
    def forward(self, x, key_padding_mask=None):
        """
        参数:
            x: 输入序列 (batch, seq_len, d_model)
            key_padding_mask: 填充掩码
        返回:
            输出张量，形状与x相同
        """
        seq_len = x.size(1)
        # 创建因果掩码（上三角矩阵），按 (长度, 设备) 缓存复用
        # True表示该位置应该被掩盖（不参与注意力计算）
        if (self._causal_mask is None
                or self._causal_mask.size(0) < seq_len
                or self._causal_mask.device != x.device):
            self._causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
                diagonal=1
            )
        causal_mask = self._causal_mask[:seq_len, :seq_len]
        
        attn_output, _ = self.mha(
            query=x,
            key=x,
            value=x,
            attn_mask=causal_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False  # 走 SDPA/FlashAttention 快速路径
        )
        # 残差连接和层归一化
        x = self.layernorm(x + attn_output)
        return x








class FeedForward(nn.Module):
    """
    前馈网络层，包含两个线性层和ReLU激活
    
    参数:
        d_model: 模型维度
        dff: 前馈网络隐藏层维度
        dropout_rate: dropout率
    """
    def __init__(self, d_model, dff, dropout_rate=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, dff)
        self.linear2 = nn.Linear(dff, d_model)
        self.dropout = nn.Dropout(dropout_rate)
        self.layer_norm = nn.LayerNorm(d_model)
    
    def forward(self, x):
        """
        参数:
            x: 输入张量 (batch, seq_len, d_model)
        返回:
            输出张量，形状与x相同
        """
        # 前馈网络
        ff_output = self.linear1(x)
        ff_output = F.relu(ff_output)
        ff_output = self.linear2(ff_output)
        ff_output = self.dropout(ff_output)
        
        # 残差连接和层归一化
        x = self.layer_norm(x + ff_output)
        return x













class EncoderLayer(nn.Module):
    """
    编码器层，包含全局自注意力和前馈网络
    
    参数:
        d_model: 模型维度
        num_heads: 注意力头数
        dff: 前馈网络隐藏层维度
        dropout_rate: dropout率
    """
    def __init__(self, d_model, num_heads, dff, dropout_rate=0.1):
        super().__init__()
        self.self_attention = GlobalSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout_rate
        )
        self.ffn = FeedForward(d_model, dff, dropout_rate)
    
    def forward(self, x, src_padding_mask=None):
        """
        参数:
            x: 输入张量 (batch, seq_len, d_model)
            src_padding_mask: 源序列填充掩码
        返回:
            输出张量，形状与x相同
        """
        x = self.self_attention(x, key_padding_mask=src_padding_mask)
        x = self.ffn(x)
        return x


class Encoder(nn.Module):
    """
    Transformer编码器，包含位置嵌入和多个编码器层
    
    参数:
        num_layers: 编码器层数
        d_model: 模型维度
        num_heads: 注意力头数
        dff: 前馈网络隐藏层维度
        vocab_size: 词汇表大小
        dropout_rate: dropout率
    """
    def __init__(self, num_layers, d_model, num_heads, dff, vocab_size, dropout_rate=0.1):
        super().__init__()

        self.pos_embedding = PositionalEmbedding(vocab_size=vocab_size, d_model=d_model)
        self.dropout = nn.Dropout(dropout_rate)
        
        # 使用ModuleList来注册编码器层
        self.enc_layers = nn.ModuleList([
            EncoderLayer(d_model=d_model, num_heads=num_heads, dff=dff, dropout_rate=dropout_rate)
            for _ in range(num_layers)
        ])
    
    def forward(self, x, src_padding_mask=None):
        """
        参数:
            x: 输入token ID (batch, seq_len)
            src_padding_mask: 源序列填充掩码
        返回:
            编码器输出 (batch, seq_len, d_model)
        """
        # 位置嵌入
        x = self.pos_embedding(x)  # (batch, seq_len, d_model)
        x = self.dropout(x)
        
        # 通过所有编码器层
        for enc_layer in self.enc_layers:
            x = enc_layer(x, src_padding_mask=src_padding_mask)
        
        return x








class DecoderLayer(nn.Module):
    """
    解码器层，包含因果自注意力、交叉注意力和前馈网络
    
    参数:
        d_model: 模型维度
        num_heads: 注意力头数
        dff: 前馈网络隐藏层维度
        dropout_rate: dropout率
    """
    def __init__(self, d_model, num_heads, dff, dropout_rate=0.1):
        super().__init__()
        self.causal_self_attention = CausalSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout_rate
        )
        self.cross_attention = CrossAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout_rate
        )
        self.ffn = FeedForward(d_model, dff, dropout_rate)
        self.last_attn_scores = None
    
    def forward(self, x, context, tgt_padding_mask=None, src_padding_mask=None, return_attn=False):
        """
        参数:
            x: 目标序列嵌入 (batch, tgt_seq_len, d_model)
            context: 编码器输出 (batch, src_seq_len, d_model)
            tgt_padding_mask: 目标序列填充掩码
            src_padding_mask: 源序列填充掩码
            return_attn: 是否缓存交叉注意力分数（绘图时开启）
        返回:
            输出张量 (batch, tgt_seq_len, d_model)
        """
        x = self.causal_self_attention(x, key_padding_mask=tgt_padding_mask)
        x = self.cross_attention(x, context, key_padding_mask=src_padding_mask,
                                 return_attn=return_attn)

        # 缓存最后的注意力分数以便稍后绘图
        self.last_attn_scores = self.cross_attention.last_attn_scores

        x = self.ffn(x)
        return x


class Decoder(nn.Module):
    """
    Transformer解码器，包含位置嵌入和多个解码器层
    
    参数:
        num_layers: 解码器层数
        d_model: 模型维度
        num_heads: 注意力头数
        dff: 前馈网络隐藏层维度
        vocab_size: 词汇表大小
        dropout_rate: dropout率
    """
    def __init__(self, num_layers, d_model, num_heads, dff, vocab_size, dropout_rate=0.1):
        super().__init__()

        self.pos_embedding = PositionalEmbedding(vocab_size=vocab_size, d_model=d_model)
        self.dropout = nn.Dropout(dropout_rate)
        
        # 使用ModuleList来注册解码器层
        self.dec_layers = nn.ModuleList([
            DecoderLayer(d_model=d_model, num_heads=num_heads, dff=dff, dropout_rate=dropout_rate)
            for _ in range(num_layers)
        ])
        
        self.last_attn_scores = None
    
    def forward(self, x, context, tgt_padding_mask=None, src_padding_mask=None, return_attn=False):
        """
        参数:
            x: 目标token ID (batch, tgt_seq_len)
            context: 编码器输出 (batch, src_seq_len, d_model)
            tgt_padding_mask: 目标序列填充掩码
            src_padding_mask: 源序列填充掩码
            return_attn: 是否缓存交叉注意力分数（绘图时开启）
        返回:
            解码器输出 (batch, tgt_seq_len, d_model)
        """
        # 位置嵌入
        x = self.pos_embedding(x)  # (batch, tgt_seq_len, d_model)
        x = self.dropout(x)

        # 通过所有解码器层
        for dec_layer in self.dec_layers:
            x = dec_layer(x, context, tgt_padding_mask=tgt_padding_mask,
                          src_padding_mask=src_padding_mask, return_attn=return_attn)
        
        # 保存最后一层的注意力分数
        self.last_attn_scores = self.dec_layers[-1].last_attn_scores
        
        return x










class Transformer(nn.Module):
    """
    完整的Transformer模型，包含编码器、解码器和最终线性层
    
    参数:
        num_layers: 编码器和解码器的层数
        d_model: 模型维度
        num_heads: 注意力头数
        dff: 前馈网络隐藏层维度
        input_vocab_size: 输入词汇表大小
        target_vocab_size: 目标词汇表大小
        dropout_rate: dropout率
    """
    def __init__(self, num_layers, d_model, num_heads, dff,
                 input_vocab_size, target_vocab_size, dropout_rate=0.1):
        super().__init__()
        self.encoder = Encoder(
            num_layers=num_layers,
            d_model=d_model,
            num_heads=num_heads,
            dff=dff,
            vocab_size=input_vocab_size,
            dropout_rate=dropout_rate
        )
        
        self.decoder = Decoder(
            num_layers=num_layers,
            d_model=d_model,
            num_heads=num_heads,
            dff=dff,
            vocab_size=target_vocab_size,
            dropout_rate=dropout_rate
        )
        
        self.final_layer = nn.Linear(d_model, target_vocab_size)
    
    def forward(self, src, tgt, src_padding_mask=None, tgt_padding_mask=None, return_attn=False):
        """
        参数:
            src: 源序列token ID (batch, src_seq_len)
            tgt: 目标序列token ID (batch, tgt_seq_len)
            src_padding_mask: 源序列填充掩码
            tgt_padding_mask: 目标序列填充掩码
            return_attn: 是否缓存交叉注意力分数（绘图时开启，
                训练时保持 False 以走注意力快速路径）
        返回:
            logits: 未归一化的输出分数 (batch, tgt_seq_len, target_vocab_size)
        """
        # 编码器
        enc_output = self.encoder(src, src_padding_mask=src_padding_mask)

        # 解码器
        dec_output = self.decoder(tgt, enc_output,
                                   tgt_padding_mask=tgt_padding_mask,
                                   src_padding_mask=src_padding_mask,
                                   return_attn=return_attn)
        
        # 最终线性层
        logits = self.final_layer(dec_output)
        
        return logits








# 实例化Transformer模型
transformer = Transformer(
    num_layers=num_layers,
    d_model=d_model,
    num_heads=num_heads,
    dff=dff,
    input_vocab_size=tokenizer_de.get_vocab_size(),  # 德语（源语言）
    target_vocab_size=tokenizer_en.get_vocab_size(),  # 英语（目标语言）
    dropout_rate=dropout_rate
).to(device)
print(f"\nTransformer模型已创建并移动到: {device}\n")




# 打印模型信息
print("=" * 60)
print("Transformer 模型结构")
print("=" * 60)
print(f"编码器层数: {len(transformer.encoder.enc_layers)}")
print(f"解码器层数: {len(transformer.decoder.dec_layers)}")
print(f"模型维度 (d_model): {d_model}")
print(f"注意力头数: {num_heads}")
print(f"前馈网络维度: {dff}")

# 计算模型参数数量
total_params = sum(p.numel() for p in transformer.parameters())
trainable_params = sum(p.numel() for p in transformer.parameters() if p.requires_grad)
print(f"总参数量: {total_params:,}")
print(f"可训练参数量: {trainable_params:,}")






def get_lr_scheduler(d_model, warmup_steps):
    """
    创建Transformer论文中的学习率调度函数
    
    参数:
        d_model: 模型维度
        warmup_steps: 预热步数
    返回:
        学习率调度函数
    """
    def lr_lambda(step):
        # 避免step为0时的除零错误
        step = max(step, 1)
        arg1 = step ** (-0.5)
        arg2 = step * (warmup_steps ** (-1.5))
        return (d_model ** (-0.5)) * min(arg1, arg2)
    
    return lr_lambda


# 创建Adam优化器
optimizer = Adam(transformer.parameters(), lr=LR, betas=(0.9, 0.98), eps=1e-9)

# 创建学习率调度器
lr_lambda = get_lr_scheduler(d_model, warmup_steps=WARMUP_STEPS)
scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)






'''
这个函数计算 忽略 padding 位置 的交叉熵损失
因为 pad 部分不是真实内容，模型不该为预测错它们而受罚。
'''
def masked_loss(pred, label):
    """
    计算带掩码的交叉熵损失
    
    参数:
        pred: 预测值 (batch, seq_len, vocab_size)
        label: 标签 (batch, seq_len)
    返回:
        平均损失值
    """
    # 创建掩码，忽略padding位置（label为pad_id的位置）
    mask = (label != pad_id).float()
    
    # 计算交叉熵损失（需要调整维度顺序）
    # CrossEntropyLoss期望的输入形状是 (N, C, ...) 其中C是类别数
    loss_fn = nn.CrossEntropyLoss(reduction='none')
    
    # 调整pred的形状为 (batch * seq_len, vocab_size)
    # 调整label的形状为 (batch * seq_len)
    batch_size, seq_len, vocab_size = pred.shape
    pred_flat = pred.view(-1, vocab_size)
    label_flat = label.view(-1)
    
    loss = loss_fn(pred_flat, label_flat)
    loss = loss.view(batch_size, seq_len)
    
    # 应用掩码
    loss = loss * mask
    
    # 返回平均损失
    return loss.sum() / mask.sum()


def masked_accuracy(pred, label):
    """
    计算带掩码的准确率
    
    参数:
        pred: 预测值 (batch, seq_len, vocab_size)
        label: 标签 (batch, seq_len)
    返回:
        准确率
    """
    # 获取预测的token ID
    pred_ids = pred.argmax(dim=-1)
    
    # 创建掩码
    mask = (label != pad_id)
    
    # 计算匹配数
    correct = (pred_ids == label) & mask
    
    return correct.float().sum() / mask.float().sum()







# 训练历史记录
history = {
    'train_loss': [],
    'train_acc': [],
    'val_loss': [],
    'val_acc': []
}

print("开始训练...")
print("=" * 60)

# 记录训练总开始时间
total_start_time = time.time()

for epoch in range(EPOCHS):
    start_time = time.time()

    # ---------------- 训练阶段 ----------------
    transformer.train()
    train_loss = 0
    train_acc = 0
    num_batches = 0

    for batch_idx, ((src, tgt), labels) in enumerate(train_batches):
        # 将数据移动到设备
        src = src.to(device)
        tgt = tgt.to(device)
        labels = labels.to(device)

        # 梯度清零
        optimizer.zero_grad()

        # 前向传播（传入 padding mask，让注意力忽略 [PAD] 位置）
        src_padding_mask = (src == pad_id)
        tgt_padding_mask = (tgt == pad_id)
        logits = transformer(src, tgt,
                             src_padding_mask=src_padding_mask,
                             tgt_padding_mask=tgt_padding_mask)

        # 计算带掩码的交叉熵损失（忽略 padding 位置，即 label 为 0 的位置）
        loss = masked_loss(logits, labels)

        # 反向传播
        loss.backward()

        # 梯度裁剪（防止梯度爆炸）
        torch.nn.utils.clip_grad_norm_(transformer.parameters(), max_norm=1.0)

        # 更新参数与学习率
        optimizer.step()
        scheduler.step()

        # 计算带掩码的准确率（仅在真实 token 位置上统计）
        acc = masked_accuracy(logits, labels)

        loss = loss.item()
        acc = acc.item()

        train_loss += loss
        train_acc += acc
        num_batches += 1

        # 每50个批次打印进度
        if (batch_idx + 1) % 50 == 0:
            print(f"  Batch {batch_idx + 1}/{len(train_batches)}, "
                  f"Loss: {loss:.4f}, Acc: {acc:.4f}")

    # 计算训练平均值
    train_loss /= num_batches
    train_acc /= num_batches

    # ---------------- 验证阶段 ----------------
    transformer.eval()
    val_loss = 0
    val_acc = 0
    val_num_batches = 0

    with torch.inference_mode():
        for (src, tgt), labels in val_batches:
            # 将数据移动到设备
            src = src.to(device)
            tgt = tgt.to(device)
            labels = labels.to(device)

            # 前向传播（传入 padding mask，让注意力忽略 [PAD] 位置）
            src_padding_mask = (src == pad_id)
            tgt_padding_mask = (tgt == pad_id)
            logits = transformer(src, tgt,
                                 src_padding_mask=src_padding_mask,
                                 tgt_padding_mask=tgt_padding_mask)

            # 计算带掩码的交叉熵损失
            loss = masked_loss(logits, labels)

            # 计算带掩码的准确率
            acc = masked_accuracy(logits, labels)

            val_loss += loss.item()
            val_acc += acc.item()
            val_num_batches += 1

    # 计算验证平均值
    val_loss /= val_num_batches
    val_acc /= val_num_batches

    # 记录历史
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)

    # 打印epoch结果
    elapsed = time.time() - start_time
    print(f"Epoch {epoch + 1}/{EPOCHS} - {elapsed:.1f}s - "
          f"loss: {train_loss:.4f} - accuracy: {train_acc:.4f} - "
          f"val_loss: {val_loss:.4f} - val_accuracy: {val_acc:.4f}")

print("=" * 60)
# 计算总训练时间
total_elapsed = time.time() - total_start_time
print(f"训练完成！总耗时: {total_elapsed:.1f}s")









class Translator:
    """PyTorch版本的翻译器类"""
    def __init__(self, tokenizer_de, tokenizer_en, transformer, device):
        self.tokenizer_de = tokenizer_de
        self.tokenizer_en = tokenizer_en
        self.transformer = transformer
        self.device = device
    
    def __call__(self, sentence, max_length=MAX_TOKENS):
        """
        翻译一个句子
        
        参数:
            sentence: 德语句子（字符串）
            max_length: 最大生成长度
        返回:
            text: 翻译后的文本
            tokens: token列表
            attention_weights: 注意力权重
        """
        self.transformer.eval()
        
        # 获取[START]和[END]标记的ID
        start_id = self.tokenizer_en.token_to_id('[START]')
        end_id = self.tokenizer_en.token_to_id('[END]')

        # 对输入句子进行分词（首尾添加 [START]/[END]，与训练数据格式一致）
        encoder_ids = ([self.tokenizer_de.token_to_id('[START]')]
                       + self.tokenizer_de.encode(sentence).ids
                       + [self.tokenizer_de.token_to_id('[END]')])
        encoder_input = torch.tensor([encoder_ids], dtype=torch.long, device=self.device)
        
        # 初始化解码器输入为[START]标记
        decoder_input = torch.tensor([[start_id]], dtype=torch.long, device=self.device)
        
        # 自回归生成
        with torch.inference_mode():
            for _ in range(max_length):
                # 前向传播
                predictions = self.transformer(encoder_input, decoder_input)
                
                # 获取最后一个位置的预测
                predictions = predictions[:, -1:, :]  # (batch, 1, vocab_size)
                
                # 获取最可能的token
                predicted_id = predictions.argmax(dim=-1)  # (batch, 1)
                
                # 将预测的token添加到解码器输入
                decoder_input = torch.cat([decoder_input, predicted_id], dim=1)
                
                # 如果预测到[END]标记，停止生成
                if predicted_id.item() == end_id:
                    break
            
            # 重新计算以获取注意力权重
            _ = self.transformer(encoder_input, decoder_input[:, :-1])
            attention_weights = self.transformer.decoder.last_attn_scores
        
        # 将输出转换为token列表（含[START]标记）
        output_ids = decoder_input[0].cpu().tolist()
        
        # 解码为文本（跳过特殊 token）
        text = self.tokenizer_en.decode(output_ids, skip_special_tokens=True)
        
        # 获取token字符串（保留特殊 token，供注意力可视化对齐）
        tokens = [self.tokenizer_en.id_to_token(i) for i in output_ids]
        
        return text, tokens, attention_weights



# 创建翻译器实例
translator = Translator(tokenizer_de, tokenizer_en, transformer, device)




# 德语示例句子
sentence = 'Ich werde Ihnen schnell einige Geschichten über magische Dinge erzählen, die passiert sind.'
ground_truth = "I will quickly tell you some stories about magical things that have happened."


translated_text, translated_tokens, attention_weights = translator(sentence)
print(f'{"输入:":15s}: {sentence}')
print(f'{"预测:":15s}: {translated_text}')
print(f'{"真实值:":15s}: {ground_truth}')




# 绘制训练历史
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history['train_loss'], label='Train Loss')
plt.plot(history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Training and Validation Loss')

plt.subplot(1, 2, 2)
plt.plot(history['train_acc'], label='Train Accuracy')
plt.plot(history['val_acc'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Training and Validation Accuracy')

plt.tight_layout()
plt.show()