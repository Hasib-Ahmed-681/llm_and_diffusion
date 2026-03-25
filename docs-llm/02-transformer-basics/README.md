# 📘 অধ্যায় ২: Transformer বেসিক্স

## 🎯 Transformer কী?

**Transformer** হলো একটি নিউরাল নেটওয়ার্ক আর্কিটেকচার যা ২০১৭ সালে Google এর "Attention Is All You Need" পেপারে প্রথম প্রস্তাবিত হয়। এটি আধুনিক সব LLM এর ভিত্তি।

### কেন Transformer বিপ্লবী?

| আগের পদ্ধতি (RNN/LSTM) | Transformer |
|------------------------|-------------|
| Sequential প্রসেসিং | Parallel প্রসেসিং |
| Long-range dependency সমস্যা | Attention দিয়ে সমাধান |
| ধীর ট্রেনিং | দ্রুত ট্রেনিং |
| Limited context | বড় context |

---

## 🏗️ Transformer আর্কিটেকচার

### সম্পূর্ণ চিত্র:

```
┌─────────────────────────────────────────────────────────┐
│                     TRANSFORMER                         │
│                                                         │
│   ┌─────────────┐              ┌─────────────┐         │
│   │   ENCODER   │              │   DECODER   │         │
│   │             │              │             │         │
│   │ ┌─────────┐ │              │ ┌─────────┐ │         │
│   │ │  Self   │ │              │ │ Masked  │ │         │
│   │ │Attention│ │              │ │  Self   │ │         │
│   │ └────┬────┘ │              │ │Attention│ │         │
│   │      │      │              │ └────┬────┘ │         │
│   │ ┌────▼────┐ │              │      │      │         │
│   │ │   FFN   │ │    Cross     │ ┌────▼────┐ │         │
│   │ └────┬────┘ │◄────────────►│ │ Cross   │ │         │
│   │      │      │   Attention  │ │Attention│ │         │
│   │   × N      │              │ └────┬────┘ │         │
│   └─────┬───────┘              │      │      │         │
│         │                      │ ┌────▼────┐ │         │
│         │                      │ │   FFN   │ │         │
│         │                      │ └────┬────┘ │         │
│         │                      │      │      │         │
│         │                      │   × N      │         │
│         │                      └─────┬───────┘         │
│         │                            │                  │
│   ┌─────▼─────┐              ┌───────▼───────┐         │
│   │  Input    │              │    Output     │         │
│   │ Embedding │              │   (Softmax)   │         │
│   └───────────┘              └───────────────┘         │
└─────────────────────────────────────────────────────────┘
```

---

## 📥 Encoder

### কাজ:
ইনপুট সিকোয়েন্সকে **অর্থবহ representation** এ রূপান্তর করে।

### গঠন (প্রতি লেয়ার):
```
1. Multi-Head Self-Attention
2. Add & Norm (Residual Connection + LayerNorm)
3. Feed-Forward Network (FFN)
4. Add & Norm
```

### কোড:

```python
import torch
import torch.nn as nn

class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        
        # Multi-Head Attention
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        
        # Feed-Forward Network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        
        # Layer Normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        # Self-Attention + Residual
        attn_out, _ = self.self_attn(x, x, x, attn_mask=mask)
        x = self.norm1(x + self.dropout(attn_out))
        
        # FFN + Residual
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        
        return x
```

---

## 📤 Decoder

### কাজ:
Encoder এর output ও আগের generated tokens ব্যবহার করে পরবর্তী token জেনারেট করে।

### গঠন (প্রতি লেয়ার):
```
1. Masked Multi-Head Self-Attention (Causal)
2. Add & Norm
3. Multi-Head Cross-Attention (Encoder-Decoder)
4. Add & Norm
5. Feed-Forward Network
6. Add & Norm
```

### কোড:

```python
class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        
        # Masked Self-Attention
        self.masked_self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        
        # Cross-Attention
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        
        # Layer Norms
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, encoder_out, src_mask=None, tgt_mask=None):
        # Masked Self-Attention
        attn_out, _ = self.masked_self_attn(x, x, x, attn_mask=tgt_mask)
        x = self.norm1(x + self.dropout(attn_out))
        
        # Cross-Attention
        cross_out, _ = self.cross_attn(x, encoder_out, encoder_out, attn_mask=src_mask)
        x = self.norm2(x + self.dropout(cross_out))
        
        # FFN
        ffn_out = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_out))
        
        return x
```

---

## 📍 Positional Encoding

### কেন দরকার?
Transformer এ কোনো inherent order নেই। Attention সব position সমানভাবে দেখে।

### Sinusoidal Positional Encoding:

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

### কোড:

```python
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        
        # Positional Encoding তৈরি
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                            (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        # x: [batch, seq_len, d_model]
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)
```

### RoPE (Rotary Position Embedding):
আধুনিক মডেলে (LLaMA, Mistral) ব্যবহৃত:

```python
def rotary_embedding(x, seq_len):
    """
    RoPE: Rotation দিয়ে position encode করে
    সুবিধা: Extrapolation ভালো, relative position বোঝে
    """
    d = x.shape[-1]
    theta = 10000 ** (-2 * torch.arange(d // 2) / d)
    pos = torch.arange(seq_len)
    freqs = torch.outer(pos, theta)
    
    # Complex rotation
    cos_freqs = torch.cos(freqs)
    sin_freqs = torch.sin(freqs)
    
    x_real = x[..., :d//2]
    x_imag = x[..., d//2:]
    
    rotated_real = x_real * cos_freqs - x_imag * sin_freqs
    rotated_imag = x_real * sin_freqs + x_imag * cos_freqs
    
    return torch.cat([rotated_real, rotated_imag], dim=-1)
```

---

## 🔗 Feed-Forward Network (FFN)

### গঠন:
```
FFN(x) = max(0, xW₁ + b₁)W₂ + b₂
       = ReLU(Linear) → Linear
```

### আধুনিক ভার্সন (SwiGLU):
```python
class SwiGLU(nn.Module):
    """LLaMA তে ব্যবহৃত"""
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
    
    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
```

---

## 📊 Transformer হাইপারপ্যারামিটার

### সাধারণ মান:

| প্যারামিটার | BERT-base | GPT-2 | LLaMA-7B |
|-------------|-----------|-------|----------|
| d_model | 768 | 768 | 4096 |
| n_heads | 12 | 12 | 32 |
| n_layers | 12 | 12 | 32 |
| d_ff | 3072 | 3072 | 11008 |
| vocab_size | 30522 | 50257 | 32000 |
| max_seq_len | 512 | 1024 | 4096 |

---

## 🔄 Layer Normalization

### Pre-Norm vs Post-Norm:

```python
# Post-Norm (Original Transformer)
x = x + Attention(x)
x = LayerNorm(x)

# Pre-Norm (GPT-2, LLaMA) - বেশি স্থিতিশীল
x = x + Attention(LayerNorm(x))
```

### RMSNorm (LLaMA):
```python
class RMSNorm(nn.Module):
    """Faster than LayerNorm"""
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x):
        norm = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x / norm * self.weight
```

---

## 🏗️ সম্পূর্ণ Transformer মডেল

```python
class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, d_ff, max_len, dropout=0.1):
        super().__init__()
        
        # Embeddings
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len, dropout)
        
        # Encoder Layers
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        
        # Decoder Layers
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        
        # Output
        self.fc_out = nn.Linear(d_model, vocab_size)
        
    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        # Encoder
        src_emb = self.pos_enc(self.token_emb(src))
        enc_out = src_emb
        for layer in self.encoder_layers:
            enc_out = layer(enc_out, src_mask)
        
        # Decoder
        tgt_emb = self.pos_enc(self.token_emb(tgt))
        dec_out = tgt_emb
        for layer in self.decoder_layers:
            dec_out = layer(dec_out, enc_out, src_mask, tgt_mask)
        
        return self.fc_out(dec_out)
```

---

## 📝 সারসংক্ষেপ

| কম্পোনেন্ট | কাজ |
|------------|-----|
| Embedding | টোকেন → ভেক্টর |
| Positional Encoding | পজিশন তথ্য যোগ |
| Self-Attention | কনটেক্সট বোঝা |
| FFN | Non-linear transformation |
| Layer Norm | স্থিতিশীলতা |
| Residual | গ্র্যাডিয়েন্ট ফ্লো |

---

## ➡️ পরবর্তী অধ্যায়
[Attention Mechanism](../03-attention-mechanism/README.md)

## ⬅️ আগের অধ্যায়
[ভূমিকা (Introduction)](../01-introduction/README.md)
