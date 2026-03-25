# 📘 অধ্যায় ৩: Attention Mechanism

## 🎯 Attention কী?

**Attention** হলো একটি মেকানিজম যা মডেলকে ইনপুটের **গুরুত্বপূর্ণ অংশে** ফোকাস করতে দেয়।

### সহজ উদাহরণ:
```
বাক্য: "The cat sat on the mat because it was tired"

"it" কার প্রতি নির্দেশ করছে?
→ Attention "cat" এর দিকে বেশি ফোকাস করবে
```

---

## 🔑 Query, Key, Value (Q, K, V)

### মূল ধারণা:

কল্পনা করুন একটি **লাইব্রেরি সার্চ সিস্টেম**:

```
Query (Q)  = আপনি যা খুঁজছেন (search term)
Key (K)    = বইয়ের টাইটেল/ট্যাগ (index)
Value (V)  = বইয়ের বিষয়বস্তু (content)

প্রক্রিয়া:
1. Query দিয়ে সব Key এর সাথে মেলান
2. Match score (similarity) বের করুন
3. Score অনুযায়ী Value গুলো weighted sum করুন
```

### গাণিতিক সূত্র:

```
Attention(Q, K, V) = softmax(QK^T / √d_k) × V
```

যেখানে:
- **Q**: Query matrix [seq_len, d_k]
- **K**: Key matrix [seq_len, d_k]
- **V**: Value matrix [seq_len, d_v]
- **√d_k**: Scaling factor (gradient stability)

---

## 📐 Scaled Dot-Product Attention

### ধাপে ধাপে:

```
Step 1: Score = Q × K^T           [seq, seq]
Step 2: Scaled = Score / √d_k     [seq, seq]
Step 3: Weights = Softmax(Scaled) [seq, seq]
Step 4: Output = Weights × V      [seq, d_v]
```

### ভিজুয়ালাইজেশন:

```
      K^T
    ┌─────────┐
    │ k1 k2 k3│
Q   │         │
┌─┐ │         │   Attention Scores
│q1│ × ────────► ┌─────────┐
│q2│            │ .8 .1 .1│   Softmax    ┌─────────┐
│q3│            │ .2 .6 .2│  ──────────► │ weights │
└─┘             │ .1 .2 .7│              └────┬────┘
                └─────────┘                   │
                                              ▼
                                    V × weights = Output
```

### কোড:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def scaled_dot_product_attention(query, key, value, mask=None):
    """
    Scaled Dot-Product Attention
    
    Args:
        query: [batch, seq_len, d_k]
        key:   [batch, seq_len, d_k]
        value: [batch, seq_len, d_v]
        mask:  Optional attention mask
    """
    d_k = query.size(-1)
    
    # Step 1 & 2: Compute scaled scores
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    # scores: [batch, seq_len, seq_len]
    
    # Apply mask (if any)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    
    # Step 3: Softmax
    attention_weights = F.softmax(scores, dim=-1)
    
    # Step 4: Weighted sum of values
    output = torch.matmul(attention_weights, value)
    
    return output, attention_weights
```

---

## 🎭 Multi-Head Attention

### কেন Multi-Head?
একটি head বিভিন্ন বিষয়ে ফোকাস করতে পারে:
- Head 1: Syntactic relations
- Head 2: Semantic relations
- Head 3: Positional patterns
- ...

### সূত্র:

```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) × W_O

যেখানে:
head_i = Attention(Q × W_Q_i, K × W_K_i, V × W_V_i)
```

### কোড:

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        # Linear projections
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        
        # Linear projections & reshape to [batch, n_heads, seq_len, d_k]
        Q = self.W_q(query).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        
        # Attention
        attn_output, attn_weights = scaled_dot_product_attention(Q, K, V, mask)
        
        # Concatenate heads
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        # Final linear projection
        output = self.W_o(attn_output)
        
        return output, attn_weights
```

---

## 🎯 Attention এর প্রকারভেদ

### ১. Self-Attention
```
Query = Key = Value = same input

"The cat sat on the mat"
প্রতিটি শব্দ অন্য সব শব্দের সাথে attend করে
```

### ২. Cross-Attention
```
Query = Decoder output
Key = Value = Encoder output

Encoder থেকে তথ্য Decoder এ পাঠায়
```

### ৩. Causal (Masked) Attention
```
ভবিষ্যতের টোকেন দেখতে পারবে না

"I am a [MASK]"
[MASK] শুধু "I", "am", "a" দেখতে পারবে
```

### Causal Mask তৈরি:

```python
def create_causal_mask(seq_len):
    """
    Lower triangular mask
    
    [[1, 0, 0, 0],
     [1, 1, 0, 0],
     [1, 1, 1, 0],
     [1, 1, 1, 1]]
    """
    mask = torch.tril(torch.ones(seq_len, seq_len))
    return mask

# ব্যবহার
mask = create_causal_mask(10)
# Position i শুধু position 0 to i দেখতে পারে
```

---

## ⚡ Flash Attention

### সমস্যা:
Standard attention: O(n²) memory (score matrix)

### সমাধান:
**Flash Attention** - memory-efficient algorithm

```python
# PyTorch 2.0+ এ built-in
from torch.nn.functional import scaled_dot_product_attention

# Flash Attention automatically ব্যবহার হবে
output = scaled_dot_product_attention(
    query, key, value,
    attn_mask=mask,
    dropout_p=0.1,
    is_causal=True  # Causal mask
)
```

### সুবিধা:
- 2-4x কম মেমরি
- 2-3x দ্রুত
- লম্বা সিকোয়েন্স হ্যান্ডেল করতে পারে

---

## 📊 Attention Visualization

```python
import matplotlib.pyplot as plt
import seaborn as sns

def visualize_attention(attention_weights, tokens):
    """
    Attention weights হিটম্যাপ
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        attention_weights.detach().numpy(),
        xticklabels=tokens,
        yticklabels=tokens,
        cmap='Blues',
        annot=True,
        fmt='.2f'
    )
    plt.xlabel('Key Tokens')
    plt.ylabel('Query Tokens')
    plt.title('Attention Weights')
    plt.savefig('attention_heatmap.png')
    plt.show()

# উদাহরণ
tokens = ["The", "cat", "sat", "on", "mat"]
attention = torch.rand(5, 5)  # [seq, seq]
attention = F.softmax(attention, dim=-1)
visualize_attention(attention, tokens)
```

### Attention Pattern উদাহরণ:

```
"The cat chased the mouse because it was hungry"

"it" এর attention:
┌────────────────────────────────────┐
│ The   cat  chased the mouse because it  was hungry │
│ 0.05  0.35  0.10  0.05  0.25   0.05  0.02 0.08 0.05│
└────────────────────────────────────┘
        ↑                    ↑
    "cat" (0.35)       "mouse" (0.25)
    
মডেল বুঝেছে "it" সম্ভবত "cat" এর প্রতি নির্দেশ করছে
```

---

## 🔄 Grouped Query Attention (GQA)

### LLaMA-2 এ ব্যবহৃত:

```
Standard MHA:  n_heads queries, n_heads keys, n_heads values
GQA:          n_heads queries, n_kv_heads keys, n_kv_heads values

যেখানে n_kv_heads < n_heads
```

### সুবিধা:
- কম মেমরি (KV cache ছোট)
- প্রায় একই পারফরম্যান্স

```python
class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads  # repeat factor
        
        self.d_k = d_model // n_heads
        
        self.W_q = nn.Linear(d_model, n_heads * self.d_k)
        self.W_k = nn.Linear(d_model, n_kv_heads * self.d_k)
        self.W_v = nn.Linear(d_model, n_kv_heads * self.d_k)
        self.W_o = nn.Linear(n_heads * self.d_k, d_model)
    
    def forward(self, x):
        batch, seq_len, _ = x.shape
        
        Q = self.W_q(x).view(batch, seq_len, self.n_heads, self.d_k)
        K = self.W_k(x).view(batch, seq_len, self.n_kv_heads, self.d_k)
        V = self.W_v(x).view(batch, seq_len, self.n_kv_heads, self.d_k)
        
        # Repeat K and V for each group
        K = K.repeat_interleave(self.n_rep, dim=2)
        V = V.repeat_interleave(self.n_rep, dim=2)
        
        # ... rest of attention
```

---

## 📝 সারসংক্ষেপ

| Attention Type | ব্যবহার | বৈশিষ্ট্য |
|----------------|---------|----------|
| Self-Attention | Encoder/Decoder | সব position দেখে |
| Causal | Decoder (GPT) | শুধু past দেখে |
| Cross | Enc-Dec | দুই source মেলায় |
| Multi-Head | সব জায়গায় | বিভিন্ন pattern শেখে |
| GQA | LLaMA-2 | মেমরি efficient |
| Flash | সব জায়গায় | দ্রুত ও efficient |

---

## ➡️ পরবর্তী অধ্যায়
[টোকেনাইজেশন (Tokenization)](../04-tokenization/README.md)

## ⬅️ আগের অধ্যায়
[Transformer বেসিক্স](../02-transformer-basics/README.md)
