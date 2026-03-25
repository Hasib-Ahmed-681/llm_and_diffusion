# 📘 অধ্যায় ৪: টোকেনাইজেশন (Tokenization)

## 🎯 টোকেনাইজেশন কী?

**টোকেনাইজেশন** হলো টেক্সটকে ছোট ছোট অংশে (টোকেন) ভাগ করার প্রক্রিয়া যাতে মডেল প্রসেস করতে পারে।

```
"Hello, how are you?" 
    ↓ টোকেনাইজেশন
["Hello", ",", " how", " are", " you", "?"]
    ↓ Token IDs
[15496, 11, 703, 389, 345, 30]
```

---

## 🔤 টোকেনাইজেশনের ধরন

### ১. Word-level
```
"I love programming" → ["I", "love", "programming"]

সমস্যা: 
- বিশাল vocabulary
- Unknown words (OOV)
```

### ২. Character-level
```
"Hello" → ["H", "e", "l", "l", "o"]

সমস্যা:
- খুব লম্বা সিকোয়েন্স
- কম semantic meaning
```

### ৩. Subword-level ⭐ (সবচেয়ে জনপ্রিয়)
```
"unhappiness" → ["un", "happiness"] বা ["un", "happ", "iness"]

সুবিধা:
- সীমিত vocabulary
- Unknown words হ্যান্ডেল করে
- ভালো balance
```

---

## 📚 জনপ্রিয় টোকেনাইজার

### ১. BPE (Byte Pair Encoding)

**ব্যবহার**: GPT-2, GPT-3, GPT-4

**প্রক্রিয়া**:
```
১. প্রতিটি character আলাদা token
২. সবচেয়ে বেশি ঘটা pair মার্জ করো
৩. Vocabulary size পূর্ণ না হওয়া পর্যন্ত পুনরাবৃত্তি

উদাহরণ:
"low lower lowest" 
→ {'l','o','w',' ','e','r','s','t'}
→ 'lo' মার্জ (সবচেয়ে বেশি)
→ 'low' মার্জ
→ ...
```

### ২. WordPiece

**ব্যবহার**: BERT, DistilBERT

**বৈশিষ্ট্য**:
- BPE এর মতো কিন্তু likelihood-based
- Unknown words "##" prefix দিয়ে split

```
"unhappiness" → ["un", "##happiness"]
"playing" → ["play", "##ing"]
```

### ৩. SentencePiece

**ব্যবহার**: LLaMA, T5, mT5

**বৈশিষ্ট্য**:
- Language-agnostic (কোনো preprocessing নেই)
- Whitespace কে character হিসেবে দেখে (▁)

```
"Hello World" → ["▁Hello", "▁World"]
```

### ৪. Tiktoken (OpenAI)

**ব্যবহার**: GPT-3.5, GPT-4

```python
import tiktoken

enc = tiktoken.encoding_for_model("gpt-4")
tokens = enc.encode("Hello, world!")
print(tokens)  # [9906, 11, 1917, 0]
print(enc.decode(tokens))  # "Hello, world!"
```

---

## 🐍 Hugging Face Tokenizers

### বেসিক ব্যবহার:

```python
from transformers import AutoTokenizer

# টোকেনাইজার লোড
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# টোকেনাইজ
text = "Hello, how are you?"
tokens = tokenizer.tokenize(text)
print(tokens)  # ['Hello', ',', ' how', ' are', ' you', '?']

# Encode (text → IDs)
ids = tokenizer.encode(text)
print(ids)  # [15496, 11, 703, 389, 345, 30]

# Decode (IDs → text)
decoded = tokenizer.decode(ids)
print(decoded)  # "Hello, how are you?"

# Full encoding with attention mask
encoded = tokenizer(text, return_tensors="pt")
print(encoded)
# {
#   'input_ids': tensor([[15496, 11, 703, 389, 345, 30]]),
#   'attention_mask': tensor([[1, 1, 1, 1, 1, 1]])
# }
```

### Batch Tokenization:

```python
texts = [
    "Hello, world!",
    "How are you doing today?",
    "Fine, thanks!"
]

# Padding ও truncation সহ
encoded = tokenizer(
    texts,
    padding=True,          # সমান length করো
    truncation=True,       # লম্বা হলে কাটো
    max_length=20,         # সর্বোচ্চ length
    return_tensors="pt"    # PyTorch tensor
)

print(encoded['input_ids'].shape)  # [3, 20]
```

---

## 🔧 Custom Tokenizer তৈরি

### BPE Tokenizer from Scratch:

```python
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

# Tokenizer তৈরি
tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
tokenizer.pre_tokenizer = Whitespace()

# Trainer
trainer = BpeTrainer(
    vocab_size=30000,
    special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"]
)

# ট্রেইন
files = ["data/corpus.txt"]
tokenizer.train(files, trainer)

# সেভ
tokenizer.save("my_tokenizer.json")

# লোড ও ব্যবহার
from tokenizers import Tokenizer
tokenizer = Tokenizer.from_file("my_tokenizer.json")
output = tokenizer.encode("Hello, world!")
```

---

## 📊 Special Tokens

### সাধারণ Special Tokens:

| Token | ব্যবহার | উদাহরণ |
|-------|---------|--------|
| [PAD] | Padding | Batch এ সমান length |
| [UNK] | Unknown | Vocabulary তে নেই |
| [CLS] | Classification | BERT এ বাক্যের শুরু |
| [SEP] | Separator | বাক্য আলাদা করা |
| [MASK] | Masking | MLM training |
| [BOS] | Begin of Sequence | জেনারেশন শুরু |
| [EOS] | End of Sequence | জেনারেশন শেষ |

### Chat Template (Instruction Models):

```python
# LLaMA 2 Chat format
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello!"},
    {"role": "assistant", "content": "Hi there!"}
]

# Apply chat template
formatted = tokenizer.apply_chat_template(messages, tokenize=False)
print(formatted)
# <s>[INST] <<SYS>>
# You are a helpful assistant.
# <</SYS>>
#
# Hello! [/INST] Hi there! </s>
```

---

## 📈 Vocabulary Size তুলনা

| মডেল | Vocab Size | টোকেনাইজার |
|------|-----------|------------|
| GPT-2 | 50,257 | BPE |
| GPT-4 | 100,000+ | Tiktoken |
| BERT | 30,522 | WordPiece |
| LLaMA | 32,000 | SentencePiece |
| LLaMA 3 | 128,000 | BPE |

---

## 🌍 Multilingual Tokenization

### সমস্যা:
ইংরেজি-কেন্দ্রিক tokenizer বাংলায় বেশি token তৈরি করে।

```python
# GPT-2 tokenizer (English-centric)
text_en = "Hello, how are you?"
text_bn = "হ্যালো, কেমন আছেন?"

print(len(tokenizer.encode(text_en)))  # ~6 tokens
print(len(tokenizer.encode(text_bn)))  # ~20+ tokens (প্রতি character আলাদা)
```

### সমাধান:
- Multilingual tokenizers (mT5, mBERT)
- Language-specific tokenizers
- Larger vocabulary

```python
# mT5 tokenizer (multilingual)
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("google/mt5-base")
# বাংলায় ভালো কাজ করবে
```

---

## 🔢 Token Count ও Cost

### OpenAI Pricing Example:

```python
import tiktoken

def count_tokens(text, model="gpt-4"):
    enc = tiktoken.encoding_for_model(model)
    return len(enc.encode(text))

text = """
এটি একটি দীর্ঘ বাংলা প্যারাগ্রাফ।
আমরা দেখব এতে কতগুলো টোকেন আছে।
"""

tokens = count_tokens(text)
print(f"Tokens: {tokens}")

# Cost calculation (hypothetical)
cost_per_1k_tokens = 0.03  # $
cost = (tokens / 1000) * cost_per_1k_tokens
print(f"Estimated cost: ${cost:.4f}")
```

### Context Length:

```
Model          Max Tokens
----------------------------
GPT-3.5        4,096 / 16,384
GPT-4          8,192 / 128,000
Claude 3       200,000
LLaMA 2        4,096
LLaMA 3        8,192+
```

---

## 🎯 Best Practices

### ১. সঠিক Tokenizer ব্যবহার:
```python
# মডেলের সাথে matching tokenizer
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")
# ভুল tokenizer দিলে output এলোমেলো হবে
```

### ২. Padding Side:
```python
# Decoder models (GPT, LLaMA) → left padding
tokenizer.padding_side = "left"

# Encoder models (BERT) → right padding
tokenizer.padding_side = "right"
```

### ৩. Truncation Strategy:
```python
encoded = tokenizer(
    text,
    truncation=True,
    max_length=512,
    truncation_side="left"  # শুরু থেকে কাটো
)
```

---

## 📝 সারসংক্ষেপ

| বিষয় | বিবরণ |
|-------|-------|
| টোকেন | টেক্সটের ক্ষুদ্রতম প্রসেসিং ইউনিট |
| BPE | সবচেয়ে জনপ্রিয় subword method |
| Vocab Size | 30K-100K+ (মডেল অনুযায়ী) |
| Special Tokens | [PAD], [UNK], [BOS], [EOS] |
| Context Length | 4K-200K tokens |

---

## ➡️ পরবর্তী অধ্যায়
[Pretraining](../05-pretraining/README.md)

## ⬅️ আগের অধ্যায়
[Attention Mechanism](../03-attention-mechanism/README.md)
