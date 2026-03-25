# 📘 অধ্যায় ৫: Pretraining

## 🎯 Pretraining কী?

**Pretraining** হলো বিশাল পরিমাণ টেক্সট ডেটায় মডেলকে সাধারণ ভাষা বোঝা শেখানোর প্রক্রিয়া।

```
Raw Text (TB/PB) → [Pretraining] → Foundation Model
```

### উদাহরণ:
```
ইনপুট: "The cat sat on the ___"
টার্গেট: "mat"

মডেল শিখে:
- ব্যাকরণ
- শব্দভাণ্ডার
- বিশ্ব জ্ঞান
- যুক্তি
```

---

## 📚 Pretraining Objectives

### ১. Causal Language Modeling (CLM) - GPT Style

**Next token prediction:**

```
ইনপুট:  "The cat sat on"
টার্গেট: "the"

ইনপুট:  "The cat sat on the"
টার্গেট: "mat"
```

**Loss:**
```
L = -Σ log P(xᵢ | x₁, x₂, ..., xᵢ₋₁)
```

**ব্যবহার**: GPT, LLaMA, Mistral, Claude

### ২. Masked Language Modeling (MLM) - BERT Style

**র‍্যান্ডম mask করে predict:**

```
Original: "The cat sat on the mat"
Masked:   "The [MASK] sat on the [MASK]"
Predict:  "cat", "mat"
```

**Rules:**
- 15% tokens mask করো
- 80% → [MASK]
- 10% → random token
- 10% → unchanged

**ব্যবহার**: BERT, RoBERTa, DeBERTa

### ৩. Prefix Language Modeling (PrefixLM) - T5 Style

**Span corruption:**

```
Original: "The quick brown fox jumps over the lazy dog"
Input:    "The <X> fox <Y> dog"
Target:   "<X> quick brown <Y> jumps over the lazy"
```

---

## 📊 Pretraining Data

### ডেটাসেট উদাহরণ:

| ডেটাসেট | সাইজ | বিষয়বস্তু |
|---------|------|----------|
| Common Crawl | 410B tokens | Web pages |
| Wikipedia | 6B tokens | Encyclopedia |
| Books | 10B+ tokens | বই |
| GitHub | 100B+ tokens | কোড |
| ArXiv | 5B+ tokens | গবেষণাপত্র |
| Reddit | 50B+ tokens | আলোচনা |

### LLaMA Training Data:

```
Common Crawl   67%    (বেশিরভাগ web)
C4            15%    (Cleaned Common Crawl)
GitHub         4.5%  (কোড)
Wikipedia      4.5%  (তথ্যমূলক)
Books          4.5%  (বই)
ArXiv          2.5%  (বৈজ্ঞানিক)
StackExchange  2%    (Q&A)
```

### Data Quality গুরুত্বপূর্ণ!

```
Raw Data → [Filtering] → [Deduplication] → [Quality Filter] → Clean Data

Filtering:
- Language detection
- Toxicity removal
- PII removal
- Length filter

Deduplication:
- Exact match
- MinHash/SimHash
- Fuzzy matching
```

---

## 🔧 Training Setup

### হাইপারপ্যারামিটার:

```python
# LLaMA-7B তে ব্যবহৃত
config = {
    "model_size": "7B",
    "context_length": 4096,
    "batch_size": 4 * 1024 * 1024,  # 4M tokens
    "learning_rate": 3e-4,
    "min_lr": 3e-5,
    "warmup_steps": 2000,
    "total_steps": 1_000_000,
    "weight_decay": 0.1,
    "grad_clip": 1.0,
    "optimizer": "AdamW",
    "precision": "bf16"
}
```

### Learning Rate Schedule:

```python
def lr_schedule(step, warmup_steps, total_steps, max_lr, min_lr):
    if step < warmup_steps:
        # Linear warmup
        return max_lr * step / warmup_steps
    else:
        # Cosine decay
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))
```

---

## 🖥️ Distributed Training

### Data Parallelism:

```python
# PyTorch DDP
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

dist.init_process_group("nccl")
model = DDP(model, device_ids=[local_rank])
```

### Model Parallelism:

```
Pipeline Parallelism:
GPU 0: Layers 0-7
GPU 1: Layers 8-15
GPU 2: Layers 16-23
GPU 3: Layers 24-31

Tensor Parallelism:
প্রতিটি layer কে GPUs এ split করো
```

### Training Infrastructure:

```
LLaMA-7B:
- 82K GPU hours (A100-80GB)
- ~$150K compute cost

LLaMA-70B:
- 1.7M GPU hours
- ~$3M+ compute cost

GPT-4:
- Estimated $100M+ compute
```

---

## 🐍 Pretraining Code Example

### সিম্পল Causal LM Training:

```python
import torch
from torch.utils.data import DataLoader
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# মডেল ও টোকেনাইজার
model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# ডেটাসেট (সিম্পল example)
class TextDataset(torch.utils.data.Dataset):
    def __init__(self, texts, tokenizer, max_length=1024):
        self.tokenizer = tokenizer
        self.texts = texts
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze()
        }

# Training Loop
def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        
        # Labels = input_ids shifted by 1
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100  # ignore padding
        
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        loss = outputs.loss
        total_loss += loss.item()
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    
    return total_loss / len(dataloader)

# Training
device = "cuda"
model = model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

texts = ["Sample text 1...", "Sample text 2...", ...]  # আপনার ডেটা
dataset = TextDataset(texts, tokenizer)
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

for epoch in range(10):
    loss = train_epoch(model, dataloader, optimizer, device)
    print(f"Epoch {epoch}, Loss: {loss:.4f}")
```

---

## 📈 Scaling Laws

### Chinchilla Laws (DeepMind):

```
Optimal compute allocation:
- Model size ∝ Data size
- 20 tokens per parameter is optimal

Example:
7B model → 140B tokens
70B model → 1.4T tokens
```

### Loss Scaling:

```
L ≈ (C/N)^α + (C/D)^β + L₀

যেখানে:
C = Compute (FLOPs)
N = Parameters
D = Data tokens
α, β ≈ 0.1
```

---

## 🔍 Evaluation During Pretraining

### Metrics:

```python
# Perplexity
perplexity = torch.exp(loss)

# Downstream tasks
tasks = [
    "HellaSwag",      # Common sense
    "MMLU",           # Multi-task
    "ARC",            # Science
    "TruthfulQA",     # Truthfulness
    "WinoGrande",     # Coreference
]
```

### Monitoring:

```python
# Wandb/TensorBoard logging
wandb.log({
    "train_loss": loss,
    "perplexity": perplexity,
    "learning_rate": lr,
    "tokens_seen": tokens_processed,
    "gpu_memory": torch.cuda.memory_allocated(),
})
```

---

## ⚠️ Pretraining Challenges

### ১. Training Instability:

```
সমস্যা: Loss spike, NaN
সমাধান:
- Gradient clipping
- Lower learning rate
- bf16 precision
- Checkpoint থেকে restart
```

### ২. Data Quality:

```
সমস্যা: Garbage in, garbage out
সমাধান:
- Heavy filtering
- Quality classifiers
- Human review
```

### ৩. Compute Cost:

```
সমস্যা: অত্যন্ত ব্যয়বহুল
সমাধান:
- Efficient architectures
- Distillation
- Open source models ব্যবহার
```

---

## 📝 সারসংক্ষেপ

| বিষয় | বিবরণ |
|-------|-------|
| Objective | CLM (GPT) / MLM (BERT) |
| Data Size | TB থেকে PB |
| Training Time | সপ্তাহ থেকে মাস |
| Compute | হাজার GPU hours |
| Output | Foundation Model |

---

## ➡️ পরবর্তী অধ্যায়
[Fine-tuning](../06-fine-tuning/README.md)

## ⬅️ আগের অধ্যায়
[Tokenization](../04-tokenization/README.md)
