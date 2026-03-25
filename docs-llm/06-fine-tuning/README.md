# 📘 অধ্যায় ৬: Fine-tuning

## 🎯 Fine-tuning কী?

**Fine-tuning** হলো pretrained মডেলকে নির্দিষ্ট task বা domain এ customize করার প্রক্রিয়া।

```
Pretrained Model → [Fine-tuning] → Task-specific Model
```

### কেন Fine-tuning?
- Pretrained model সাধারণ জ্ঞান জানে
- Fine-tuning দিয়ে নির্দিষ্ট কাজে দক্ষ করা যায়
- কম ডেটা ও compute লাগে

---

## 📊 Fine-tuning এর প্রকারভেদ

### ১. Full Fine-tuning
সব parameters update করা হয়।

```python
# সব parameters trainable
for param in model.parameters():
    param.requires_grad = True
```

**সুবিধা**: সেরা performance
**অসুবিধা**: বেশি memory, catastrophic forgetting

### ২. Parameter-Efficient Fine-tuning (PEFT)
শুধু কিছু parameters update করা হয়।

**ধরন:**
- LoRA
- QLoRA
- Adapter
- Prefix Tuning
- Prompt Tuning

---

## 🔧 LoRA (Low-Rank Adaptation)

### মূল আইডিয়া:

```
Original: W (d × k)
LoRA: W + ΔW = W + BA

যেখানে:
B: (d × r) 
A: (r × k)
r << min(d, k)  # rank, সাধারণত 4-64
```

### কেন কাজ করে?
Weight updates low-rank subspace এ থাকে।

### কোড:

```python
import torch
import torch.nn as nn

class LoRALayer(nn.Module):
    def __init__(self, in_features, out_features, rank=4, alpha=1):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        
        # Original weight (frozen)
        self.weight = nn.Parameter(torch.randn(out_features, in_features), 
                                   requires_grad=False)
        
        # LoRA weights
        self.lora_A = nn.Parameter(torch.randn(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        
        # Initialize A with kaiming, B with zeros
        nn.init.kaiming_uniform_(self.lora_A)
        nn.init.zeros_(self.lora_B)
        
        self.scaling = alpha / rank
    
    def forward(self, x):
        # Original forward
        original = x @ self.weight.T
        
        # LoRA forward
        lora_output = (x @ self.lora_A.T @ self.lora_B.T) * self.scaling
        
        return original + lora_output


# Hugging Face PEFT দিয়ে LoRA
from peft import LoraConfig, get_peft_model

config = LoraConfig(
    r=16,                          # rank
    lora_alpha=32,                 # scaling factor
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, config)
model.print_trainable_parameters()
# trainable params: 4,194,304 || all params: 6,742,609,920 || trainable%: 0.06%
```

---

## 💾 QLoRA (Quantized LoRA)

### 4-bit Quantization + LoRA

```python
from transformers import BitsAndBytesConfig
from peft import prepare_model_for_kbit_training

# 4-bit quantization config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

# মডেল লোড
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    quantization_config=bnb_config,
    device_map="auto"
)

# LoRA এর জন্য প্রস্তুত
model = prepare_model_for_kbit_training(model)

# LoRA যোগ
model = get_peft_model(model, lora_config)
```

### Memory Comparison:

| Method | 7B Model VRAM |
|--------|--------------|
| Full FT | ~28 GB |
| LoRA | ~14 GB |
| QLoRA | ~6 GB |

---

## 📚 Supervised Fine-tuning (SFT)

### Instruction Following শেখানো:

```python
# ডেটা ফরম্যাট
dataset = [
    {
        "instruction": "Translate to Bengali",
        "input": "Hello, how are you?",
        "output": "হ্যালো, কেমন আছেন?"
    },
    {
        "instruction": "Summarize",
        "input": "Long article text...",
        "output": "Brief summary..."
    }
]

# Alpaca-style prompt
def format_prompt(sample):
    return f"""### Instruction:
{sample['instruction']}

### Input:
{sample['input']}

### Response:
{sample['output']}"""
```

### SFT Training:

```python
from trl import SFTTrainer
from transformers import TrainingArguments

# Training arguments
training_args = TrainingArguments(
    output_dir="./sft_model",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    warmup_steps=100,
    logging_steps=10,
    save_steps=500,
    fp16=True,
)

# SFT Trainer
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    args=training_args,
    tokenizer=tokenizer,
    peft_config=lora_config,
    formatting_func=format_prompt,
    max_seq_length=2048,
)

trainer.train()
```

---

## 🎯 Popular SFT Datasets

| ডেটাসেট | সাইজ | বিষয়বস্তু |
|---------|------|----------|
| Alpaca | 52K | General instructions |
| Dolly | 15K | Open source instructions |
| OpenAssistant | 160K | Conversations |
| ShareGPT | 90K | ChatGPT conversations |
| LIMA | 1K | High-quality examples |
| WizardLM | 250K | Evolved instructions |

---

## 🔄 Chat Fine-tuning

### Chat Template:

```python
# LLaMA-2 Chat format
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is Python?"},
    {"role": "assistant", "content": "Python is a programming language..."}
]

# Format for training
formatted = tokenizer.apply_chat_template(messages, tokenize=False)
```

### Multi-turn Conversation:

```python
def prepare_conversation(conversation):
    """
    Multi-turn conversation কে training format এ
    """
    formatted = ""
    for turn in conversation:
        if turn["role"] == "user":
            formatted += f"<|user|>\n{turn['content']}\n"
        elif turn["role"] == "assistant":
            formatted += f"<|assistant|>\n{turn['content']}\n"
    return formatted
```

---

## ⚙️ Training Tips

### ১. Learning Rate:

```python
# Full fine-tuning: 1e-5 to 5e-5
# LoRA: 1e-4 to 3e-4 (বেশি হতে পারে)
```

### ২. Batch Size:

```python
# Effective batch size = per_device_batch * gradient_accumulation * num_gpus
# সাধারণত 32-128 ভালো কাজ করে
```

### ৩. Epochs:

```python
# ছোট ডেটাসেট: 3-5 epochs
# বড় ডেটাসেট: 1-2 epochs
# Overfitting এড়াতে early stopping
```

### ৪. Gradient Checkpointing:

```python
model.gradient_checkpointing_enable()
# Memory কমায়, speed কিছুটা কমে
```

---

## 📊 Evaluation

### Metrics:

```python
from evaluate import load

# Perplexity
perplexity = load("perplexity")
results = perplexity.compute(predictions=generated, model_id="gpt2")

# BLEU (translation)
bleu = load("bleu")
results = bleu.compute(predictions=predictions, references=references)

# ROUGE (summarization)
rouge = load("rouge")
results = rouge.compute(predictions=predictions, references=references)
```

### Human Evaluation:

```
- Helpfulness
- Harmlessness
- Honesty
- Fluency
- Relevance
```

---

## 💾 Model Saving & Loading

### LoRA Model Save:

```python
# LoRA weights সেভ
model.save_pretrained("./lora_weights")

# Merge করে full model সেভ
merged_model = model.merge_and_unload()
merged_model.save_pretrained("./merged_model")
```

### Load:

```python
from peft import PeftModel

# Base model + LoRA
base_model = AutoModelForCausalLM.from_pretrained("base_model")
model = PeftModel.from_pretrained(base_model, "lora_weights")

# অথবা merged model
model = AutoModelForCausalLM.from_pretrained("merged_model")
```

---

## 📝 সারসংক্ষেপ

| Method | Memory | Performance | Training Time |
|--------|--------|-------------|---------------|
| Full FT | High | Best | Long |
| LoRA | Medium | Very Good | Medium |
| QLoRA | Low | Good | Medium |
| Prompt Tuning | Very Low | Moderate | Fast |

---

## ➡️ পরবর্তী অধ্যায়
[RLHF](../07-rlhf/README.md)

## ⬅️ আগের অধ্যায়
[Pretraining](../05-pretraining/README.md)
