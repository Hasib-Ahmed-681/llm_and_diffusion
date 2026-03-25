# 📘 অধ্যায় ১১: জনপ্রিয় মডেল (Popular Models)

## 🎯 LLM Landscape 2024-26

এই অধ্যায়ে আমরা জনপ্রিয় LLM মডেলগুলো দেখব - closed source এবং open source উভয়ই।

---

## 🔒 Closed Source Models

### ১. GPT Series (OpenAI)

| Model | Release | Context | বৈশিষ্ট্য |
|-------|---------|---------|----------|
| GPT-3.5 | 2022 | 4K/16K | Fast, cheap |
| GPT-4 | 2023 | 8K/128K | Best reasoning |
| GPT-4o | 2024 | 128K | Multimodal, fast |
| GPT-4o-mini | 2024 | 128K | Cheap, good |

```python
from openai import OpenAI

client = OpenAI()

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Explain quantum computing"}
    ],
    temperature=0.7
)
```

### ২. Claude (Anthropic)

| Model | Context | বৈশিষ্ট্য |
|-------|---------|----------|
| Claude 3 Haiku | 200K | Fast, cheap |
| Claude 3 Sonnet | 200K | Balanced |
| Claude 3 Opus | 200K | Most capable |
| Claude 3.5 Sonnet | 200K | Best overall |

```python
from anthropic import Anthropic

client = Anthropic()

message = client.messages.create(
    model="claude-3-5-sonnet-20241022",
    max_tokens=1024,
    messages=[
        {"role": "user", "content": "Hello, Claude"}
    ]
)
```

### ৩. Gemini (Google)

| Model | Context | বৈশিষ্ট্য |
|-------|---------|----------|
| Gemini 1.5 Flash | 1M | Fast, long context |
| Gemini 1.5 Pro | 2M | Best multimodal |
| Gemini Ultra | 1M | Most powerful |

```python
import google.generativeai as genai

genai.configure(api_key="YOUR_KEY")
model = genai.GenerativeModel('gemini-1.5-pro')

response = model.generate_content("Explain AI")
```

---

## 🔓 Open Source Models

### ১. LLaMA Series (Meta)

| Model | Params | Context | বৈশিষ্ট্য |
|-------|--------|---------|----------|
| LLaMA 2 | 7B-70B | 4K | Foundation |
| LLaMA 3 | 8B-70B | 8K | Better quality |
| LLaMA 3.1 | 8B-405B | 128K | SOTA open |

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "meta-llama/Meta-Llama-3-8B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

messages = [
    {"role": "user", "content": "What is Python?"}
]

input_ids = tokenizer.apply_chat_template(
    messages, 
    return_tensors="pt"
).to("cuda")

outputs = model.generate(input_ids, max_new_tokens=256)
print(tokenizer.decode(outputs[0]))
```

### ২. Mistral Series

| Model | Params | বৈশিষ্ট্য |
|-------|--------|----------|
| Mistral 7B | 7B | Best 7B model |
| Mixtral 8x7B | 46B (active: 13B) | MoE architecture |
| Mistral Large | 123B | Frontier model |

```python
from transformers import pipeline

pipe = pipeline(
    "text-generation",
    model="mistralai/Mistral-7B-Instruct-v0.2",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

result = pipe("Explain machine learning in simple terms.")
```

### ৩. Qwen Series (Alibaba)

| Model | Params | বৈশিষ্ট্য |
|-------|--------|----------|
| Qwen 2 | 0.5B-72B | Multilingual |
| Qwen 2.5 | 0.5B-72B | Improved |
| Qwen-VL | 7B+ | Vision-Language |

### ৪. Gemma (Google)

| Model | Params | বৈশিষ্ট্য |
|-------|--------|----------|
| Gemma | 2B, 7B | Lightweight |
| Gemma 2 | 9B, 27B | Improved |
| CodeGemma | 7B | Code-focused |

### ৫. Phi Series (Microsoft)

| Model | Params | বৈশিষ্ট্য |
|-------|--------|----------|
| Phi-2 | 2.7B | Small but capable |
| Phi-3 Mini | 3.8B | Best small model |
| Phi-3 Medium | 14B | Balanced |

---

## 🎯 Use Case অনুযায়ী মডেল

### Code Generation:

| Model | বিশেষত্ব |
|-------|----------|
| GPT-4 | Best overall |
| Claude 3.5 | Very strong |
| DeepSeek Coder | Open, specialized |
| CodeLlama | Open, Meta |
| StarCoder | Open, BigCode |

```python
# DeepSeek Coder
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "deepseek-ai/deepseek-coder-6.7b-instruct"
)
```

### Multilingual:

| Model | Languages |
|-------|-----------|
| GPT-4 | 100+ |
| Qwen | Chinese focus |
| mT5 | 101 languages |
| BLOOM | 46 languages |

### Reasoning:

| Model | Benchmark |
|-------|-----------|
| GPT-4 | SOTA |
| Claude 3.5 | Very strong |
| LLaMA 3.1 405B | Best open |

### Long Context:

| Model | Context |
|-------|---------|
| Gemini 1.5 | 2M tokens |
| Claude 3 | 200K |
| GPT-4 Turbo | 128K |

---

## 📊 Benchmark Comparison

### MMLU (Knowledge):

```
GPT-4o:        88%
Claude 3.5:    86%
LLaMA 3.1 405B: 85%
Mistral Large: 81%
LLaMA 3 70B:   79%
Mistral 7B:    60%
```

### HumanEval (Code):

```
GPT-4:         87%
Claude 3.5:    84%
DeepSeek Coder: 78%
CodeLlama 34B: 54%
```

### MT-Bench (Chat):

```
GPT-4:         9.0
Claude 3.5:    8.8
LLaMA 3 70B:   8.6
Mistral 7B:    7.6
```

---

## 💰 Pricing Comparison (per 1M tokens)

### Input/Output:

| Model | Input | Output |
|-------|-------|--------|
| GPT-4o | $5 | $15 |
| GPT-4o-mini | $0.15 | $0.60 |
| Claude 3.5 Sonnet | $3 | $15 |
| Claude 3 Haiku | $0.25 | $1.25 |
| Gemini 1.5 Pro | $3.50 | $10.50 |
| Open Source | Free* | Free* |

*Compute cost শুধু

---

## 🔧 Model Selection Guide

### ছোট/এম্বেডেড:
```
Phi-3 Mini (3.8B)
Gemma 2B
Qwen 0.5B-1.5B
```

### Consumer GPU (8-16GB):
```
Mistral 7B
LLaMA 3 8B
Qwen 7B
```

### Professional (24-80GB):
```
Mixtral 8x7B
LLaMA 3 70B
Qwen 72B
```

### Enterprise/Cloud:
```
GPT-4
Claude 3.5
LLaMA 3.1 405B
```

---

## 🚀 Quick Start Templates

### Ollama (সবচেয়ে সহজ):
```bash
ollama run llama3
ollama run mistral
ollama run codellama
```

### Hugging Face:
```python
from transformers import pipeline

# সাধারণ chat
pipe = pipeline("text-generation", model="mistralai/Mistral-7B-Instruct-v0.2")

# কোড
pipe = pipeline("text-generation", model="deepseek-ai/deepseek-coder-6.7b-instruct")
```

### API (Claude/GPT):
```python
# Best quality এর জন্য API ব্যবহার করুন
# Local models development/testing এর জন্য ভালো
```

---

## 📝 সারসংক্ষেপ

| Category | Best Closed | Best Open |
|----------|-------------|-----------|
| General | GPT-4o | LLaMA 3.1 |
| Code | GPT-4 | DeepSeek Coder |
| Fast | Claude Haiku | Mistral 7B |
| Long Context | Gemini | LLaMA 3.1 |
| Small | GPT-4o-mini | Phi-3 |

---

## ➡️ পরবর্তী অধ্যায়
[AI Agents](../12-agents/README.md)

## ⬅️ আগের অধ্যায়
[Quantization](../10-quantization/README.md)
