# 📘 অধ্যায় ১০: কোয়ান্টাইজেশন ও অপটিমাইজেশন

## 🎯 কোয়ান্টাইজেশন কী?

**কোয়ান্টাইজেশন** হলো মডেলের weights কে lower precision এ রূপান্তর করা যাতে কম memory লাগে এবং দ্রুত চলে।

```
FP32 (32-bit) → FP16 (16-bit) → INT8 (8-bit) → INT4 (4-bit)
```

### Memory Comparison (7B model):

| Precision | Memory | Speed |
|-----------|--------|-------|
| FP32 | 28 GB | Baseline |
| FP16/BF16 | 14 GB | 1.5-2x faster |
| INT8 | 7 GB | 2-3x faster |
| INT4 | 3.5 GB | 3-4x faster |

---

## 📊 Quantization Methods

### ১. Post-Training Quantization (PTQ)

ট্রেনিং এর পর quantize করা:

```python
# Hugging Face BitsAndBytes
from transformers import BitsAndBytesConfig

# 8-bit
bnb_config_8bit = BitsAndBytesConfig(
    load_in_8bit=True
)

# 4-bit
bnb_config_4bit = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",        # NormalFloat4
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True    # Nested quantization
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    quantization_config=bnb_config_4bit,
    device_map="auto"
)
```

### ২. Quantization-Aware Training (QAT)

Training এর সময়ই quantization simulate করা:

```python
# Better accuracy but needs training
# GPTQ uses calibration data
```

---

## 🔧 Popular Quantization Formats

### ১. GPTQ

```bash
# AutoGPTQ
pip install auto-gptq

# TheBloke এর quantized models
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "TheBloke/Llama-2-7B-GPTQ",
    device_map="auto"
)
```

```python
# নিজে GPTQ করতে
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig

quantize_config = BaseQuantizeConfig(
    bits=4,
    group_size=128,
    desc_act=False
)

model = AutoGPTQForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    quantize_config
)

# Calibration data দিয়ে quantize
model.quantize(calibration_data)
model.save_quantized("llama-2-7b-gptq")
```

### ২. AWQ (Activation-aware Weight Quantization)

```python
from awq import AutoAWQForCausalLM

model = AutoAWQForCausalLM.from_pretrained(
    "TheBloke/Llama-2-7B-AWQ"
)
```

### ৩. GGUF (llama.cpp)

```bash
# llama.cpp format - CPU optimized
# Download from HuggingFace
wget https://huggingface.co/TheBloke/Llama-2-7B-GGUF/resolve/main/llama-2-7b.Q4_K_M.gguf

# llama.cpp দিয়ে রান
./main -m llama-2-7b.Q4_K_M.gguf -p "Hello"
```

### ৪. EXL2 (ExLlamaV2)

```python
# Fastest for consumer GPUs
from exllamav2 import ExLlamaV2, ExLlamaV2Config

config = ExLlamaV2Config()
config.model_dir = "model_exl2/"
model = ExLlamaV2(config)
```

---

## 📊 Format Comparison

| Format | Speed | Quality | Platform |
|--------|-------|---------|----------|
| GPTQ | Fast | Good | GPU |
| AWQ | Fast | Better | GPU |
| GGUF | Medium | Good | CPU/GPU |
| EXL2 | Fastest | Good | GPU |
| BitsAndBytes | Medium | Good | GPU |

---

## ⚡ Flash Attention

### Memory-efficient Attention:

```python
# PyTorch 2.0+ এ built-in
from torch.nn.functional import scaled_dot_product_attention

# Automatically uses Flash Attention when available
output = scaled_dot_product_attention(
    query, key, value,
    is_causal=True
)
```

### Hugging Face এ:

```python
model = AutoModelForCausalLM.from_pretrained(
    "model_name",
    attn_implementation="flash_attention_2",
    torch_dtype=torch.float16
)
```

### সুবিধা:
- 2-4x কম memory
- 2-3x দ্রুত
- Longer context lengths

---

## 🚀 vLLM (Inference Optimization)

### PagedAttention:

```python
from vllm import LLM, SamplingParams

# vLLM server
llm = LLM(
    model="meta-llama/Llama-2-7b-hf",
    tensor_parallel_size=1,
    gpu_memory_utilization=0.9
)

sampling_params = SamplingParams(
    temperature=0.7,
    max_tokens=256
)

outputs = llm.generate(["Hello, how are you?"], sampling_params)
```

### OpenAI-compatible API:

```bash
# vLLM server start
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-2-7b-hf \
    --port 8000

# Client
curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "llama-2-7b", "prompt": "Hello"}'
```

---

## 🐏 Ollama (Local LLMs)

### Easy local deployment:

```bash
# Install
curl https://ollama.ai/install.sh | sh

# Run models
ollama run llama2
ollama run mistral
ollama run codellama

# List models
ollama list

# API
curl http://localhost:11434/api/generate -d '{
  "model": "llama2",
  "prompt": "Why is the sky blue?"
}'
```

### Python Client:

```python
import ollama

response = ollama.chat(model='llama2', messages=[
    {'role': 'user', 'content': 'Why is the sky blue?'}
])
print(response['message']['content'])
```

---

## 📈 KV Cache Optimization

### KV Cache কী?

Autoregressive generation এ previous tokens এর Key-Value store করা:

```python
# Without KV Cache: O(n²) per token
# With KV Cache: O(n) per token

# Hugging Face
outputs = model.generate(
    input_ids,
    use_cache=True,  # KV Cache enable
    past_key_values=past_kv  # Reuse
)
```

### Memory Optimization:

```python
# Sliding Window Attention (Mistral)
# শুধু recent W tokens এর KV রাখে

# Grouped Query Attention (LLaMA-2)
# KV heads কম রাখে
```

---

## 🔧 Optimization Checklist

### ১. Model Selection:

```
✓ Task অনুযায়ী সঠিক size
✓ Quantized version আছে কিনা
✓ License চেক করুন
```

### ২. Quantization:

```
✓ 4-bit দিয়ে শুরু করুন
✓ Quality চেক করুন
✓ GPTQ/AWQ try করুন
```

### ৩. Inference:

```
✓ Flash Attention enable
✓ vLLM/TGI for serving
✓ Batching implement করুন
```

### ৪. Hardware:

```
GPU VRAM Requirements:
- 7B (4-bit): 6 GB
- 13B (4-bit): 10 GB
- 70B (4-bit): 40 GB

CPU RAM (GGUF):
- 7B: 8 GB
- 13B: 16 GB
- 70B: 64 GB
```

---

## 📝 সারসংক্ষেপ

| Optimization | Benefit | Tradeoff |
|--------------|---------|----------|
| 4-bit Quant | 4x less memory | Slight quality loss |
| Flash Attention | 2-4x faster | Requires compatible GPU |
| KV Cache | O(n) instead of O(n²) | More memory |
| vLLM | High throughput | Setup complexity |

---

## ➡️ পরবর্তী অধ্যায়
[Popular Models](../11-popular-models/README.md)

## ⬅️ আগের অধ্যায়
[RAG](../09-rag/README.md)
