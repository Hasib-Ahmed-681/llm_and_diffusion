# 📘 অধ্যায় ১: LLM পরিচিতি (Introduction to LLM)

## 🤖 LLM কী? (What is LLM?)

**LLM (Large Language Model)** হলো বিশাল পরিমাণ টেক্সট ডেটায় ট্রেইন করা এক ধরনের AI মডেল যা মানুষের ভাষা বোঝে এবং তৈরি করতে পারে।

### সহজ ভাষায়:
কল্পনা করুন একটি সুপার-স্মার্ট অটোকমপ্লিট যা:
- প্রশ্নের উত্তর দিতে পারে
- কোড লিখতে পারে
- অনুবাদ করতে পারে
- গল্প লিখতে পারে
- এবং আরও অনেক কিছু!

```
ইনপুট: "বাংলাদেশের রাজধানী..."
আউটপুট: "ঢাকা। এটি দক্ষিণ এশিয়ার অন্যতম বৃহত্তম শহর।"
```

---

## 🕰️ AI এর ইতিহাস ও বিবর্তন

### টাইমলাইন:

```
1950s    - Turing Test, প্রথম AI ধারণা
1980s    - Expert Systems
1990s    - Statistical NLP (n-grams)
2000s    - Machine Learning boom
2013     - Word2Vec (word embeddings)
2017     - Transformer (Attention Is All You Need) ⭐
2018     - BERT (Google)
2019     - GPT-2 (OpenAI)
2020     - GPT-3 (175B parameters!)
2022     - ChatGPT 🚀 (বিশ্ব বদলে গেল)
2023     - GPT-4, LLaMA, Claude, Gemini
2024-26  - Multimodal, Agents, Reasoning
```

### মাইলফলক:

| সাল | মডেল | প্যারামিটার | গুরুত্ব |
|-----|-------|------------|--------|
| 2017 | Transformer | - | আর্কিটেকচার |
| 2018 | BERT | 340M | Bidirectional |
| 2019 | GPT-2 | 1.5B | Text Generation |
| 2020 | GPT-3 | 175B | Few-shot Learning |
| 2022 | ChatGPT | ~175B | Conversational AI |
| 2023 | GPT-4 | ~1.7T | Multimodal |
| 2023 | LLaMA | 7B-70B | Open Source |

---

## 🌟 কেন LLM গুরুত্বপূর্ণ?

### ১. সর্বজনীন প্রযোগ্যতা (Generalization)
- একটি মডেল হাজারো কাজ করতে পারে
- আলাদা আলাদা মডেল ট্রেইন করার দরকার নেই

### ২. Natural Language Interface
- কোডিং ছাড়াই AI ব্যবহার
- প্রাকৃতিক ভাষায় নির্দেশনা

### ৩. Knowledge Compression
- ইন্টারনেটের জ্ঞান এক মডেলে সংকুচিত
- তাৎক্ষণিক তথ্য প্রদান

### ৪. Reasoning Capability
- যুক্তি ও বিশ্লেষণ
- সমস্যা সমাধান

---

## 🧠 LLM কীভাবে কাজ করে?

### মূল ধারণা: Next Token Prediction

```
ইনপুট: "আমি বাজারে"
        ↓
     [LLM]
        ↓
প্রেডিকশন: "যাচ্ছি" (সবচেয়ে সম্ভাব্য পরবর্তী শব্দ)
```

### প্রক্রিয়া:

```
১. টেক্সট → টোকেন (Tokenization)
   "Hello" → [15496]

২. টোকেন → এমবেডিং (Embedding)
   [15496] → [0.12, -0.34, ..., 0.87] (768 dimensional)

৩. Transformer Layers প্রসেসিং
   Multiple Attention + FFN layers

৪. আউটপুট প্রোবাবিলিটি
   P("world" | "Hello") = 0.15
   P("there" | "Hello") = 0.12
   ...

৫. স্যাম্পলিং
   সবচেয়ে সম্ভাব্য টোকেন নির্বাচন
```

---

## 📊 LLM এর প্রকারভেদ

### ১. Encoder-only (BERT-style)
```
ব্যবহার: Classification, NER, QA
উদাহরণ: BERT, RoBERTa, DeBERTa
বৈশিষ্ট্য: Bidirectional, Masked LM
```

### ২. Decoder-only (GPT-style) ⭐
```
ব্যবহার: Text Generation, Chat
উদাহরণ: GPT-4, LLaMA, Claude, Mistral
বৈশিষ্ট্য: Autoregressive, Causal LM
```

### ৩. Encoder-Decoder (T5-style)
```
ব্যবহার: Translation, Summarization
উদাহরণ: T5, BART, mT5
বৈশিষ্ট্য: Seq2Seq
```

### তুলনা:

| টাইপ | দিক | সেরা ব্যবহার |
|------|-----|-------------|
| Encoder | Bidirectional | Understanding |
| Decoder | Left-to-right | Generation |
| Enc-Dec | Both | Transformation |

---

## 🔢 LLM এর সাইজ

### প্যারামিটার কী?
মডেলের "ওয়েট" বা শিখে নেওয়া মান।

```
ছোট:     1B-7B    (যেমন: LLaMA-7B)
মাঝারি:  13B-30B  (যেমন: LLaMA-13B)
বড়:     65B-70B  (যেমন: LLaMA-70B)
বিশাল:   >100B   (যেমন: GPT-4)
```

### মেমরি প্রয়োজন (FP16):
```
7B model  ≈ 14GB VRAM
13B model ≈ 26GB VRAM
70B model ≈ 140GB VRAM
```

### কোয়ান্টাইজেশন দিয়ে:
```
7B (4-bit)  ≈ 4GB VRAM
13B (4-bit) ≈ 8GB VRAM
70B (4-bit) ≈ 40GB VRAM
```

---

## 🎯 LLM এর ব্যবহার

### ১. চ্যাটবট ও সহকারী
- ChatGPT, Claude, Gemini
- Customer Support
- Personal Assistant

### ২. কোড জেনারেশন
- GitHub Copilot
- Code Completion
- Bug Fixing

### ৩. কন্টেন্ট তৈরি
- ব্লগ, আর্টিকেল
- মার্কেটিং কপি
- সোশ্যাল মিডিয়া

### ৪. বিশ্লেষণ ও গবেষণা
- ডকুমেন্ট সামারি
- ডেটা এক্সট্রাকশন
- Research Assistant

### ৫. শিক্ষা
- টিউটরিং
- ব্যাখ্যা
- প্রশ্ন-উত্তর

---

## 📝 মূল পরিভাষা (Key Terms)

| ইংরেজি | বাংলা | অর্থ |
|--------|-------|------|
| Token | টোকেন | টেক্সটের ক্ষুদ্র অংশ |
| Embedding | এমবেডিং | সংখ্যা ভেক্টরে রূপান্তর |
| Attention | অ্যাটেনশন | গুরুত্বপূর্ণ অংশে ফোকাস |
| Context | কনটেক্সট | পূর্বাপর তথ্য |
| Prompt | প্রম্পট | ইনপুট নির্দেশনা |
| Inference | ইনফারেন্স | মডেল রান করা |
| Fine-tuning | ফাইন-টিউনিং | মডেল কাস্টমাইজ |
| Parameters | প্যারামিটার | মডেলের ওয়েট |

---

## 🚀 LLM ল্যান্ডস্কেপ (2024-26)

### Closed Source (API):
- **OpenAI**: GPT-4, GPT-4o
- **Anthropic**: Claude 3, Claude 3.5
- **Google**: Gemini Pro, Gemini Ultra
- **xAI**: Grok

### Open Source:
- **Meta**: LLaMA 2, LLaMA 3
- **Mistral AI**: Mistral 7B, Mixtral
- **Google**: Gemma
- **Microsoft**: Phi-3
- **Alibaba**: Qwen

### বাংলা ভাষা:
- **BanglaBERT**: বাংলা BERT
- **mT5**: Multilingual T5
- **LLaMA-bn**: বাংলা finetuned

---

## ⚠️ LLM এর সীমাবদ্ধতা

### ১. Hallucination (ভুল তথ্য)
```
প্রশ্ন: "চাঁদে কে প্রথম গিয়েছিল?"
ভুল উত্তর: "বাজ অলড্রিন" (আসলে নিল আর্মস্ট্রং)
```

### ২. Knowledge Cutoff
```
মডেল শুধু ট্রেনিং ডেটা পর্যন্ত জানে
GPT-4: 2023 এপ্রিল পর্যন্ত
```

### ৩. Context Limit
```
GPT-4: 128K tokens
LLaMA: 4K-100K tokens (মডেল অনুযায়ী)
```

### ৪. Bias ও নিরাপত্তা
```
ট্রেনিং ডেটার পক্ষপাত
ক্ষতিকর কন্টেন্ট ঝুঁকি
```

---

## 💡 শুরু করার পদক্ষেপ

### ১. API ব্যবহার (সবচেয়ে সহজ):
```python
from openai import OpenAI

client = OpenAI()
response = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": "Hello!"}]
)
print(response.choices[0].message.content)
```

### ২. Local মডেল (Ollama):
```bash
# ইনস্টল
curl https://ollama.ai/install.sh | sh

# রান
ollama run llama2
```

### ৩. Hugging Face:
```python
from transformers import pipeline

generator = pipeline("text-generation", model="gpt2")
print(generator("Hello, I am"))
```

---

## ➡️ পরবর্তী অধ্যায়
[Transformer বেসিক্স](../02-transformer-basics/README.md)
