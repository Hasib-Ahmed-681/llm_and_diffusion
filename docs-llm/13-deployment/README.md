# 📘 অধ্যায় ১৩: ডিপ্লয়মেন্ট (Deployment)

## 🎯 LLM ডিপ্লয়মেন্ট কী?

LLM কে প্রোডাকশনে deploy করে users কে serve করা।

---

## 🚀 Deployment Options

### ১. API Services (সবচেয়ে সহজ):

```python
# OpenAI/Anthropic/Google APIs
from openai import OpenAI

client = OpenAI()
response = client.chat.completions.create(...)
```

**সুবিধা**: No infrastructure, scalable  
**অসুবিধা**: Cost, data privacy

### ২. Self-hosted (Full control):

```
vLLM, TGI, Ollama, llama.cpp
```

### ৩. Serverless:

```
AWS Lambda, Google Cloud Functions, Vercel
```

---

## ⚡ vLLM Server

### Setup:

```bash
pip install vllm

# Server start
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-2-7b-chat-hf \
    --port 8000 \
    --tensor-parallel-size 1
```

### Docker:

```dockerfile
FROM vllm/vllm-openai:latest

ENV MODEL="meta-llama/Llama-2-7b-chat-hf"

CMD ["--model", "${MODEL}", "--port", "8000"]
```

```bash
docker run -d --gpus all -p 8000:8000 vllm-server
```

### Client:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed"
)

response = client.chat.completions.create(
    model="meta-llama/Llama-2-7b-chat-hf",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

---

## 🤗 Text Generation Inference (TGI)

### Setup:

```bash
docker run --gpus all -p 8080:80 \
    -v $PWD/data:/data \
    ghcr.io/huggingface/text-generation-inference:latest \
    --model-id meta-llama/Llama-2-7b-chat-hf
```

### Client:

```python
from huggingface_hub import InferenceClient

client = InferenceClient(model="http://localhost:8080")

response = client.text_generation(
    "What is AI?",
    max_new_tokens=256,
    stream=True
)

for token in response:
    print(token, end="")
```

---

## 🐏 Ollama Deployment

### Local:

```bash
# Install
curl https://ollama.ai/install.sh | sh

# Run
ollama serve

# Pull model
ollama pull llama2
```

### Docker:

```bash
docker run -d -v ollama:/root/.ollama -p 11434:11434 ollama/ollama
docker exec -it <container_id> ollama pull llama2
```

### API:

```python
import requests

response = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "llama2",
        "prompt": "Hello!",
        "stream": False
    }
)
print(response.json()["response"])
```

---

## 🌐 FastAPI Wrapper

### সম্পূর্ণ API তৈরি:

```python
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model load
model_id = "mistralai/Mistral-7B-Instruct-v0.2"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="auto"
)

class ChatRequest(BaseModel):
    messages: list
    max_tokens: int = 256
    temperature: float = 0.7

class ChatResponse(BaseModel):
    response: str

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        # Format messages
        prompt = tokenizer.apply_chat_template(
            request.messages,
            tokenize=False
        )
        
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        
        outputs = model.generate(
            **inputs,
            max_new_tokens=request.max_tokens,
            temperature=request.temperature,
            do_sample=True
        )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        return ChatResponse(response=response)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

---

## ☁️ Cloud Deployment

### AWS SageMaker:

```python
from sagemaker.huggingface import HuggingFaceModel

huggingface_model = HuggingFaceModel(
    model_data="s3://bucket/model.tar.gz",
    role=role,
    transformers_version="4.37",
    pytorch_version="2.1",
    py_version="py310",
)

predictor = huggingface_model.deploy(
    initial_instance_count=1,
    instance_type="ml.g5.2xlarge"
)
```

### Google Cloud Run:

```yaml
# cloudbuild.yaml
steps:
  - name: 'gcr.io/cloud-builders/docker'
    args: ['build', '-t', 'gcr.io/$PROJECT_ID/llm-api', '.']
  - name: 'gcr.io/cloud-builders/docker'
    args: ['push', 'gcr.io/$PROJECT_ID/llm-api']
  - name: 'gcr.io/google.com/cloudsdktool/cloud-sdk'
    args: ['run', 'deploy', 'llm-api', 
           '--image', 'gcr.io/$PROJECT_ID/llm-api',
           '--platform', 'managed',
           '--region', 'us-central1',
           '--memory', '16Gi',
           '--cpu', '4']
```

---

## 📊 Scaling

### Horizontal Scaling:

```yaml
# kubernetes deployment
apiVersion: apps/v1
kind: Deployment
metadata:
  name: llm-api
spec:
  replicas: 3
  selector:
    matchLabels:
      app: llm-api
  template:
    metadata:
      labels:
        app: llm-api
    spec:
      containers:
      - name: llm-api
        image: llm-api:latest
        resources:
          limits:
            nvidia.com/gpu: 1
        ports:
        - containerPort: 8000
---
apiVersion: v1
kind: Service
metadata:
  name: llm-api-service
spec:
  selector:
    app: llm-api
  ports:
  - port: 80
    targetPort: 8000
  type: LoadBalancer
```

### Load Balancing:

```nginx
# nginx.conf
upstream llm_servers {
    server llm1:8000;
    server llm2:8000;
    server llm3:8000;
}

server {
    listen 80;
    
    location / {
        proxy_pass http://llm_servers;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
    }
}
```

---

## 📈 Monitoring

### Prometheus + Grafana:

```python
from prometheus_client import Counter, Histogram, start_http_server

REQUEST_COUNT = Counter('requests_total', 'Total requests')
LATENCY = Histogram('request_latency_seconds', 'Request latency')

@app.middleware("http")
async def metrics_middleware(request, call_next):
    REQUEST_COUNT.inc()
    
    with LATENCY.time():
        response = await call_next(request)
    
    return response

# Start metrics server
start_http_server(9090)
```

### Logging:

```python
import logging
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('llm_api.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

@app.post("/chat")
async def chat(request: ChatRequest):
    logger.info(f"Request: {request.messages[-1]['content'][:100]}")
    
    start = datetime.now()
    response = generate_response(request)
    latency = (datetime.now() - start).total_seconds()
    
    logger.info(f"Response generated in {latency:.2f}s")
    
    return response
```

---

## 🔒 Security

### Rate Limiting:

```python
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter

@app.post("/chat")
@limiter.limit("10/minute")
async def chat(request: Request, data: ChatRequest):
    ...
```

### Authentication:

```python
from fastapi import Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

security = HTTPBearer()

async def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    if credentials.credentials != "valid-token":
        raise HTTPException(status_code=401, detail="Invalid token")
    return credentials.credentials

@app.post("/chat")
async def chat(request: ChatRequest, token: str = Depends(verify_token)):
    ...
```

---

## 💰 Cost Optimization

### ১. Batching:

```python
# vLLM automatic batching
# Multiple requests একসাথে process

# Manual batching
async def batch_process(requests):
    prompts = [r.prompt for r in requests]
    outputs = model.generate(prompts)
    return outputs
```

### ২. Caching:

```python
import redis
import hashlib

redis_client = redis.Redis()

def get_cached_response(prompt):
    key = hashlib.md5(prompt.encode()).hexdigest()
    cached = redis_client.get(key)
    if cached:
        return cached.decode()
    return None

def cache_response(prompt, response, ttl=3600):
    key = hashlib.md5(prompt.encode()).hexdigest()
    redis_client.setex(key, ttl, response)
```

### ৩. Quantization:

```python
# 4-bit model ব্যবহার করুন
# ~4x কম GPU memory
```

---

## 📝 সারসংক্ষেপ

| Option | Complexity | Control | Cost |
|--------|------------|---------|------|
| API (OpenAI) | Low | Low | Pay-per-use |
| Ollama | Low | Medium | Hardware |
| vLLM/TGI | Medium | High | Hardware |
| Kubernetes | High | Full | Variable |

---

## ➡️ পরবর্তী অধ্যায়
[Code Examples](../14-code-examples/README.md)

## ⬅️ আগের অধ্যায়
[AI Agents](../12-agents/README.md)
