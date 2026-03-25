# 📘 অধ্যায় ৫: DDPM (Denoising Diffusion Probabilistic Models)

## 🎯 DDPM কী?

**DDPM** হলো ডিফিউশন মডেলের সবচেয়ে গুরুত্বপূর্ণ পেপার (Ho et al., 2020) যা দেখিয়েছে ডিফিউশন মডেল দিয়ে **উচ্চমানের ছবি** তৈরি করা সম্ভব।

### মূল অবদান:
1. সরল লস ফাংশন
2. নয়েজ প্রেডিকশন
3. ভালো ভ্যারিয়েন্স শিডিউল

---

## 📐 DDPM এর গাণিতিক ফ্রেমওয়ার্ক

### ফরওয়ার্ড প্রসেস (Fixed):
```
q(xₜ | xₜ₋₁) = 𝒩(xₜ; √(1-βₜ)xₜ₋₁, βₜI)
q(xₜ | x₀) = 𝒩(xₜ; √ᾱₜx₀, (1-ᾱₜ)I)
```

### রিভার্স প্রসেস (Learned):
```
p_θ(xₜ₋₁ | xₜ) = 𝒩(xₜ₋₁; μ_θ(xₜ, t), σ²ₜI)
```

---

## 📉 লস ফাংশন

### ELBO থেকে শুরু:

```
L = E_q[-log p_θ(x₀)]

≤ E_q[log q(x₁:T|x₀)/p_θ(x₀:T)]

= L_T + Σ L_t + L_0
```

যেখানে:
- **L_T**: KL(q(xₜ|x₀) || p(xₜ)) - প্রায় ০, ইগনোর করা যায়
- **L_t**: KL(q(xₜ₋₁|xₜ,x₀) || p_θ(xₜ₋₁|xₜ)) - মূল লস
- **L_0**: -log p_θ(x₀|x₁) - রিকনস্ট্রাকশন

### সরলীকৃত লস (Simple Loss):

DDPM এর **বড় আবিষ্কার** - সরল MSE লস কাজ করে!

```
L_simple = E_t,x₀,ε [|| ε - ε_θ(xₜ, t) ||²]
```

**ব্যাখ্যা:**
- ε: আসল নয়েজ (যেটা যোগ করা হয়েছে)
- ε_θ: মডেলের প্রেডিক্টেড নয়েজ
- শুধু MSE দিয়ে তুলনা!

---

## 🏗️ DDPM আর্কিটেকচার

### UNet Backbone:

```
ইনপুট ছবি (xₜ)              আউটপুট নয়েজ (ε_θ)
    ↓                              ↑
[Encoder]                    [Decoder]
    ↓         Skip Connections      ↑
[Down 64]  ──────────────────► [Up 64]
    ↓                              ↑
[Down 128] ──────────────────► [Up 128]
    ↓                              ↑
[Down 256] ──────────────────► [Up 256]
    ↓                              ↑
        [Middle Block + Attention]
```

### Time Embedding:

টাইমস্টেপ t কে sinusoidal embedding এ কনভার্ট:

```python
def get_timestep_embedding(timesteps, embedding_dim):
    """
    Sinusoidal Position Embeddings
    """
    half_dim = embedding_dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim) * -emb)
    emb = timesteps[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    return emb
```

---

## 🔄 DDPM ট্রেনিং অ্যালগরিদম

### Algorithm 1: Training

```
Input: ডেটাসেট D, মডেল ε_θ
Output: ট্রেইনড মডেল

repeat:
    1. x₀ ~ D (ডেটা থেকে স্যাম্পল)
    2. t ~ Uniform({1, ..., T}) (র‍্যান্ডম টাইমস্টেপ)
    3. ε ~ N(0, I) (র‍্যান্ডম নয়েজ)
    4. xₜ = √ᾱₜ × x₀ + √(1-ᾱₜ) × ε (নয়েজি ছবি)
    5. L = || ε - ε_θ(xₜ, t) ||² (লস)
    6. ∇θL ← Backprop
    7. θ ← θ - lr × ∇θL (আপডেট)
until converged
```

### পাইথন কোড:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class DDPMTrainer:
    def __init__(self, model, timesteps=1000, beta_start=0.0001, beta_end=0.02):
        self.model = model
        self.timesteps = timesteps
        
        # Schedule
        self.betas = torch.linspace(beta_start, beta_end, timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - self.alphas_cumprod)
    
    def q_sample(self, x_0, t, noise=None):
        """ফরওয়ার্ড প্রসেস: x₀ থেকে xₜ"""
        if noise is None:
            noise = torch.randn_like(x_0)
        
        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        
        return sqrt_alpha * x_0 + sqrt_one_minus * noise
    
    def train_step(self, x_0, optimizer):
        """একটি ট্রেনিং স্টেপ"""
        batch_size = x_0.shape[0]
        device = x_0.device
        
        # র‍্যান্ডম টাইমস্টেপ
        t = torch.randint(0, self.timesteps, (batch_size,), device=device)
        
        # র‍্যান্ডম নয়েজ
        noise = torch.randn_like(x_0)
        
        # নয়েজি ছবি
        x_t = self.q_sample(x_0, t, noise)
        
        # নয়েজ প্রেডিক্ট
        predicted_noise = self.model(x_t, t)
        
        # MSE লস
        loss = F.mse_loss(predicted_noise, noise)
        
        # ব্যাকপ্রপ
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        return loss.item()


# ট্রেনিং লুপ
def train_ddpm(model, dataloader, epochs=100):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    
    trainer = DDPMTrainer(model)
    trainer.sqrt_alphas_cumprod = trainer.sqrt_alphas_cumprod.to(device)
    trainer.sqrt_one_minus_alphas_cumprod = trainer.sqrt_one_minus_alphas_cumprod.to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    
    for epoch in range(epochs):
        total_loss = 0
        for batch in dataloader:
            x_0 = batch[0].to(device)
            loss = trainer.train_step(x_0, optimizer)
            total_loss += loss
        
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
```

---

## 🎨 DDPM স্যাম্পলিং অ্যালগরিদম

### Algorithm 2: Sampling

```
Input: ট্রেইনড মডেল ε_θ
Output: জেনারেটেড ছবি x₀

1. xₜ ~ N(0, I) (র‍্যান্ডম নয়েজ থেকে শুরু)
2. for t = T, T-1, ..., 1:
    a. z ~ N(0, I) if t > 1 else z = 0
    b. ε_pred = ε_θ(xₜ, t)
    c. xₜ₋₁ = 1/√αₜ × (xₜ - βₜ/√(1-ᾱₜ) × ε_pred) + σₜ × z
3. return x₀
```

### পাইথন কোড:

```python
@torch.no_grad()
def sample_ddpm(model, image_size, channels=3, batch_size=1, device='cuda'):
    model.eval()
    
    # শিডিউল (আগের মতো)
    timesteps = 1000
    betas = torch.linspace(0.0001, 0.02, timesteps).to(device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    
    sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - alphas_cumprod)
    
    # Posterior variance
    alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
    posterior_variance = betas * (1 - alphas_cumprod_prev) / (1 - alphas_cumprod)
    
    # র‍্যান্ডম নয়েজ থেকে শুরু
    x = torch.randn(batch_size, channels, image_size, image_size).to(device)
    
    # রিভার্স প্রসেস
    for t in reversed(range(timesteps)):
        t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
        
        # নয়েজ প্রেডিক্ট
        predicted_noise = model(x, t_batch)
        
        # Mean ক্যালকুলেট
        model_mean = sqrt_recip_alphas[t] * (
            x - betas[t] / sqrt_one_minus_alphas_cumprod[t] * predicted_noise
        )
        
        if t > 0:
            noise = torch.randn_like(x)
            x = model_mean + torch.sqrt(posterior_variance[t]) * noise
        else:
            x = model_mean
    
    return x
```

---

## 📊 DDPM হাইপারপ্যারামিটার

| প্যারামিটার | মান | বিবরণ |
|-------------|-----|-------|
| T | 1000 | টাইমস্টেপ সংখ্যা |
| β₁ | 0.0001 | শুরুর বিটা |
| βₜ | 0.02 | শেষ বিটা |
| Learning Rate | 2e-4 | অপটিমাইজার LR |
| Batch Size | 128 | ব্যাচ সাইজ |
| EMA | 0.9999 | Model averaging |

---

## 🔬 DDPM vs আগের পদ্ধতি

| মেট্রিক | GAN | VAE | DDPM |
|---------|-----|-----|------|
| FID ↓ | 12.0 | 65.0 | **3.17** |
| IS ↑ | 8.0 | 4.0 | **9.46** |
| Diversity | কম | ভালো | সবচেয়ে ভালো |
| Training | অস্থির | স্থির | স্থির |

---

## 📝 মূল পয়েন্ট

### DDPM এর শক্তি:
1. ✅ সরল লস ফাংশন (শুধু MSE)
2. ✅ স্থিতিশীল ট্রেনিং
3. ✅ উচ্চমানের ছবি
4. ✅ ভালো বৈচিত্র্য

### দুর্বলতা:
1. ❌ ধীর স্যাম্পলিং (1000 ধাপ)
2. ❌ বেশি কম্পিউটেশন

---

## ➡️ পরবর্তী অধ্যায়
[স্কোর-বেইজড মডেল (Score-Based Models)](../06-score-based-models/README.md)

## ⬅️ আগের অধ্যায়
[রিভার্স প্রসেস (Reverse Process)](../04-reverse-process/README.md)
