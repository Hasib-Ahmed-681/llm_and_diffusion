# 📘 অধ্যায় ৬: স্কোর-বেইজড মডেল (Score-Based Generative Models)

## 🎯 স্কোর ফাংশন কী?

**স্কোর ফাংশন** হলো লগ প্রোবাবিলিটি ডেন্সিটির গ্র্যাডিয়েন্ট:

```
s(x) = ∇ₓ log p(x)
```

এটা বলে দেয় ডেটা ডিস্ট্রিবিউশনের কোন দিকে যেতে হবে।

### সহজ ব্যাখ্যা:
- উচ্চ সম্ভাব্যতার এলাকায় টেনে নিয়ে যায়
- একটা বল পাহাড়ে উঠছে এমন ভাবুন

---

## 🔄 স্কোর ম্যাচিং (Score Matching)

### সমস্যা:
সরাসরি p(x) শেখা কঠিন (normalizing constant এর জন্য)

### সমাধান:
স্কোর ফাংশন শিখি!

### মূল আইডিয়া:
```
একটি নিউরাল নেটওয়ার্ক s_θ(x) ট্রেইন করি যেন:
s_θ(x) ≈ ∇ₓ log p(x)
```

### স্কোর ম্যাচিং অবজেক্টিভ:
```
J(θ) = E_p(x) [½ ||s_θ(x) - ∇ₓ log p(x)||²]
```

### Denoising Score Matching:
```
J_DSM(θ) = E_q(x̃|x) E_p(x) [½ ||s_θ(x̃) - ∇_x̃ log q(x̃|x)||²]
```

যদি q(x̃|x) = N(x, σ²I) হয়:
```
∇_x̃ log q(x̃|x) = -(x̃ - x)/σ² = -ε/σ

তাই: s_θ(x̃) ≈ -ε/σ
```

**এটাই DDPM এর নয়েজ প্রেডিকশনের সাথে কানেক্ট!**

---

## 🌊 Langevin Dynamics

### স্কোর দিয়ে স্যাম্পলিং:

**Langevin Dynamics** ব্যবহার করে স্কোর থেকে স্যাম্পল নেওয়া যায়:

```
xₜ₊₁ = xₜ + ε/2 × ∇ₓ log p(xₜ) + √ε × zₜ

যেখানে:
- ε: স্টেপ সাইজ
- zₜ ~ N(0, I): র‍্যান্ডম নয়েজ
```

### ব্যাখ্যা:
1. গ্র্যাডিয়েন্ট দিকে যাও (উচ্চ সম্ভাব্যতা)
2. সামান্য র‍্যান্ডমনেস যোগ করো (এক্সপ্লোর)
3. অনেকবার পুনরাবৃত্তি করো

```python
def langevin_dynamics(score_fn, x_init, n_steps=1000, step_size=0.01):
    x = x_init.clone()
    
    for _ in range(n_steps):
        # স্কোর
        score = score_fn(x)
        
        # Langevin আপডেট
        noise = torch.randn_like(x)
        x = x + step_size / 2 * score + torch.sqrt(torch.tensor(step_size)) * noise
    
    return x
```

---

## 📉 NCSN (Noise Conditioned Score Networks)

### সমস্যা:
- কম ডেটা ডেন্সিটি এলাকায় স্কোর এস্টিমেট খারাপ
- মোডের বাইরে গ্র্যাডিয়েন্ট ছোট

### সমাধান - Multiple Noise Levels:

বিভিন্ন নয়েজ লেভেলে স্কোর শিখি:

```
σ₁ > σ₂ > ... > σ_L

প্রতিটি লেভেলে:
q_σ(x̃|x) = N(x, σ²I)
```

### Annealed Langevin Dynamics:

```
for i = 1 to L:
    for t = 1 to T:
        x = x + εᵢ/2 × s_θ(x, σᵢ) + √εᵢ × z
```

উচ্চ নয়েজ থেকে শুরু করে ধীরে ধীরে কম নয়েজে যাই।

---

## 🔗 DDPM ও Score-Based এর সম্পর্ক

### মূল সংযোগ:

DDPM এর নয়েজ প্রেডিকশন আসলে স্কোর প্রেডিকশন!

```
ε_θ(xₜ, t) ≈ -√(1-ᾱₜ) × s_θ(xₜ, t)
```

বা:
```
s_θ(xₜ, t) = -ε_θ(xₜ, t) / √(1-ᾱₜ)
```

### প্রমাণ:
```
স্কোর: s(xₜ) = ∇_xₜ log q(xₜ|x₀)
           = ∇_xₜ [-||xₜ - √ᾱₜx₀||² / (2(1-ᾱₜ))]
           = -(xₜ - √ᾱₜx₀) / (1-ᾱₜ)
           = -ε / √(1-ᾱₜ)
```

---

## 📊 SDE ফ্রেমওয়ার্ক (Song et al., 2020)

### Continuous-Time Diffusion:

ডিসক্রিট ধাপের বদলে **Stochastic Differential Equation (SDE)** ব্যবহার:

### Forward SDE:
```
dx = f(x,t)dt + g(t)dw
```

যেখানে:
- f(x,t): ড্রিফ্ট কোয়েফিশিয়েন্ট
- g(t): ডিফিউশন কোয়েফিশিয়েন্ট
- w: Wiener process (Brownian motion)

### Reverse SDE:
```
dx = [f(x,t) - g(t)² × ∇ₓ log pₜ(x)]dt + g(t)dw̄
```

### VE-SDE (Variance Exploding):
```
dx = √(dσ²/dt) × dw
```

### VP-SDE (Variance Preserving):
```
dx = -½β(t)x dt + √β(t) dw
```

**VP-SDE ≈ DDPM এর continuous ভার্সন!**

---

## 🐍 পাইথন ইমপ্লিমেন্টেশন

### Score Network:

```python
import torch
import torch.nn as nn

class ScoreNetwork(nn.Module):
    """
    স্কোর ফাংশন প্রেডিক্ট করে: s_θ(x, σ)
    """
    def __init__(self, channels=3, hidden_dim=128):
        super().__init__()
        
        # Sigma embedding
        self.sigma_embed = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Main network
        self.net = nn.Sequential(
            nn.Conv2d(channels, hidden_dim, 3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, channels, 3, padding=1)
        )
        
    def forward(self, x, sigma):
        # Sigma conditioning
        sigma_emb = self.sigma_embed(sigma.view(-1, 1))
        
        # স্কোর প্রেডিক্ট
        score = self.net(x)
        
        # Scale by 1/sigma (important!)
        return score / sigma.view(-1, 1, 1, 1)


# Denoising Score Matching Loss
def dsm_loss(score_net, x, sigma):
    """
    L = E[||s_θ(x̃, σ) - ∇log q(x̃|x)||²]
      = E[||s_θ(x̃, σ) + ε/σ||²]
    """
    # নয়েজ যোগ
    noise = torch.randn_like(x)
    x_noisy = x + sigma.view(-1, 1, 1, 1) * noise
    
    # স্কোর প্রেডিক্ট
    score = score_net(x_noisy, sigma)
    
    # টার্গেট স্কোর: -ε/σ
    target = -noise / sigma.view(-1, 1, 1, 1)
    
    # MSE loss
    loss = torch.mean((score - target)**2)
    return loss
```

### Annealed Langevin Sampling:

```python
@torch.no_grad()
def annealed_langevin_sampling(score_net, sigmas, n_steps_per_sigma=100, 
                                step_size=0.01, image_shape=(1, 3, 32, 32)):
    """
    Annealed Langevin Dynamics দিয়ে স্যাম্পলিং
    """
    device = next(score_net.parameters()).device
    
    # র‍্যান্ডম শুরু
    x = torch.randn(image_shape).to(device)
    
    for sigma in sigmas:
        sigma_tensor = torch.full((image_shape[0],), sigma).to(device)
        
        # স্টেপ সাইজ অ্যাডজাস্ট
        step = step_size * (sigma / sigmas[-1])**2
        
        for _ in range(n_steps_per_sigma):
            # স্কোর
            score = score_net(x, sigma_tensor)
            
            # Langevin আপডেট
            noise = torch.randn_like(x)
            x = x + step / 2 * score + torch.sqrt(torch.tensor(step)) * noise
    
    return x


# ব্যবহার
sigmas = torch.logspace(start=0, end=-2, steps=10)  # [1, 0.5, ..., 0.01]
samples = annealed_langevin_sampling(score_net, sigmas)
```

---

## 📈 তুলনা: DDPM vs Score-Based

| বৈশিষ্ট্য | DDPM | Score-Based (NCSN) |
|-----------|------|-------------------|
| প্রেডিকশন | নয়েজ ε | স্কোর ∇log p |
| ফ্রেমওয়ার্ক | ডিসক্রিট | ডিসক্রিট/Continuous |
| স্যাম্পলিং | Ancestral | Langevin |
| গাণিতিক ভিত্তি | VAE/ELBO | Score Matching |
| সম্পর্ক | ε = -√(1-ᾱ) × s | s = -ε/√(1-ᾱ) |

---

## 🎯 মূল টেকঅ্যাওয়ে

### ১. স্কোর ফাংশন:
- ডেটার "দিক" বলে দেয়
- নরমালাইজিং কনস্ট্যান্ট লাগে না

### ২. Score Matching:
- সরাসরি স্কোর শেখা
- Denoising version সহজ

### ৩. Langevin Dynamics:
- স্কোর দিয়ে স্যাম্পলিং
- ইটারেটিভ প্রসেস

### ৪. DDPM সংযোগ:
- নয়েজ প্রেডিকশন = স্কেলড স্কোর
- দুটো ভিউ একই জিনিস!

---

## ➡️ পরবর্তী অধ্যায়
[ট্রেনিং টেকনিক (Training Techniques)](../07-training/README.md)

## ⬅️ আগের অধ্যায়
[DDPM](../05-ddpm/README.md)
