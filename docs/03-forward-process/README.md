# 📘 অধ্যায় ৩: ফরওয়ার্ড ডিফিউশন প্রসেস

## 🎯 ফরওয়ার্ড প্রসেস কী?

ফরওয়ার্ড প্রসেস হলো ডিফিউশন মডেলের প্রথম অংশ যেখানে আমরা **ধীরে ধীরে** একটি পরিষ্কার ছবিতে নয়েজ যোগ করি।

```
পরিষ্কার ছবি (x₀) → সামান্য নয়েজ (x₁) → আরও নয়েজ (x₂) → ... → সম্পূর্ণ নয়েজ (xₜ)
```

---

## 📐 গাণিতিক সংজ্ঞা

### একটি ধাপের ফরমুলা:

প্রতিটি টাইমস্টেপ `t` এ, আমরা আগের ছবিতে সামান্য গাউসিয়ান নয়েজ যোগ করি:

```
q(xₜ | xₜ₋₁) = 𝒩(xₜ; √(1-βₜ) × xₜ₋₁, βₜ × I)
```

**ব্যাখ্যা:**
- `xₜ`: টাইম t এ ছবি
- `xₜ₋₁`: আগের টাইমের ছবি
- `βₜ`: নয়েজের পরিমাণ (ভ্যারিয়েন্স শিডিউল)
- `√(1-βₜ)`: ছবিকে সামান্য ছোট করে (স্কেল)
- `I`: আইডেন্টিটি ম্যাট্রিক্স

---

## 🔢 ভ্যারিয়েন্স শিডিউল (β Schedule)

### β কী?
β হলো প্রতিটি ধাপে কতটুকু নয়েজ যোগ হবে তা নিয়ন্ত্রণ করে।

### সাধারণ মান:
- **β₁** = 0.0001 (শুরুতে খুব কম)
- **βₜ** = 0.02 (শেষে বেশি)
- **T** = 1000 (মোট ধাপ)

### বিভিন্ন শিডিউল:

#### ১. লিনিয়ার শিডিউল (DDPM):
```python
def linear_beta_schedule(timesteps, beta_start=0.0001, beta_end=0.02):
    return torch.linspace(beta_start, beta_end, timesteps)
```

#### ২. কসাইন শিডিউল (Improved DDPM):
```python
def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)
```

### গ্রাফিক্যাল তুলনা:
```
β
│     ╱ Linear
│   ╱
│ ╱
│───────── Cosine (মসৃণ)
└─────────────────→ t
```

---

## ⚡ সরাসরি স্যাম্পলিং (Direct Sampling)

### সুবিধাজনক বৈশিষ্ট্য:

আমাদের প্রতিটি ধাপ দিয়ে যেতে হবে না! আমরা সরাসরি যেকোনো টাইমস্টেপে যেতে পারি।

### গাণিতিক সূত্র:
```
q(xₜ | x₀) = 𝒩(xₜ; √ᾱₜ × x₀, (1-ᾱₜ) × I)
```

যেখানে:
```
αₜ = 1 - βₜ
ᾱₜ = α₁ × α₂ × ... × αₜ = ∏(i=1 to t) αᵢ
```

### রিপ্যারামিটারাইজেশন:
```
xₜ = √ᾱₜ × x₀ + √(1-ᾱₜ) × ε

যেখানে ε ~ 𝒩(0, I)
```

**এটা অত্যন্ত গুরুত্বপূর্ণ!** ট্রেনিং এ আমরা এই ফর্মুলা ব্যবহার করি।

---

## 🐍 পাইথন কোড

### সম্পূর্ণ ফরওয়ার্ড প্রসেস:

```python
import torch
import torch.nn.functional as F

class ForwardDiffusion:
    def __init__(self, timesteps=1000, beta_start=0.0001, beta_end=0.02):
        self.timesteps = timesteps
        
        # বিটা শিডিউল
        self.betas = torch.linspace(beta_start, beta_end, timesteps)
        
        # আলফা ক্যালকুলেশন
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        
        # সরাসরি স্যাম্পলিং এর জন্য
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
    
    def q_sample(self, x_0, t, noise=None):
        """
        সরাসরি xₜ স্যাম্পল করুন x₀ থেকে
        
        xₜ = √ᾱₜ × x₀ + √(1-ᾱₜ) × ε
        """
        if noise is None:
            noise = torch.randn_like(x_0)
        
        sqrt_alpha = self.sqrt_alphas_cumprod[t]
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t]
        
        # ব্রডকাস্টিং এর জন্য reshape
        while sqrt_alpha.dim() < x_0.dim():
            sqrt_alpha = sqrt_alpha.unsqueeze(-1)
            sqrt_one_minus = sqrt_one_minus.unsqueeze(-1)
        
        return sqrt_alpha * x_0 + sqrt_one_minus * noise
    
    def get_noisy_image(self, x_0, t):
        """ভিজুয়ালাইজেশনের জন্য"""
        noise = torch.randn_like(x_0)
        return self.q_sample(x_0, t, noise), noise


# ব্যবহার
diffusion = ForwardDiffusion(timesteps=1000)

# একটি ছবি (ধরুন 3x64x64)
x_0 = torch.randn(1, 3, 64, 64)

# t=500 এ নয়েজি ছবি
t = torch.tensor([500])
x_t, noise = diffusion.get_noisy_image(x_0, t)

print(f"আসল ছবি shape: {x_0.shape}")
print(f"নয়েজি ছবি shape: {x_t.shape}")
```

---

## 📊 ভিজুয়ালাইজেশন

### বিভিন্ন টাইমস্টেপে ছবি:

```
t=0      t=250    t=500    t=750    t=1000
[🖼️]  →  [🖼️+🌫]  →  [🌫🌫]  →  [🌫🌫🌫]  →  [⚪⚪⚪]
পরিষ্কার   সামান্য    অনেক      বেশি      সম্পূর্ণ
          নয়েজ      নয়েজ      নয়েজ      নয়েজ
```

### কোড:
```python
import matplotlib.pyplot as plt

def visualize_forward_process(x_0, diffusion, timesteps=[0, 250, 500, 750, 1000]):
    fig, axes = plt.subplots(1, len(timesteps), figsize=(15, 3))
    
    for i, t in enumerate(timesteps):
        if t == 0:
            img = x_0
        else:
            t_tensor = torch.tensor([t])
            img, _ = diffusion.get_noisy_image(x_0, t_tensor)
        
        # ছবি দেখান
        img_np = img.squeeze().permute(1, 2, 0).numpy()
        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min())
        axes[i].imshow(img_np)
        axes[i].set_title(f"t = {t}")
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('forward_process.png')
    plt.show()
```

---

## 🎓 গুরুত্বপূর্ণ বিষয়গুলো

### ১. সিগন্যাল-টু-নয়েজ রেশিও (SNR):
```
SNR(t) = ᾱₜ / (1 - ᾱₜ)
```
- t বাড়লে SNR কমে
- t=T এ SNR ≈ 0 (শুধু নয়েজ)

### ২. মার্কভ প্রপার্টি:
- xₜ শুধু xₜ₋₁ এর উপর নির্ভর করে
- পুরো ইতিহাস জানার দরকার নেই

### ৩. ক্লোজড ফর্ম সলিউশন:
- যেকোনো t এ সরাসরি যাওয়া যায়
- ট্রেনিং এ এটা খুবই কাজে লাগে

---

## 📝 সারসংক্ষেপ

| বিষয় | সূত্র/মান |
|-------|-----------|
| এক ধাপ | q(xₜ\|xₜ₋₁) = 𝒩(√(1-βₜ)xₜ₋₁, βₜI) |
| সরাসরি | q(xₜ\|x₀) = 𝒩(√ᾱₜx₀, (1-ᾱₜ)I) |
| রিপ্যারাম | xₜ = √ᾱₜx₀ + √(1-ᾱₜ)ε |
| β রেঞ্জ | 0.0001 → 0.02 |
| T | সাধারণত 1000 |

---

## ➡️ পরবর্তী অধ্যায়
[রিভার্স প্রসেস (Reverse Process)](../04-reverse-process/README.md)

## ⬅️ আগের অধ্যায়
[গাণিতিক ভিত্তি (Math Foundations)](../02-math-foundations/README.md)
