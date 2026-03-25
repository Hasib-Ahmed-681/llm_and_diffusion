# 📘 অধ্যায় ৪: রিভার্স ডিফিউশন প্রসেস

## 🎯 রিভার্স প্রসেস কী?

রিভার্স প্রসেস হলো ফরওয়ার্ড প্রসেসের **উল্টো** - আমরা নয়েজ থেকে পরিষ্কার ছবি তৈরি করি।

```
সম্পূর্ণ নয়েজ (xₜ) → কম নয়েজ → আরও কম → ... → পরিষ্কার ছবি (x₀)
```

**এটাই আসল "জাদু"!** - একটি নিউরাল নেটওয়ার্ক শেখে কীভাবে নয়েজ সরাতে হয়।

---

## 🤔 মূল সমস্যা

### আমরা চাই:
```
q(xₜ₋₁ | xₜ) = ?
```

### সমস্যা:
এই ডিস্ট্রিবিউশন সরাসরি জানা সম্ভব নয়! কারণ এটা **পুরো ডেটাসেটের** উপর নির্ভর করে।

### সমাধান:
একটি নিউরাল নেটওয়ার্ক দিয়ে **অনুমান** করি:
```
p_θ(xₜ₋₁ | xₜ) ≈ q(xₜ₋₁ | xₜ)
```

---

## 📐 গাণিতিক সংজ্ঞা

### রিভার্স প্রসেস মডেল:

```
p_θ(xₜ₋₁ | xₜ) = 𝒩(xₜ₋₁; μ_θ(xₜ, t), Σ_θ(xₜ, t))
```

যেখানে:
- **μ_θ**: নিউরাল নেটওয়ার্ক দ্বারা প্রেডিক্টেড মিন
- **Σ_θ**: নিউরাল নেটওয়ার্ক দ্বারা প্রেডিক্টেড ভ্যারিয়েন্স (বা ফিক্সড)
- **θ**: নেটওয়ার্কের প্যারামিটার

### সম্পূর্ণ রিভার্স চেইন:
```
p_θ(x₀:ₜ) = p(xₜ) × ∏(t=T to 1) p_θ(xₜ₋₁ | xₜ)

যেখানে p(xₜ) = 𝒩(0, I)
```

---

## 🔑 গুরুত্বপূর্ণ আবিষ্কার

### Posterior যখন x₀ জানা থাকে:

যদি আমরা x₀ জানি, তাহলে **সঠিক** রিভার্স ডিস্ট্রিবিউশন ক্যালকুলেট করা যায়!

```
q(xₜ₋₁ | xₜ, x₀) = 𝒩(xₜ₋₁; μ̃ₜ(xₜ, x₀), β̃ₜ × I)
```

### Posterior Mean:
```
μ̃ₜ(xₜ, x₀) = (√ᾱₜ₋₁ × βₜ)/(1-ᾱₜ) × x₀ + (√αₜ × (1-ᾱₜ₋₁))/(1-ᾱₜ) × xₜ
```

### Posterior Variance:
```
β̃ₜ = (1-ᾱₜ₋₁)/(1-ᾱₜ) × βₜ
```

---

## 💡 কী প্রেডিক্ট করবে নেটওয়ার্ক?

### তিনটি অপশন আছে:

#### ১. নয়েজ প্রেডিকশন (ε-prediction) ⭐ সবচেয়ে জনপ্রিয়
```
নেটওয়ার্ক ε_θ(xₜ, t) প্রেডিক্ট করে

তারপর x₀ বের করি:
x̂₀ = (xₜ - √(1-ᾱₜ) × ε_θ) / √ᾱₜ
```

#### ২. x₀ প্রেডিকশন (x₀-prediction)
```
সরাসরি x̂₀ = f_θ(xₜ, t) প্রেডিক্ট করে
```

#### ৩. v-prediction
```
v = √ᾱₜ × ε - √(1-ᾱₜ) × x₀
```

### কেন ε-prediction ভালো?
- ট্রেনিং স্থিতিশীল
- সব টাইমস্টেপে সমান স্কেল
- গবেষণায় প্রমাণিত

---

## 🧮 Mean Parameterization

### ε থেকে μ বের করা:

যদি নেটওয়ার্ক ε_θ(xₜ, t) প্রেডিক্ট করে:

```
μ_θ(xₜ, t) = 1/√αₜ × (xₜ - βₜ/√(1-ᾱₜ) × ε_θ(xₜ, t))
```

### ডেরিভেশন:
```
আমরা জানি: xₜ = √ᾱₜ × x₀ + √(1-ᾱₜ) × ε

তাই: x₀ = (xₜ - √(1-ᾱₜ) × ε) / √ᾱₜ

এটা posterior mean এ বসালে μ_θ পাই
```

---

## 🐍 পাইথন কোড

### রিভার্স প্রসেস ইমপ্লিমেন্টেশন:

```python
import torch
import torch.nn as nn

class ReverseDiffusion:
    def __init__(self, model, timesteps=1000, beta_start=0.0001, beta_end=0.02):
        self.model = model
        self.timesteps = timesteps
        
        # শিডিউল
        self.betas = torch.linspace(beta_start, beta_end, timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([
            torch.tensor([1.0]), 
            self.alphas_cumprod[:-1]
        ])
        
        # রিভার্স প্রসেসের জন্য
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
        # Posterior variance
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / 
            (1.0 - self.alphas_cumprod)
        )
    
    @torch.no_grad()
    def p_sample(self, x_t, t):
        """
        একটি রিভার্স ধাপ: xₜ থেকে xₜ₋₁
        """
        # নয়েজ প্রেডিক্ট করুন
        predicted_noise = self.model(x_t, t)
        
        # প্যারামিটার নিন
        beta_t = self.betas[t]
        sqrt_one_minus_alpha_cumprod = self.sqrt_one_minus_alphas_cumprod[t]
        sqrt_recip_alpha = self.sqrt_recip_alphas[t]
        
        # Mean ক্যালকুলেট করুন
        # μ_θ = 1/√αₜ × (xₜ - βₜ/√(1-ᾱₜ) × ε_θ)
        model_mean = sqrt_recip_alpha * (
            x_t - beta_t / sqrt_one_minus_alpha_cumprod * predicted_noise
        )
        
        if t == 0:
            return model_mean
        else:
            # নয়েজ যোগ করুন
            posterior_var = self.posterior_variance[t]
            noise = torch.randn_like(x_t)
            return model_mean + torch.sqrt(posterior_var) * noise
    
    @torch.no_grad()
    def sample(self, shape, device='cuda'):
        """
        সম্পূর্ণ স্যাম্পলিং: নয়েজ থেকে ছবি
        """
        # র‍্যান্ডম নয়েজ থেকে শুরু
        x = torch.randn(shape, device=device)
        
        # রিভার্স প্রসেস
        for t in reversed(range(self.timesteps)):
            t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)
            x = self.p_sample(x, t_batch)
        
        return x


# সাধারণ UNet মডেল (ছোট উদাহরণ)
class SimpleUNet(nn.Module):
    def __init__(self, channels=3):
        super().__init__()
        self.time_embed = nn.Embedding(1000, 256)
        
        self.down = nn.Sequential(
            nn.Conv2d(channels, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
        )
        
        self.up = nn.Sequential(
            nn.Conv2d(128 + 256, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, channels, 3, padding=1),
        )
    
    def forward(self, x, t):
        # টাইম এমবেডিং
        t_emb = self.time_embed(t)
        t_emb = t_emb.view(t_emb.shape[0], -1, 1, 1)
        t_emb = t_emb.expand(-1, -1, x.shape[2], x.shape[3])
        
        # ডাউন
        h = self.down(x)
        
        # টাইম কন্ডিশনিং
        h = torch.cat([h, t_emb], dim=1)
        
        # আপ
        return self.up(h)


# ব্যবহার
model = SimpleUNet()
reverse = ReverseDiffusion(model, timesteps=1000)

# স্যাম্পল জেনারেট
samples = reverse.sample(shape=(4, 3, 64, 64))
print(f"Generated samples: {samples.shape}")
```

---

## 📊 স্যাম্পলিং প্রসেস ভিজুয়ালাইজেশন

```
t=1000   t=750    t=500    t=250    t=0
[⚪⚪⚪] → [🌫🌫🌫] → [🌫🌫] → [🖼️+🌫] → [🖼️]
 নয়েজ     কিছু      আরও      প্রায়    পরিষ্কার
         স্ট্রাকচার  পরিষ্কার   পরিষ্কার   ছবি
```

---

## 🎯 গুরুত্বপূর্ণ পয়েন্ট

### ১. স্টোকাস্টিক vs ডিটারমিনিস্টিক:
- **DDPM**: প্রতি ধাপে র‍্যান্ডম নয়েজ যোগ (স্টোকাস্টিক)
- **DDIM**: নয়েজ ছাড়া (ডিটারমিনিস্টিক)

### ২. ধাপের সংখ্যা:
- বেশি ধাপ = ভালো কোয়ালিটি, ধীর
- কম ধাপ = দ্রুত, কোয়ালিটি কম

### ৩. Variance:
- **Fixed**: β̃ₜ বা βₜ ব্যবহার
- **Learned**: নেটওয়ার্ক শেখে

---

## 📝 সারসংক্ষেপ

| বিষয় | সূত্র |
|-------|-------|
| রিভার্স | p_θ(xₜ₋₁\|xₜ) = 𝒩(μ_θ, Σ_θ) |
| Mean | μ_θ = 1/√αₜ × (xₜ - βₜ/√(1-ᾱₜ) × ε_θ) |
| Posterior Var | β̃ₜ = (1-ᾱₜ₋₁)/(1-ᾱₜ) × βₜ |
| Starting | xₜ ~ 𝒩(0, I) |
| নেটওয়ার্ক | ε_θ(xₜ, t) নয়েজ প্রেডিক্ট করে |

---

## ➡️ পরবর্তী অধ্যায়
[DDPM (Denoising Diffusion Probabilistic Models)](../05-ddpm/README.md)

## ⬅️ আগের অধ্যায়
[ফরওয়ার্ড প্রসেস (Forward Process)](../03-forward-process/README.md)
