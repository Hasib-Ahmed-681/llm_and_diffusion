# 📘 অধ্যায় ৮: স্যাম্পলিং মেথড (Sampling Methods)

## 🎯 সমস্যা: DDPM ধীর!

DDPM এ ১০০০ ধাপ লাগে একটা ছবি বানাতে। এটা অনেক ধীর!

### সমাধান: দ্রুত স্যাম্পলিং পদ্ধতি

---

## 🚀 DDIM (Denoising Diffusion Implicit Models)

### মূল আইডিয়া:
DDPM থেকে র‍্যান্ডম নয়েজ বাদ দিলে **ডিটারমিনিস্টিক** স্যাম্পলিং পাই।

### DDIM আপডেট রুল:

```
xₜ₋₁ = √ᾱₜ₋₁ × (xₜ - √(1-ᾱₜ) × ε_θ) / √ᾱₜ + √(1-ᾱₜ₋₁-σₜ²) × ε_θ + σₜ × zₜ
```

যেখানে:
- **σₜ = 0**: সম্পূর্ণ ডিটারমিনিস্টিক (DDIM)
- **σₜ = √(β̃ₜ)**: স্টোকাস্টিক (DDPM এর মতো)

### সুবিধা:
- কম ধাপে স্যাম্পলিং (১০-৫০ ধাপ)
- একই নয়েজ থেকে একই আউটপুট
- ইনভার্সন সম্ভব

### পাইথন কোড:

```python
@torch.no_grad()
def ddim_sample(model, shape, timesteps=50, eta=0.0, device='cuda'):
    """
    DDIM Sampling
    
    Args:
        timesteps: কত ধাপে স্যাম্পল নিতে চান
        eta: 0 = ডিটারমিনিস্টিক, 1 = DDPM-like
    """
    # টাইমস্টেপ সিকোয়েন্স (skip করে)
    total_steps = 1000
    skip = total_steps // timesteps
    seq = list(range(0, total_steps, skip))
    seq_next = [-1] + seq[:-1]
    
    # আলফা বার
    alphas_cumprod = get_alphas_cumprod(total_steps).to(device)
    
    # র‍্যান্ডম শুরু
    x = torch.randn(shape, device=device)
    
    for i, j in zip(reversed(seq), reversed(seq_next)):
        t = torch.full((shape[0],), i, device=device, dtype=torch.long)
        
        # নয়েজ প্রেডিক্ট
        predicted_noise = model(x, t)
        
        # DDIM প্যারামিটার
        alpha = alphas_cumprod[i]
        alpha_prev = alphas_cumprod[j] if j >= 0 else torch.tensor(1.0)
        
        # x₀ প্রেডিক্ট
        x0_pred = (x - torch.sqrt(1 - alpha) * predicted_noise) / torch.sqrt(alpha)
        
        # Sigma for stochasticity
        sigma = eta * torch.sqrt((1 - alpha_prev) / (1 - alpha)) * torch.sqrt(1 - alpha / alpha_prev)
        
        # Direction pointing to xₜ
        dir_xt = torch.sqrt(1 - alpha_prev - sigma**2) * predicted_noise
        
        # DDIM আপডেট
        if j >= 0:
            noise = torch.randn_like(x) if eta > 0 else 0
            x = torch.sqrt(alpha_prev) * x0_pred + dir_xt + sigma * noise
        else:
            x = x0_pred
    
    return x
```

---

## ⚡ DPM-Solver

### আরও দ্রুত!

DPM-Solver ডিফিউশনকে ODE হিসেবে সলভ করে:

```
dx/dt = f(x, t)
```

### DPM-Solver++:

```python
def dpm_solver_sample(model, shape, steps=20, device='cuda'):
    """
    DPM-Solver++ (2nd order)
    মাত্র ২০ স্টেপে ভালো কোয়ালিটি!
    """
    # ... implementation
    pass
```

### তুলনা:

| মেথড | ধাপ | কোয়ালিটি | গতি |
|------|-----|----------|------|
| DDPM | 1000 | ⭐⭐⭐⭐⭐ | ধীর |
| DDIM | 50 | ⭐⭐⭐⭐ | মাঝারি |
| DPM-Solver | 20 | ⭐⭐⭐⭐⭐ | দ্রুত |

---

## 🔄 Ancestral Sampling

### স্টোকাস্টিক DDPM:

প্রতি ধাপে র‍্যান্ডম নয়েজ যোগ করে।

```python
@torch.no_grad()
def ancestral_sample(model, shape, device='cuda'):
    """
    DDPM-style ancestral sampling
    """
    timesteps = 1000
    betas = torch.linspace(0.0001, 0.02, timesteps).to(device)
    alphas = 1 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    
    x = torch.randn(shape, device=device)
    
    for t in reversed(range(timesteps)):
        t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)
        
        # Model prediction
        noise_pred = model(x, t_batch)
        
        # Coefficients
        alpha = alphas[t]
        alpha_bar = alphas_cumprod[t]
        alpha_bar_prev = alphas_cumprod[t-1] if t > 0 else torch.tensor(1.0)
        
        # Posterior mean
        beta = betas[t]
        mean = (1 / torch.sqrt(alpha)) * (x - beta / torch.sqrt(1 - alpha_bar) * noise_pred)
        
        # Add noise
        if t > 0:
            var = beta * (1 - alpha_bar_prev) / (1 - alpha_bar)
            noise = torch.randn_like(x)
            x = mean + torch.sqrt(var) * noise
        else:
            x = mean
    
    return x
```

---

## 🎨 Classifier-Free Guidance স্যাম্পলিং

### আইডিয়া:
কন্ডিশনাল ও আনকন্ডিশনাল প্রেডিকশন মিশিয়ে ভালো ফলাফল।

```
ε̃ = ε_uncond + w × (ε_cond - ε_uncond)
  = (1 - w) × ε_uncond + w × ε_cond
```

যেখানে `w` = guidance scale (সাধারণত 7.5)

### কোড:

```python
@torch.no_grad()
def cfg_sample(model, prompt_embedding, shape, guidance_scale=7.5, steps=50):
    """
    Classifier-Free Guidance Sampling
    """
    # Empty/null embedding
    null_embedding = get_null_embedding()
    
    x = torch.randn(shape)
    
    for t in timesteps:
        # দুইবার ফরওয়ার্ড পাস
        noise_uncond = model(x, t, null_embedding)
        noise_cond = model(x, t, prompt_embedding)
        
        # গাইডেন্স প্রয়োগ
        noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
        
        # DDIM স্টেপ
        x = ddim_step(x, t, noise_pred)
    
    return x
```

---

## 🔧 Sampling Tricks

### ১. Thresholding:

```python
def dynamic_thresholding(x0_pred, percentile=0.995):
    """
    Imagen থেকে: ক্লিপিং এর বদলে ডায়নামিক স্কেলিং
    """
    s = torch.quantile(torch.abs(x0_pred), percentile)
    s = max(s, 1.0)
    return torch.clamp(x0_pred, -s, s) / s
```

### ২. Rescale CFG:

```python
def rescale_cfg(noise_cond, noise_uncond, guidance_scale, rescale=0.7):
    """
    CFG-rescale: ওভারস্যাচুরেশন কমায়
    """
    noise_cfg = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
    
    # Rescale
    std_pos = torch.std(noise_cond)
    std_cfg = torch.std(noise_cfg)
    
    noise_rescaled = noise_cfg * (std_pos / std_cfg) * rescale + noise_cfg * (1 - rescale)
    
    return noise_rescaled
```

### ৩. Karras Noise Schedule:

```python
def karras_schedule(n_steps, sigma_min=0.002, sigma_max=80, rho=7):
    """
    Karras et al. noise schedule
    """
    ramp = torch.linspace(0, 1, n_steps)
    min_inv_rho = sigma_min ** (1 / rho)
    max_inv_rho = sigma_max ** (1 / rho)
    sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho
    return sigmas
```

---

## 📊 স্যাম্পলিং মেথড তুলনা

### FID Scores (ImageNet 256x256):

| মেথড | ধাপ | FID ↓ |
|------|-----|-------|
| DDPM | 1000 | 3.17 |
| DDIM | 100 | 4.67 |
| DDIM | 50 | 6.84 |
| DPM-Solver | 25 | 3.24 |
| DPM-Solver++ | 10 | 4.70 |

### গতি তুলনা (A100 GPU):

| মেথড | সময়/ইমেজ |
|------|-----------|
| DDPM 1000 | ~15s |
| DDIM 50 | ~0.75s |
| DPM-Solver 20 | ~0.3s |

---

## 🎯 কোন মেথড কখন ব্যবহার করবেন?

### ১. প্রোডাকশন/দ্রুত:
- DPM-Solver++ (10-25 স্টেপ)
- DDIM (20-50 স্টেপ)

### ২. সর্বোচ্চ কোয়ালিটি:
- DDPM (250-1000 স্টেপ)
- Ancestral + CFG

### ৩. ইমেজ ইনভার্সন:
- DDIM (ডিটারমিনিস্টিক, eta=0)

### ৪. বৈচিত্র্য চাই:
- Ancestral (স্টোকাস্টিক)

---

## 📝 সারসংক্ষেপ

| মেথড | ধরন | ধাপ | বিশেষত্ব |
|------|-----|-----|----------|
| DDPM | স্টোকাস্টিক | 1000 | মূল পদ্ধতি |
| DDIM | ডিটারমিনিস্টিক | 10-100 | দ্রুত, ইনভার্সিবল |
| DPM-Solver | ODE | 10-25 | সবচেয়ে দ্রুত |
| Ancestral | স্টোকাস্টিক | 20-50 | বৈচিত্র্যপূর্ণ |

---

## ➡️ পরবর্তী অধ্যায়
[কন্ডিশনাল জেনারেশন](../09-conditional-generation/README.md)

## ⬅️ আগের অধ্যায়
[ট্রেনিং টেকনিক](../07-training/README.md)
