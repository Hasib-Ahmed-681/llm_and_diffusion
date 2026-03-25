# 📘 অধ্যায় ৭: ট্রেনিং টেকনিক (Training Techniques)

## 🎯 ডিফিউশন মডেল ট্রেনিং

এই অধ্যায়ে আমরা শিখব কীভাবে একটি ডিফিউশন মডেল **সঠিকভাবে** ট্রেইন করতে হয়।

---

## 📐 লস ফাংশন বিস্তারিত

### ১. Simple Loss (L_simple):

```
L_simple = E_t,x₀,ε [|| ε - ε_θ(√ᾱₜx₀ + √(1-ᾱₜ)ε, t) ||²]
```

**সুবিধা**: সরল, কাজ করে  
**অসুবিধা**: সব টাইমস্টেপে সমান ওয়েট

### ২. Weighted Loss (L_vlb):

```
L_vlb = E_t [ wₜ × || ε - ε_θ ||² ]

যেখানে: wₜ = βₜ² / (2σₜ² × αₜ × (1-ᾱₜ))
```

### ৩. Hybrid Loss:

```
L_hybrid = L_simple + λ × L_vlb
```

### পাইথন কোড:

```python
def compute_loss(model, x_0, t, noise, loss_type='simple'):
    """
    বিভিন্ন ধরনের লস ক্যালকুলেট করুন
    """
    # নয়েজি ইমেজ
    sqrt_alpha = sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
    sqrt_one_minus = sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
    x_t = sqrt_alpha * x_0 + sqrt_one_minus * noise
    
    # প্রেডিকশন
    predicted = model(x_t, t)
    
    if loss_type == 'simple':
        # MSE
        loss = F.mse_loss(predicted, noise)
    
    elif loss_type == 'weighted':
        # Weighted by SNR
        snr = alphas_cumprod[t] / (1 - alphas_cumprod[t])
        weights = snr / (snr + 1)  # min-SNR weighting
        weights = weights.view(-1, 1, 1, 1)
        loss = (weights * (predicted - noise)**2).mean()
    
    elif loss_type == 'huber':
        # Huber loss (robust)
        loss = F.smooth_l1_loss(predicted, noise)
    
    return loss
```

---

## ⚙️ অপটিমাইজার সেটিংস

### Adam/AdamW:

```python
# সাধারণ সেটিংস
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,           # বা 2e-4
    betas=(0.9, 0.999),
    weight_decay=0.01,  # regularization
    eps=1e-8
)
```

### Learning Rate Schedule:

```python
# Cosine Annealing
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=num_epochs,
    eta_min=1e-6
)

# Warmup + Cosine
def get_lr_scheduler(optimizer, warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        else:
            progress = (step - warmup_steps) / (total_steps - warmup_steps)
            return 0.5 * (1 + math.cos(math.pi * progress))
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
```

---

## 📊 EMA (Exponential Moving Average)

### কেন EMA গুরুত্বপূর্ণ?
- স্মুদ ওয়েট → ভালো জেনারেশন
- ট্রেনিং ফ্লাকচুয়েশন কমায়

### ইমপ্লিমেন্টেশন:

```python
class EMA:
    """
    Exponential Moving Average of model weights
    """
    def __init__(self, model, decay=0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        # EMA ওয়েট ইনিশিয়ালাইজ
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        """প্রতি ট্রেনিং স্টেপে কল করুন"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_average = (
                    self.decay * self.shadow[name] + 
                    (1 - self.decay) * param.data
                )
                self.shadow[name] = new_average
    
    def apply_shadow(self):
        """ইনফারেন্সের আগে EMA ওয়েট ব্যবহার করুন"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]
    
    def restore(self):
        """আবার ট্রেনিং ওয়েট ফিরিয়ে আনুন"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]


# ব্যবহার
ema = EMA(model, decay=0.9999)

for batch in dataloader:
    # ট্রেনিং স্টেপ
    loss = train_step(batch)
    
    # EMA আপডেট
    ema.update()

# স্যাম্পলিং এর সময়
ema.apply_shadow()
samples = sample(model)
ema.restore()  # ট্রেনিং চালিয়ে যেতে চাইলে
```

---

## 🔧 হাইপারপ্যারামিটার

### সাধারণ সেটিংস (Stable Diffusion style):

| প্যারামিটার | মান | নোট |
|-------------|-----|-----|
| Batch Size | 256-2048 | GPU মেমরি অনুযায়ী |
| Learning Rate | 1e-4 | AdamW সাথে |
| EMA Decay | 0.9999 | খুবই গুরুত্বপূর্ণ |
| Warmup Steps | 10000 | বড় মডেলে বেশি |
| Total Steps | 400K-1M | ডেটাসেট সাইজ অনুযায়ী |
| Gradient Clip | 1.0 | স্ট্যাবিলিটির জন্য |

### DDPM অরিজিনাল সেটিংস:

| প্যারামিটার | CIFAR-10 | ImageNet |
|-------------|----------|----------|
| Batch Size | 128 | 256 |
| Learning Rate | 2e-4 | 1e-4 |
| Steps | 800K | 400K |
| T | 1000 | 4000 |

---

## 📈 ট্রেনিং ট্রিক্স

### ১. Mixed Precision Training:

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for batch in dataloader:
    optimizer.zero_grad()
    
    with autocast():
        loss = compute_loss(model, batch)
    
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    
    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    
    scaler.step(optimizer)
    scaler.update()
```

### ২. Gradient Accumulation:

```python
accumulation_steps = 4

for i, batch in enumerate(dataloader):
    loss = compute_loss(model, batch) / accumulation_steps
    loss.backward()
    
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

### ৩. Data Augmentation:

```python
transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])  # [-1, 1] range
])
```

### ৪. Multi-GPU Training:

```python
# DDP Setup
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

dist.init_process_group("nccl")
model = DDP(model, device_ids=[local_rank])
```

---

## 📊 মনিটরিং ও লগিং

### গুরুত্বপূর্ণ মেট্রিক্স:

```python
# Wandb/TensorBoard logging
def log_metrics(step, loss, lr, grad_norm):
    wandb.log({
        "train/loss": loss,
        "train/lr": lr,
        "train/grad_norm": grad_norm,
        "step": step
    })

# পিরিওডিক স্যাম্পল জেনারেট
if step % 5000 == 0:
    ema.apply_shadow()
    samples = sample(model, n=16)
    wandb.log({"samples": wandb.Image(grid)})
    ema.restore()
```

### চেকপয়েন্ট সেভ:

```python
def save_checkpoint(model, ema, optimizer, step, path):
    torch.save({
        'model': model.state_dict(),
        'ema': ema.shadow,
        'optimizer': optimizer.state_dict(),
        'step': step
    }, path)

# প্রতি 10K স্টেপে সেভ
if step % 10000 == 0:
    save_checkpoint(model, ema, optimizer, step, f"checkpoint_{step}.pt")
```

---

## 🔍 ডিবাগিং টিপস

### ১. লস এক্সপ্লোড করলে:
- Learning rate কমান
- Gradient clipping চালু করুন
- Warmup বাড়ান

### ২. লস ড্রপ না করলে:
- মডেল আর্কিটেকচার চেক করুন
- Time embedding ঠিকমতো যাচ্ছে কিনা দেখুন
- ডেটা নরমালাইজেশন চেক করুন

### ৩. স্যাম্পল খারাপ দেখালে:
- EMA ব্যবহার করছেন কিনা নিশ্চিত করুন
- আরও স্টেপ ট্রেইন করুন
- Variance schedule চেক করুন

---

## 📝 সম্পূর্ণ ট্রেনিং লুপ

```python
def train_diffusion(model, dataloader, config):
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    scheduler = get_lr_scheduler(optimizer, config.warmup, config.total_steps)
    ema = EMA(model, decay=config.ema_decay)
    scaler = GradScaler()
    
    step = 0
    for epoch in range(config.epochs):
        for batch in dataloader:
            x_0 = batch[0].to(config.device)
            
            # র‍্যান্ডম t
            t = torch.randint(0, config.timesteps, (x_0.shape[0],), device=config.device)
            noise = torch.randn_like(x_0)
            
            # Mixed precision forward
            with autocast():
                loss = compute_loss(model, x_0, t, noise)
            
            # Backward
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            
            # Gradient clip
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            # Update
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update()
            
            # Log
            if step % 100 == 0:
                print(f"Step {step}, Loss: {loss.item():.4f}")
            
            # Sample
            if step % 5000 == 0:
                generate_samples(model, ema, step)
            
            # Save
            if step % 10000 == 0:
                save_checkpoint(model, ema, optimizer, step, f"ckpt_{step}.pt")
            
            step += 1
    
    return model, ema
```

---

## ➡️ পরবর্তী অধ্যায়
[স্যাম্পলিং মেথড (Sampling Methods)](../08-sampling/README.md)

## ⬅️ আগের অধ্যায়
[স্কোর-বেইজড মডেল](../06-score-based-models/README.md)
