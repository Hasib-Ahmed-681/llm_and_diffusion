# 📘 অধ্যায় ৯: কন্ডিশনাল জেনারেশন

## 🎯 কন্ডিশনাল জেনারেশন কী?

**কন্ডিশনাল জেনারেশন** মানে কোনো শর্ত বা নির্দেশনা অনুযায়ী ছবি তৈরি করা।

### উদাহরণ:
- **Text → Image**: "একটি সুন্দর সূর্যাস্ত" → 🌅
- **Class Label**: "বিড়াল" → 🐱
- **Image → Image**: স্কেচ → রঙিন ছবি

---

## 📐 মূল সূত্র

### আনকন্ডিশনাল:
```
p(x) = ∫ p(xₜ) × ∏ p_θ(xₜ₋₁|xₜ) dt
```

### কন্ডিশনাল:
```
p(x|c) = ∫ p(xₜ) × ∏ p_θ(xₜ₋₁|xₜ, c) dt
```

যেখানে `c` = condition (টেক্সট, ক্লাস, ইমেজ, ইত্যাদি)

---

## 🎯 Classifier Guidance

### আইডিয়া:
একটি আলাদা **ক্লাসিফায়ার** ব্যবহার করে জেনারেশন গাইড করি।

### গাণিতিক ফর্মুলা:
```
∇ₓ log p(x|c) = ∇ₓ log p(x) + ∇ₓ log p(c|x)
```

**স্কোর সংশোধন:**
```
s̃(xₜ, t) = s(xₜ, t) + γ × ∇ₓ log p(c|xₜ)
```

যেখানে:
- `s(xₜ, t)`: মূল স্কোর (ডিফিউশন মডেল)
- `∇ₓ log p(c|x)`: ক্লাসিফায়ার গ্র্যাডিয়েন্ট
- `γ`: গাইডেন্স স্কেল

### কোড:

```python
def classifier_guided_sample(diffusion_model, classifier, class_label, 
                            guidance_scale=1.0, shape=(1, 3, 64, 64)):
    """
    Classifier Guidance Sampling
    """
    x = torch.randn(shape)
    
    for t in reversed(range(timesteps)):
        t_batch = torch.full((shape[0],), t)
        
        # ডিফিউশন স্কোর
        with torch.no_grad():
            noise_pred = diffusion_model(x, t_batch)
        
        # ক্লাসিফায়ার গ্র্যাডিয়েন্ট
        x.requires_grad_(True)
        logits = classifier(x, t_batch)
        log_prob = F.log_softmax(logits, dim=-1)
        class_log_prob = log_prob[:, class_label]
        grad = torch.autograd.grad(class_log_prob.sum(), x)[0]
        x.requires_grad_(False)
        
        # গাইডেড স্কোর
        noise_pred = noise_pred - guidance_scale * torch.sqrt(1 - alphas_cumprod[t]) * grad
        
        # DDPM/DDIM স্টেপ
        x = reverse_step(x, t, noise_pred)
    
    return x
```

### সমস্যা:
- আলাদা ক্লাসিফায়ার ট্রেইন করতে হয়
- নয়েজি ইনপুটে ক্লাসিফায়ার ট্রেইন করা কঠিন

---

## ⭐ Classifier-Free Guidance (CFG)

### আইডিয়া:
ক্লাসিফায়ার ছাড়াই গাইডেন্স! একই মডেল কন্ডিশনাল ও আনকন্ডিশনাল দুটোই শেখে।

### ট্রেনিং:
```
কিছু সময় c দিয়ে ট্রেইন: ε_θ(xₜ, t, c)
কিছু সময় c = ∅ (null/empty) দিয়ে: ε_θ(xₜ, t, ∅)
```

### ইনফারেন্স:
```
ε̃ = ε_θ(xₜ, t, ∅) + w × [ε_θ(xₜ, t, c) - ε_θ(xₜ, t, ∅)]
  = (1 - w) × ε_uncond + w × ε_cond
```

### Guidance Scale (w):
- **w = 1**: শুধু কন্ডিশনাল (দুর্বল)
- **w = 7-15**: সাধারণ মান (ভালো ব্যালেন্স)
- **w > 15**: অতিরিক্ত গাইডেন্স (স্যাচুরেটেড)

### কোড:

```python
class CFGDiffusion:
    def __init__(self, model, null_token):
        self.model = model
        self.null_token = null_token
    
    @torch.no_grad()
    def sample(self, prompt_emb, guidance_scale=7.5, steps=50):
        """
        CFG Sampling
        """
        batch_size = prompt_emb.shape[0]
        
        # Null embedding
        null_emb = self.null_token.expand(batch_size, -1, -1)
        
        # র‍্যান্ডম শুরু
        x = torch.randn(batch_size, 4, 64, 64)
        
        for t in reversed(range(steps)):
            t_batch = torch.full((batch_size,), t)
            
            # Unconditioned prediction
            noise_uncond = self.model(x, t_batch, null_emb)
            
            # Conditioned prediction
            noise_cond = self.model(x, t_batch, prompt_emb)
            
            # CFG
            noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
            
            # DDIM step
            x = ddim_step(x, t, noise_pred)
        
        return x


# ট্রেনিং (10-20% সময় null condition)
def train_step_cfg(model, x_0, condition, null_prob=0.1):
    # র‍্যান্ডমলি condition drop
    mask = torch.rand(x_0.shape[0]) < null_prob
    condition[mask] = null_token
    
    # নরমাল ট্রেনিং
    t = torch.randint(0, timesteps, (x_0.shape[0],))
    noise = torch.randn_like(x_0)
    x_t = q_sample(x_0, t, noise)
    
    predicted = model(x_t, t, condition)
    loss = F.mse_loss(predicted, noise)
    
    return loss
```

---

## 📝 Text Conditioning (Text-to-Image)

### টেক্সট এনকোডার:
সাধারণত **CLIP** বা **T5** ব্যবহার করা হয়।

```python
from transformers import CLIPTextModel, CLIPTokenizer

# CLIP টেক্সট এনকোডার
tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14")

def encode_text(prompt):
    tokens = tokenizer(
        prompt,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt"
    )
    
    with torch.no_grad():
        embeddings = text_encoder(tokens.input_ids)[0]
    
    return embeddings
```

### Cross-Attention:

UNet এ টেক্সট এমবেডিং Cross-Attention দিয়ে ইনজেক্ট করা হয়:

```python
class CrossAttention(nn.Module):
    def __init__(self, dim, context_dim, heads=8):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(context_dim, dim)
        self.to_v = nn.Linear(context_dim, dim)
        self.to_out = nn.Linear(dim, dim)
    
    def forward(self, x, context):
        """
        x: [B, HW, C] - ইমেজ ফিচার
        context: [B, L, D] - টেক্সট এমবেডিং
        """
        b, n, _ = x.shape
        h = self.heads
        
        q = self.to_q(x)
        k = self.to_k(context)
        v = self.to_v(context)
        
        # Reshape for multi-head
        q = q.view(b, n, h, -1).transpose(1, 2)
        k = k.view(b, -1, h, -1).transpose(1, 2)
        v = v.view(b, -1, h, -1).transpose(1, 2)
        
        # Attention
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(b, n, -1)
        
        return self.to_out(out)
```

---

## 🖼️ Image Conditioning

### ১. Image-to-Image (SDEdit):

```python
def img2img(model, init_image, prompt, strength=0.75):
    """
    ইমেজ থেকে ইমেজ
    strength: কতটুকু পরিবর্তন (0=কম, 1=সম্পূর্ণ)
    """
    # শুরুর টাইমস্টেপ
    start_t = int(timesteps * strength)
    
    # ইনিশিয়াল ইমেজে নয়েজ যোগ
    noise = torch.randn_like(init_image)
    x_t = q_sample(init_image, start_t, noise)
    
    # বাকি স্টেপ ডিনয়েজ
    for t in reversed(range(start_t)):
        x_t = reverse_step(model, x_t, t, prompt)
    
    return x_t
```

### ২. Inpainting:

```python
def inpaint(model, image, mask, prompt):
    """
    মাস্ক করা অংশ ফিল করুন
    """
    for t in reversed(range(timesteps)):
        # প্রেডিক্ট করুন
        noise_pred = model(x_t, t, prompt)
        x_pred = reverse_step(x_t, t, noise_pred)
        
        # মাস্ক অনুযায়ী মিশ্রণ
        # মাস্ক=1 যেখানে: জেনারেট করুন
        # মাস্ক=0 যেখানে: অরিজিনাল রাখুন
        x_t = mask * x_pred + (1 - mask) * q_sample(image, t)
    
    return x_t
```

---

## 🎨 ControlNet

### আইডিয়া:
অতিরিক্ত কন্ট্রোল সিগন্যাল (edge, pose, depth) দিয়ে জেনারেশন নিয়ন্ত্রণ।

### আর্কিটেকচার:
```
ইনপুট কন্ডিশন (edge/pose/depth)
        ↓
[ControlNet Encoder] ← SD UNet এর কপি
        ↓
    Zero Conv
        ↓
[SD UNet] ← মূল মডেল (frozen)
        ↓
    আউটপুট
```

### কোড কনসেপ্ট:

```python
class ControlNet(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        # Base model freeze করা
        self.base_model = base_model
        for p in self.base_model.parameters():
            p.requires_grad = False
        
        # ControlNet (base model এর কপি)
        self.control_model = copy.deepcopy(base_model.encoder)
        
        # Zero convolutions
        self.zero_convs = nn.ModuleList([
            nn.Conv2d(c, c, 1) for c in channel_list
        ])
        # Initialize to zero
        for zc in self.zero_convs:
            nn.init.zeros_(zc.weight)
            nn.init.zeros_(zc.bias)
    
    def forward(self, x, t, text_emb, control_image):
        # Control features
        control_features = self.control_model(control_image)
        
        # Zero conv
        control_features = [zc(f) for zc, f in zip(self.zero_convs, control_features)]
        
        # Add to base model
        return self.base_model(x, t, text_emb, control_features)
```

---

## 📊 তুলনা

| মেথড | সুবিধা | অসুবিধা |
|------|--------|---------|
| Classifier Guidance | সহজ ধারণা | আলাদা ক্লাসিফায়ার লাগে |
| CFG | কোনো এক্সট্রা মডেল নেই | ২x ফরওয়ার্ড পাস |
| ControlNet | সূক্ষ্ম নিয়ন্ত্রণ | এক্সট্রা ট্রেনিং লাগে |

---

## ➡️ পরবর্তী অধ্যায়
[Stable Diffusion](../10-stable-diffusion/README.md)

## ⬅️ আগের অধ্যায়
[স্যাম্পলিং মেথড](../08-sampling/README.md)
