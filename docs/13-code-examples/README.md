# 📘 অধ্যায় ১৩: কোড উদাহরণ (Code Examples)

## 🎯 সম্পূর্ণ কোড উদাহরণ

এই অধ্যায়ে ডিফিউশন মডেলের প্র্যাক্টিক্যাল কোড উদাহরণ দেওয়া হলো।

---

## 📦 ১. সেটআপ ও ইনস্টলেশন

### প্রয়োজনীয় লাইব্রেরি:

```bash
# মূল লাইব্রেরি
pip install torch torchvision
pip install diffusers transformers accelerate
pip install xformers  # মেমরি অপটিমাইজেশন

# অতিরিক্ত
pip install opencv-python pillow matplotlib
pip install safetensors  # দ্রুত মডেল লোডিং
```

### GPU চেক:

```python
import torch

print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
```

---

## 🖼️ ২. সিম্পল DDPM from Scratch

### সম্পূর্ণ DDPM ইমপ্লিমেন্টেশন:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# ============================================
# ১. হেল্পার ফাংশন
# ============================================

def linear_beta_schedule(timesteps, start=0.0001, end=0.02):
    """লিনিয়ার বিটা শিডিউল"""
    return torch.linspace(start, end, timesteps)

def get_index_from_list(vals, t, x_shape):
    """টেনসর থেকে সঠিক ইনডেক্স বের করুন"""
    batch_size = t.shape[0]
    out = vals.gather(-1, t.cpu())
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)

def forward_diffusion_sample(x_0, t, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod, device):
    """q(x_t | x_0) স্যাম্পল করুন"""
    noise = torch.randn_like(x_0)
    sqrt_alphas_cumprod_t = get_index_from_list(sqrt_alphas_cumprod, t, x_0.shape)
    sqrt_one_minus_alphas_cumprod_t = get_index_from_list(sqrt_one_minus_alphas_cumprod, t, x_0.shape)
    
    return sqrt_alphas_cumprod_t.to(device) * x_0.to(device) \
        + sqrt_one_minus_alphas_cumprod_t.to(device) * noise.to(device), noise.to(device)

# ============================================
# ২. UNet মডেল
# ============================================

class Block(nn.Module):
    """বেসিক কনভোলিউশন ব্লক"""
    def __init__(self, in_ch, out_ch, time_emb_dim, up=False):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        if up:
            self.conv1 = nn.Conv2d(2*in_ch, out_ch, 3, padding=1)
            self.transform = nn.ConvTranspose2d(out_ch, out_ch, 4, 2, 1)
        else:
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
            self.transform = nn.Conv2d(out_ch, out_ch, 4, 2, 1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bnorm1 = nn.BatchNorm2d(out_ch)
        self.bnorm2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()
        
    def forward(self, x, t):
        h = self.bnorm1(self.relu(self.conv1(x)))
        time_emb = self.relu(self.time_mlp(t))
        time_emb = time_emb[(...,) + (None,) * 2]
        h = h + time_emb
        h = self.bnorm2(self.relu(self.conv2(h)))
        return self.transform(h)


class SinusoidalPositionEmbeddings(nn.Module):
    """সাইনুসয়ডাল পজিশন এমবেডিং"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class SimpleUNet(nn.Module):
    """সিম্পল UNet"""
    def __init__(self, image_channels=1, down_channels=(64, 128, 256, 512), 
                 up_channels=(512, 256, 128, 64), time_emb_dim=32):
        super().__init__()
        
        # টাইম এমবেডিং
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.ReLU()
        )
        
        # ইনিশিয়াল কনভ
        self.conv0 = nn.Conv2d(image_channels, down_channels[0], 3, padding=1)
        
        # ডাউন
        self.downs = nn.ModuleList([
            Block(down_channels[i], down_channels[i+1], time_emb_dim)
            for i in range(len(down_channels)-1)
        ])
        
        # আপ
        self.ups = nn.ModuleList([
            Block(up_channels[i], up_channels[i+1], time_emb_dim, up=True)
            for i in range(len(up_channels)-1)
        ])
        
        # ফাইনাল কনভ
        self.output = nn.Conv2d(up_channels[-1], image_channels, 1)

    def forward(self, x, timestep):
        t = self.time_mlp(timestep)
        x = self.conv0(x)
        
        # Down path
        residuals = []
        for down in self.downs:
            x = down(x, t)
            residuals.append(x)
        
        # Up path
        for up in self.ups:
            residual = residuals.pop()
            x = torch.cat((x, residual), dim=1)
            x = up(x, t)
            
        return self.output(x)

# ============================================
# ৩. ট্রেনিং
# ============================================

def train_ddpm():
    # হাইপারপ্যারামিটার
    T = 300
    IMG_SIZE = 28
    BATCH_SIZE = 128
    EPOCHS = 10
    LR = 1e-3
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # শিডিউল
    betas = linear_beta_schedule(T)
    alphas = 1. - betas
    alphas_cumprod = torch.cumprod(alphas, axis=0)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)
    
    # ডেটালোডার (MNIST)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x * 2 - 1)  # [-1, 1]
    ])
    dataset = datasets.MNIST(root='./data', download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # মডেল
    model = SimpleUNet(image_channels=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    
    # ট্রেনিং লুপ
    for epoch in range(EPOCHS):
        for batch_idx, (images, _) in enumerate(dataloader):
            optimizer.zero_grad()
            
            images = images.to(device)
            t = torch.randint(0, T, (images.shape[0],), device=device).long()
            
            x_noisy, noise = forward_diffusion_sample(
                images, t, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod, device
            )
            
            noise_pred = model(x_noisy, t)
            loss = F.mse_loss(noise_pred, noise)
            
            loss.backward()
            optimizer.step()
            
            if batch_idx % 100 == 0:
                print(f"Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.4f}")
    
    return model

# ============================================
# ৪. স্যাম্পলিং
# ============================================

@torch.no_grad()
def sample_ddpm(model, T=300, img_size=28, device="cuda"):
    """DDPM স্যাম্পলিং"""
    betas = linear_beta_schedule(T).to(device)
    alphas = 1. - betas
    alphas_cumprod = torch.cumprod(alphas, axis=0)
    alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
    sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)
    posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
    
    # র‍্যান্ডম নয়েজ থেকে শুরু
    img = torch.randn((1, 1, img_size, img_size), device=device)
    
    for t in reversed(range(T)):
        t_tensor = torch.full((1,), t, device=device, dtype=torch.long)
        
        betas_t = betas[t]
        sqrt_one_minus_alphas_cumprod_t = sqrt_one_minus_alphas_cumprod[t]
        sqrt_recip_alphas_t = sqrt_recip_alphas[t]
        
        # নয়েজ প্রেডিক্ট
        noise_pred = model(img, t_tensor)
        
        # Mean ক্যালকুলেট
        model_mean = sqrt_recip_alphas_t * (
            img - betas_t * noise_pred / sqrt_one_minus_alphas_cumprod_t
        )
        
        if t > 0:
            noise = torch.randn_like(img)
            posterior_variance_t = posterior_variance[t]
            img = model_mean + torch.sqrt(posterior_variance_t) * noise
        else:
            img = model_mean
    
    return img


# রান
if __name__ == "__main__":
    model = train_ddpm()
    sample = sample_ddpm(model)
    
    # ভিজুয়ালাইজ
    plt.imshow(sample[0, 0].cpu().numpy(), cmap='gray')
    plt.title("Generated MNIST Digit")
    plt.savefig("generated_digit.png")
    plt.show()
```

---

## 🎨 ৩. Stable Diffusion ব্যবহার

### বেসিক Text-to-Image:

```python
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
import torch

# মডেল লোড
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    safety_checker=None  # NSFW চেকার বন্ধ (ঐচ্ছিক)
)
pipe.to("cuda")

# অপটিমাইজেশন
pipe.enable_xformers_memory_efficient_attention()
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

# জেনারেট
def generate_image(prompt, negative_prompt="", steps=25, guidance=7.5, seed=None):
    generator = torch.Generator("cuda").manual_seed(seed) if seed else None
    
    image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=steps,
        guidance_scale=guidance,
        generator=generator
    ).images[0]
    
    return image

# উদাহরণ
image = generate_image(
    prompt="a cozy cabin in snowy mountains, warm lights, evening",
    negative_prompt="blurry, low quality, ugly",
    seed=42
)
image.save("cabin.png")
```

### Batch Generation:

```python
def generate_batch(prompts, batch_size=4, **kwargs):
    """একসাথে অনেক ছবি"""
    images = pipe(
        prompt=prompts,
        **kwargs
    ).images
    return images

prompts = [
    "a red sports car",
    "a blue sports car",
    "a green sports car",
    "a yellow sports car"
]

images = generate_batch(prompts, num_inference_steps=25)
for i, img in enumerate(images):
    img.save(f"car_{i}.png")
```

---

## 🎭 ৪. ControlNet উদাহরণ

```python
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
from diffusers.utils import load_image
import cv2
import numpy as np
from PIL import Image

# Canny ControlNet
controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-canny",
    torch_dtype=torch.float16
)

pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    controlnet=controlnet,
    torch_dtype=torch.float16
)
pipe.to("cuda")

def canny_edge(image_path, low=100, high=200):
    """Canny এজ ডিটেকশন"""
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(image, low, high)
    edges = np.stack([edges] * 3, axis=-1)
    return Image.fromarray(edges)

# ব্যবহার
control_image = canny_edge("input.jpg")
output = pipe(
    prompt="a beautiful modern house, photorealistic",
    image=control_image,
    num_inference_steps=30,
    controlnet_conditioning_scale=1.0
).images[0]

output.save("controlled_output.png")
```

---

## 🔧 ৫. LoRA ট্রেনিং

```python
# accelerate config তৈরি করুন প্রথমে
# accelerate config

# ট্রেনিং স্ক্রিপ্ট
"""
accelerate launch train_text_to_image_lora.py \
  --pretrained_model_name_or_path="runwayml/stable-diffusion-v1-5" \
  --train_data_dir="./training_images" \
  --output_dir="./my_lora" \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --learning_rate=1e-4 \
  --lr_scheduler="cosine" \
  --max_train_steps=1000 \
  --validation_prompt="a photo in my_style" \
  --rank=4
"""

# LoRA লোড ও ব্যবহার
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16
)
pipe.to("cuda")

# LoRA ওয়েট লোড
pipe.load_lora_weights("./my_lora")

# জেনারেট
image = pipe("a landscape in my_style", num_inference_steps=30).images[0]
```

---

## 📊 ৬. মেট্রিক্স ক্যালকুলেশন

```python
import torch
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.inception import InceptionScore

# FID Score
fid = FrechetInceptionDistance(feature=2048)

# রিয়েল ইমেজ যোগ
for real_batch in real_dataloader:
    fid.update(real_batch, real=True)

# জেনারেটেড ইমেজ যোগ
for gen_batch in generated_dataloader:
    fid.update(gen_batch, real=False)

fid_score = fid.compute()
print(f"FID Score: {fid_score}")

# Inception Score
inception = InceptionScore()
for gen_batch in generated_dataloader:
    inception.update(gen_batch)

is_mean, is_std = inception.compute()
print(f"Inception Score: {is_mean:.2f} ± {is_std:.2f}")
```

---

## 🚀 ৭. প্রোডাকশন টিপস

```python
# ১. মডেল অপটিমাইজেশন
pipe.enable_xformers_memory_efficient_attention()
pipe.enable_attention_slicing()
pipe.enable_vae_slicing()

# ২. ব্যাচ প্রসেসিং
with torch.inference_mode():
    images = pipe(prompts, num_inference_steps=20).images

# ৩. সেভ/লোড অপটিমাইজেশন
pipe.save_pretrained("optimized_model", safe_serialization=True)

# ৪. মেমরি ক্লিয়ার
import gc
torch.cuda.empty_cache()
gc.collect()
```

---

## 📝 সম্পূর্ণ প্রজেক্ট স্ট্রাকচার

```
diffusion_project/
├── data/
│   ├── train/
│   └── val/
├── models/
│   ├── unet.py
│   └── vae.py
├── utils/
│   ├── scheduler.py
│   └── metrics.py
├── configs/
│   └── config.yaml
├── train.py
├── sample.py
└── requirements.txt
```

---

## 🎓 শেষ কথা

এই ডকুমেন্টেশন শেষ করার পর আপনি:
- ✅ ডিফিউশন মডেলের থিওরি বুঝতে পারবেন
- ✅ DDPM থেকে শুরু করে Stable Diffusion পর্যন্ত জানবেন
- ✅ নিজে কোড লিখতে ও মডেল ট্রেইন করতে পারবেন
- ✅ প্র্যাক্টিক্যাল অ্যাপ্লিকেশন তৈরি করতে পারবেন

**শুভকামনা! 🚀**

---

## ⬅️ আগের অধ্যায়
[অ্যাপ্লিকেশন](../12-applications/README.md)

## 🏠 মূল পাতা
[ডিফিউশন মডেল গাইড](../README.md)
