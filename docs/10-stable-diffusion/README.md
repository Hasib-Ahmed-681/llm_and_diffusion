# 📘 অধ্যায় ১০: Stable Diffusion

## 🎯 Stable Diffusion কী?

**Stable Diffusion** হলো সবচেয়ে জনপ্রিয় ওপেন-সোর্স টেক্সট-টু-ইমেজ মডেল। এটি Stability AI, Runway, এবং LMU Munich এর যৌথ প্রচেষ্টায় তৈরি।

### মূল বৈশিষ্ট্য:
- 🆓 ওপেন সোর্স
- 💻 কনজিউমার GPU তে চলে (8GB+ VRAM)
- 🎨 উচ্চমানের ছবি
- ⚡ দ্রুত জেনারেশন

---

## 🏗️ Stable Diffusion আর্কিটেকচার

### তিনটি মূল উপাদান:

```
┌─────────────────────────────────────────────────────────────┐
│                    Stable Diffusion                         │
│                                                             │
│  ┌─────────┐    ┌─────────────────┐    ┌───────────────┐  │
│  │  CLIP   │───►│  UNet Backbone  │◄───│     VAE       │  │
│  │ Text    │    │  (Denoising)    │    │  (Encoder/    │  │
│  │ Encoder │    │                 │    │   Decoder)    │  │
│  └─────────┘    └─────────────────┘    └───────────────┘  │
│       ↓               ↓    ↑                  ↓            │
│   Text Emb        Latent Space           Image Space      │
│                   (64×64×4)              (512×512×3)       │
└─────────────────────────────────────────────────────────────┘
```

---

## 📦 ১. VAE (Variational Autoencoder)

### ভূমিকা:
পিক্সেল স্পেস থেকে **Latent Space** এ এনকোড করে এবং উল্টো।

### সুবিধা:
- **8x কম্প্রেশন**: 512×512×3 → 64×64×4
- **কম মেমরি**: ল্যাটেন্ট স্পেসে ডিফিউশন
- **দ্রুত**: ছোট ইনপুটে কাজ

### কোড:

```python
from diffusers import AutoencoderKL

# VAE লোড
vae = AutoencoderKL.from_pretrained(
    "stabilityai/sd-vae-ft-mse"
)

# Encode: Image → Latent
def encode_image(image):
    """512×512×3 → 64×64×4"""
    with torch.no_grad():
        latent = vae.encode(image).latent_dist.sample()
        latent = latent * 0.18215  # scaling factor
    return latent

# Decode: Latent → Image
def decode_latent(latent):
    """64×64×4 → 512×512×3"""
    latent = latent / 0.18215
    with torch.no_grad():
        image = vae.decode(latent).sample
    return image
```

### VAE Loss:
```
L_VAE = L_reconstruction + β × L_KL

L_reconstruction = ||x - x̂||²
L_KL = KL(q(z|x) || N(0,1))
```

---

## 📝 ২. CLIP Text Encoder

### ভূমিকা:
টেক্সট প্রম্পটকে **এমবেডিং** এ রূপান্তর করে।

### মডেল:
- **CLIP ViT-L/14**: Stable Diffusion v1.x
- **OpenCLIP ViT-H/14**: Stable Diffusion v2.x
- **CLIP + OpenCLIP**: SDXL

### কোড:

```python
from transformers import CLIPTokenizer, CLIPTextModel

tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14")

def encode_prompt(prompt):
    """টেক্সট → এমবেডিং"""
    # টোকেনাইজ
    tokens = tokenizer(
        prompt,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt"
    )
    
    # এনকোড
    with torch.no_grad():
        text_embeddings = text_encoder(tokens.input_ids)[0]
    
    return text_embeddings  # [1, 77, 768]
```

### Prompt Engineering:

```python
# ভালো প্রম্পট উদাহরণ
prompt = """
a beautiful sunset over mountains, 
highly detailed, 
8k resolution, 
cinematic lighting, 
artstation trending
"""

# নেগেটিভ প্রম্পট
negative_prompt = """
blurry, low quality, 
deformed, ugly, 
bad anatomy, watermark
"""
```

---

## 🔄 ৩. UNet Backbone

### ভূমিকা:
ল্যাটেন্ট স্পেসে **ডিনয়েজিং** করে।

### আর্কিটেকচার:

```
Input Latent (64×64×4)
        ↓
[Time Embedding] ─────────────────────┐
        ↓                              │
[Down Block 1] ←──────────────────────┼── Skip Connection
        ↓                              │
[Down Block 2] ←──────────────────────┼── Skip Connection
        ↓                              │
[Down Block 3] ←──────────────────────┼── Skip Connection
        ↓                              │
[Mid Block] ← Attention + ResNet      │
        ↓                              │
[Up Block 1] + Skip ──────────────────┤
        ↓                              │
[Up Block 2] + Skip ──────────────────┤
        ↓                              │
[Up Block 3] + Skip ──────────────────┘
        ↓
Output Noise (64×64×4)
```

### Cross-Attention:
টেক্সট কন্ডিশনিং এর জন্য।

```python
# UNet ব্লকে Cross-Attention
class UNetBlock(nn.Module):
    def __init__(self, dim, context_dim):
        super().__init__()
        self.resnet = ResNetBlock(dim)
        self.self_attn = SelfAttention(dim)
        self.cross_attn = CrossAttention(dim, context_dim)
        self.ff = FeedForward(dim)
    
    def forward(self, x, t_emb, context):
        x = self.resnet(x, t_emb)
        x = self.self_attn(x) + x
        x = self.cross_attn(x, context) + x
        x = self.ff(x) + x
        return x
```

---

## 🐍 Diffusers দিয়ে Stable Diffusion

### ইনস্টলেশন:
```bash
pip install diffusers transformers accelerate
```

### সহজ ব্যবহার:

```python
from diffusers import StableDiffusionPipeline
import torch

# মডেল লোড
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16
)
pipe = pipe.to("cuda")

# ছবি জেনারেট
prompt = "a majestic lion in a forest, digital art"
image = pipe(
    prompt,
    num_inference_steps=50,
    guidance_scale=7.5
).images[0]

image.save("lion.png")
```

### অ্যাডভান্সড ব্যবহার:

```python
# নেগেটিভ প্রম্পট সহ
image = pipe(
    prompt="beautiful landscape",
    negative_prompt="blurry, low quality",
    num_inference_steps=50,
    guidance_scale=7.5,
    height=768,
    width=512,
    generator=torch.Generator("cuda").manual_seed(42)
).images[0]

# Image-to-Image
from diffusers import StableDiffusionImg2ImgPipeline

img2img_pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5"
)

init_image = load_image("input.png")
image = img2img_pipe(
    prompt="make it more colorful",
    image=init_image,
    strength=0.75
).images[0]

# Inpainting
from diffusers import StableDiffusionInpaintPipeline

inpaint_pipe = StableDiffusionInpaintPipeline.from_pretrained(
    "runwayml/stable-diffusion-inpainting"
)

image = inpaint_pipe(
    prompt="a cat sitting",
    image=init_image,
    mask_image=mask
).images[0]
```

---

## 📊 Stable Diffusion ভার্সন তুলনা

| ভার্সন | রেজোলিউশন | Text Encoder | বিশেষত্ব |
|--------|-----------|--------------|----------|
| SD 1.4 | 512×512 | CLIP ViT-L | প্রথম রিলিজ |
| SD 1.5 | 512×512 | CLIP ViT-L | উন্নত |
| SD 2.0 | 768×768 | OpenCLIP | নতুন আর্কিটেকচার |
| SD 2.1 | 768×768 | OpenCLIP | আরও উন্নত |
| SDXL | 1024×1024 | CLIP+OpenCLIP | সেরা কোয়ালিটি |

---

## ⚡ অপটিমাইজেশন

### ১. xFormers:
```python
pipe.enable_xformers_memory_efficient_attention()
```

### ২. Half Precision:
```python
pipe = pipe.to(torch_dtype=torch.float16)
```

### ৩. Attention Slicing:
```python
pipe.enable_attention_slicing()
```

### ৪. VAE Slicing:
```python
pipe.enable_vae_slicing()
```

### ৫. CPU Offload:
```python
pipe.enable_model_cpu_offload()
```

---

## 🎨 SDXL (Stable Diffusion XL)

### নতুন ফিচার:
- 1024×1024 রেজোলিউশন
- দুটি টেক্সট এনকোডার
- Refiner মডেল

### কোড:

```python
from diffusers import StableDiffusionXLPipeline

pipe = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=torch.float16
)

image = pipe(
    prompt="masterpiece, best quality, a fantasy castle",
    negative_prompt="low quality, blurry",
    num_inference_steps=30,
    guidance_scale=7.5
).images[0]
```

---

## 📝 সারসংক্ষেপ

| কম্পোনেন্ট | ভূমিকা | আউটপুট |
|------------|--------|--------|
| VAE Encoder | ইমেজ → ল্যাটেন্ট | 64×64×4 |
| CLIP | টেক্সট → এমবেডিং | 77×768 |
| UNet | ডিনয়েজিং | 64×64×4 |
| VAE Decoder | ল্যাটেন্ট → ইমেজ | 512×512×3 |

---

## ➡️ পরবর্তী অধ্যায়
[অ্যাডভান্সড টপিকস](../11-advanced-topics/README.md)

## ⬅️ আগের অধ্যায়
[কন্ডিশনাল জেনারেশন](../09-conditional-generation/README.md)
