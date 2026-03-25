# 📘 অধ্যায় ১১: অ্যাডভান্সড টপিকস

## 🎯 উন্নত কৌশল ও প্রযুক্তি

এই অধ্যায়ে ডিফিউশন মডেলের সাম্প্রতিক উন্নত প্রযুক্তিগুলো শিখব।

---

## 🎛️ ১. ControlNet

### ControlNet কী?
ইমেজ জেনারেশনে **সূক্ষ্ম নিয়ন্ত্রণ** যোগ করে - এজ, পোজ, ডেপথ ম্যাপ ইত্যাদি দিয়ে।

### সমর্থিত কন্ডিশন:
- **Canny Edge**: প্রান্ত অনুসরণ
- **OpenPose**: মানুষের ভঙ্গি
- **Depth**: গভীরতা মানচিত্র
- **Segmentation**: সেগমেন্ট মাস্ক
- **Scribble**: হাতের আঁকা রেখা
- **Normal Map**: সারফেস নরমাল

### কোড:

```python
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
import cv2
import numpy as np

# ControlNet মডেল লোড
controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-canny"
)

pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    controlnet=controlnet
)

# Canny এজ বের করুন
def get_canny(image):
    image = np.array(image)
    image = cv2.Canny(image, 100, 200)
    image = image[:, :, None]
    image = np.concatenate([image, image, image], axis=2)
    return Image.fromarray(image)

# জেনারেট
canny_image = get_canny(input_image)
output = pipe(
    prompt="a beautiful house, high quality",
    image=canny_image,
    num_inference_steps=30
).images[0]
```

### Multi-ControlNet:

```python
from diffusers import MultiControlNetModel

controlnet = MultiControlNetModel.from_pretrained([
    "lllyasviel/sd-controlnet-canny",
    "lllyasviel/sd-controlnet-openpose"
])

output = pipe(
    prompt="a dancing person",
    image=[canny_image, pose_image],
    controlnet_conditioning_scale=[1.0, 0.8]
).images[0]
```

---

## 🔧 ২. LoRA (Low-Rank Adaptation)

### LoRA কী?
**কম প্যারামিটারে** মডেল ফাইন-টিউন করার কৌশল।

### মূল আইডিয়া:
```
W' = W + ΔW
ΔW = BA

যেখানে:
W: মূল ওয়েট [d × k]
B: [d × r] (r << d)
A: [r × k]
```

### সুবিধা:
- 💾 ছোট ফাইল সাইজ (কয়েক MB)
- ⚡ দ্রুত ট্রেনিং
- 🔄 সহজে swap/combine

### কোড:

```python
from diffusers import StableDiffusionPipeline
from peft import LoraConfig, get_peft_model

# LoRA ট্রেনিং
lora_config = LoraConfig(
    r=4,                    # rank
    lora_alpha=32,
    target_modules=["to_q", "to_v", "to_k", "to_out.0"],
    lora_dropout=0.05
)

# LoRA প্রয়োগ
unet = get_peft_model(unet, lora_config)

# ট্রেনিং
for batch in dataloader:
    loss = train_step(unet, batch)
    loss.backward()
    optimizer.step()

# LoRA সেভ
unet.save_pretrained("my_lora")

# LoRA লোড ও ব্যবহার
pipe.unet.load_attn_procs("my_lora")
image = pipe("prompt").images[0]
```

### একাধিক LoRA মার্জ:

```python
# দুটি LoRA মিশ্রণ
pipe.load_lora_weights("style_lora", adapter_name="style")
pipe.load_lora_weights("character_lora", adapter_name="character")

pipe.set_adapters(["style", "character"], adapter_weights=[0.7, 0.5])
```

---

## 🎨 ৩. Textual Inversion

### ধারণা:
নতুন কনসেপ্ট শেখাতে নতুন **টোকেন এমবেডিং** তৈরি করি।

### কোড:

```python
from diffusers import StableDiffusionPipeline

# শেখানো এমবেডিং লোড
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5"
)

# Textual Inversion এমবেডিং যোগ
pipe.load_textual_inversion(
    "sd-concepts-library/cat-toy",
    token="<cat-toy>"
)

# ব্যবহার
image = pipe("a <cat-toy> on a beach").images[0]
```

---

## 🖼️ ৪. DreamBooth

### ধারণা:
নির্দিষ্ট বিষয় (ব্যক্তি, বস্তু) শেখাতে **সম্পূর্ণ মডেল** ফাইন-টিউন।

### কোড:

```python
from diffusers import DiffusionPipeline
from diffusers.training_utils import cast_training_params

# DreamBooth ট্রেনিং
# ইনপুট: 3-5টি ছবি + identifier (যেমন "sks person")

accelerate launch train_dreambooth.py \
    --pretrained_model_name_or_path="runwayml/stable-diffusion-v1-5" \
    --instance_data_dir="./my_photos" \
    --output_dir="./dreambooth_model" \
    --instance_prompt="a photo of sks person" \
    --resolution=512 \
    --train_batch_size=1 \
    --gradient_accumulation_steps=1 \
    --learning_rate=5e-6 \
    --max_train_steps=400
```

### Class Preservation:
```python
# ক্লাস ইমেজ জেনারেট করে সংরক্ষণ
--with_prior_preservation \
--class_data_dir="./class_images" \
--class_prompt="a photo of person"
```

---

## 🎭 ৫. IP-Adapter

### ধারণা:
ইমেজ প্রম্পট দিয়ে স্টাইল/কন্টেন্ট ট্রান্সফার।

### কোড:

```python
from diffusers import StableDiffusionPipeline
from transformers import CLIPVisionModelWithProjection

# IP-Adapter লোড
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5"
)
pipe.load_ip_adapter(
    "h94/IP-Adapter",
    subfolder="models",
    weight_name="ip-adapter_sd15.bin"
)

# ইমেজ প্রম্পট দিয়ে জেনারেট
reference_image = load_image("style_reference.png")
output = pipe(
    prompt="a house in the forest",
    ip_adapter_image=reference_image,
    num_inference_steps=30
).images[0]
```

---

## ⚡ ৬. LCM (Latent Consistency Models)

### ধারণা:
**মাত্র 4 স্টেপে** ছবি জেনারেট!

### কোড:

```python
from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained(
    "SimianLuo/LCM_Dreamshaper_v7"
)

# মাত্র 4 স্টেপে!
image = pipe(
    prompt="a beautiful sunset",
    num_inference_steps=4,
    guidance_scale=1.0  # CFG off
).images[0]
```

### LCM-LoRA:
```python
# যেকোনো SD মডেলে LCM যোগ
pipe.load_lora_weights("latent-consistency/lcm-lora-sdv1-5")
pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)

image = pipe("prompt", num_inference_steps=4).images[0]
```

---

## 🎬 ৭. Video Diffusion

### AnimateDiff:
```python
from diffusers import AnimateDiffPipeline, MotionAdapter

adapter = MotionAdapter.from_pretrained(
    "guoyww/animatediff-motion-adapter-v1-5-2"
)
pipe = AnimateDiffPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    motion_adapter=adapter
)

frames = pipe(
    prompt="a cat walking",
    num_frames=16,
    num_inference_steps=25
).frames[0]

# GIF হিসেবে সেভ
export_to_gif(frames, "cat_walking.gif")
```

---

## 🔬 ৮. Diffusion Transformer (DiT)

### ধারণা:
UNet এর বদলে **Transformer** backbone।

### সুবিধা:
- স্কেলেবল
- ভালো কোয়ালিটি
- Sora, SD3 এ ব্যবহৃত

```python
# DiT Architecture (conceptual)
class DiTBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim)
        
        # Time + class conditioning via AdaLN
        self.adaLN = AdaLN(dim)
    
    def forward(self, x, c):
        # AdaLN conditioning
        shift, scale = self.adaLN(c)
        
        x = x + self.attn(self.norm1(x) * scale + shift)
        x = x + self.mlp(self.norm2(x) * scale + shift)
        return x
```

---

## 📊 টেকনিক তুলনা

| টেকনিক | ফাইল সাইজ | ট্রেনিং সময় | ব্যবহার |
|--------|-----------|-------------|---------|
| Full Fine-tune | ~5GB | দিন | সম্পূর্ণ কাস্টম |
| LoRA | ~50MB | ঘন্টা | স্টাইল/কনসেপ্ট |
| Textual Inversion | ~10KB | ঘন্টা | সিম্পল কনসেপ্ট |
| DreamBooth | ~5GB | ঘন্টা | নির্দিষ্ট বিষয় |
| ControlNet | ~1GB | দিন | স্ট্রাকচার কন্ট্রোল |

---

## ➡️ পরবর্তী অধ্যায়
[অ্যাপ্লিকেশন](../12-applications/README.md)

## ⬅️ আগের অধ্যায়
[Stable Diffusion](../10-stable-diffusion/README.md)
