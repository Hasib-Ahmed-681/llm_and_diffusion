# 📘 অধ্যায় ১২: অ্যাপ্লিকেশন (Applications)

## 🎯 ডিফিউশন মডেলের ব্যবহারিক প্রয়োগ

ডিফিউশন মডেল বিভিন্ন ক্ষেত্রে ব্যবহৃত হচ্ছে। এই অধ্যায়ে জনপ্রিয় অ্যাপ্লিকেশনগুলো শিখব।

---

## 🖼️ ১. Text-to-Image Generation

### সবচেয়ে জনপ্রিয় অ্যাপ্লিকেশন!

```python
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0"
)

# বাংলা প্রম্পট (ইংরেজিতে অনুবাদ করে)
prompts = {
    "সূর্যাস্ত": "beautiful sunset over mountains, golden hour, 8k",
    "বাঘ": "majestic Bengal tiger in forest, wildlife photography",
    "ঢাকা": "streets of Dhaka city, vibrant colors, street photography"
}

image = pipe(prompts["সূর্যাস্ত"], num_inference_steps=30).images[0]
```

### জনপ্রিয় সার্ভিস:
- **Midjourney**: সেরা আর্ট কোয়ালিটি
- **DALL-E 3**: OpenAI এর মডেল
- **Stable Diffusion**: ওপেন সোর্স
- **Adobe Firefly**: কমার্শিয়াল সেফ

---

## 🎨 ২. Image-to-Image Translation

### স্টাইল ট্রান্সফার:

```python
from diffusers import StableDiffusionImg2ImgPipeline

pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5"
)

# ছবি স্টাইলাইজ করুন
input_image = load_image("photo.jpg")
styled = pipe(
    prompt="oil painting style, Van Gogh",
    image=input_image,
    strength=0.6,  # 0.0 = কোনো পরিবর্তন নয়, 1.0 = সম্পূর্ণ নতুন
    num_inference_steps=30
).images[0]
```

### স্কেচ থেকে ছবি:

```python
# ControlNet দিয়ে
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel

controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-scribble"
)

sketch = load_image("my_sketch.png")
result = pipe(
    prompt="a cute cat, detailed fur, studio lighting",
    image=sketch,
    num_inference_steps=30
).images[0]
```

---

## 🔧 ৩. Inpainting (ছবি সম্পাদনা)

### অবজেক্ট রিমুভ/রিপ্লেস:

```python
from diffusers import StableDiffusionInpaintPipeline

pipe = StableDiffusionInpaintPipeline.from_pretrained(
    "runwayml/stable-diffusion-inpainting"
)

# মাস্ক তৈরি (সাদা = সম্পাদনা করতে চাই)
# কালো = অপরিবর্তিত রাখতে চাই
image = load_image("room.jpg")
mask = load_image("mask.png")  # সোফার উপর মাস্ক

# সোফা পরিবর্তন
new_room = pipe(
    prompt="a red leather sofa",
    image=image,
    mask_image=mask,
    num_inference_steps=30
).images[0]
```

### Object Removal:
```python
# শুধু প্রম্পট ছাড়া (বা সাধারণ প্রম্পট)
clean_image = pipe(
    prompt="clean background, seamless",
    image=image,
    mask_image=object_mask
).images[0]
```

---

## 📈 ৪. Super Resolution (আপস্কেলিং)

### ছোট ছবি বড় করুন:

```python
from diffusers import StableDiffusionUpscalePipeline

pipe = StableDiffusionUpscalePipeline.from_pretrained(
    "stabilityai/stable-diffusion-x4-upscaler"
)

# 128x128 → 512x512
low_res = load_image("small_image.jpg")
high_res = pipe(
    prompt="high quality, detailed",
    image=low_res,
    num_inference_steps=30
).images[0]
```

### Real-ESRGAN (Non-diffusion but popular):
```python
# আলট্রা ফাস্ট আপস্কেলিং
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer

upscaler = RealESRGANer(scale=4, model_path="RealESRGAN_x4plus.pth")
output, _ = upscaler.enhance(input_image)
```

---

## 👤 ৫. Face Generation & Editing

### Face Restoration:
```python
# GFPGAN / CodeFormer
from gfpgan import GFPGANer

restorer = GFPGANer(model_path='GFPGANv1.4.pth')
restored_face = restorer.enhance(degraded_face)
```

### Face Swap/Edit with IP-Adapter:
```python
pipe.load_ip_adapter("h94/IP-Adapter-FaceID")

# রেফারেন্স ফেস দিয়ে জেনারেট
result = pipe(
    prompt="a person in business suit",
    ip_adapter_image=reference_face
).images[0]
```

---

## 🎬 ৬. Video Generation

### টেক্সট থেকে ভিডিও:

```python
from diffusers import AnimateDiffPipeline

pipe = AnimateDiffPipeline.from_pretrained("...")

frames = pipe(
    prompt="a cat playing with a ball, smooth motion",
    num_frames=16,
    num_inference_steps=25
).frames[0]

# ভিডিও সেভ
export_to_video(frames, "cat_video.mp4")
```

### জনপ্রিয় ভিডিও মডেল:
- **Sora** (OpenAI)
- **Gen-2** (Runway)
- **Pika Labs**
- **Stable Video Diffusion**

---

## 🎵 ৭. Audio Generation

### টেক্সট থেকে অডিও:

```python
from audiocraft.models import MusicGen

# মিউজিক জেনারেট
model = MusicGen.get_pretrained('facebook/musicgen-small')
wav = model.generate(
    descriptions=["happy upbeat electronic music"],
    duration=8
)

# সেভ
torchaudio.save('music.wav', wav[0], sample_rate=32000)
```

### Text-to-Speech:
```python
from bark import generate_audio, SAMPLE_RATE

audio = generate_audio("Hello, this is generated speech!")
```

---

## 🏥 ৮. Medical Imaging

### MRI/CT স্ক্যান উন্নতি:

```python
# Medical image enhancement
# সিনথেটিক ডেটা জেনারেশন
# Anomaly detection

# উদাহরণ: নয়েজি MRI থেকে ক্লিন MRI
denoised_mri = medical_diffusion_model(noisy_mri)
```

### ব্যবহার:
- ডায়াগনস্টিক সহায়তা
- ডেটা অগমেন্টেশন
- ইমেজ রিকনস্ট্রাকশন

---

## 🎮 ৯. Gaming & 3D

### টেক্সচার জেনারেশন:
```python
# গেম অ্যাসেটের জন্য টেক্সচার
texture = pipe(
    prompt="seamless brick wall texture, tileable",
    num_inference_steps=30
).images[0]
```

### 3D Model Generation:
```python
# Point-E / Shap-E (OpenAI)
from shap_e.diffusion.sample import sample_latents

# টেক্সট থেকে 3D মডেল
latents = sample_latents(
    batch_size=1,
    model=model,
    diffusion=diffusion,
    guidance_scale=15.0,
    prompt="a chair",
)

# PLY/OBJ এ এক্সপোর্ট
decode_to_mesh(latents[0]).write_ply("chair.ply")
```

---

## 📱 ১০. Real-World Applications

### ই-কমার্স:
- প্রোডাক্ট ফটোগ্রাফি
- ভার্চুয়াল ট্রাই-অন
- ব্যাকগ্রাউন্ড রিপ্লেস

### মার্কেটিং:
- সোশ্যাল মিডিয়া কন্টেন্ট
- বিজ্ঞাপন ক্রিয়েটিভ
- ব্র্যান্ডিং ম্যাটেরিয়াল

### শিক্ষা:
- ইলাস্ট্রেশন তৈরি
- কনসেপ্ট ভিজুয়ালাইজেশন
- ইন্টারেক্টিভ কন্টেন্ট

### আর্কিটেকচার:
- ইন্টেরিয়র ডিজাইন
- বিল্ডিং ভিজুয়ালাইজেশন
- ল্যান্ডস্কেপ ডিজাইন

---

## 🛠️ প্র্যাক্টিক্যাল টিপস

### ১. প্রম্পট ইঞ্জিনিয়ারিং:
```python
# ভালো প্রম্পট
prompt = """
a cozy cafe interior, 
warm lighting, wooden furniture,
plants, books, 
high quality, detailed, 8k,
professional photography
"""

# খারাপ প্রম্পট
bad_prompt = "cafe"  # অতি সংক্ষিপ্ত
```

### ২. নেগেটিভ প্রম্পট:
```python
negative = """
blurry, low quality, pixelated,
deformed, ugly, bad anatomy,
watermark, text, logo
"""
```

### ৩. সিড ফিক্সিং:
```python
# একই আউটপুট পেতে
generator = torch.Generator().manual_seed(42)
image = pipe(prompt, generator=generator).images[0]
```

---

## 📊 অ্যাপ্লিকেশন সামারি

| অ্যাপ্লিকেশন | জনপ্রিয়তা | কঠিনতা | ব্যবহার |
|-------------|-----------|--------|--------|
| Text-to-Image | ⭐⭐⭐⭐⭐ | সহজ | সবার জন্য |
| Image-to-Image | ⭐⭐⭐⭐ | মাঝারি | এডিটিং |
| Inpainting | ⭐⭐⭐⭐ | মাঝারি | ফটো এডিট |
| Super Resolution | ⭐⭐⭐ | সহজ | ছবি উন্নতি |
| Video | ⭐⭐⭐ | কঠিন | কন্টেন্ট |
| 3D | ⭐⭐ | কঠিন | গেমিং/ডিজাইন |

---

## ➡️ পরবর্তী অধ্যায়
[কোড উদাহরণ](../13-code-examples/README.md)

## ⬅️ আগের অধ্যায়
[অ্যাডভান্সড টপিকস](../11-advanced-topics/README.md)
