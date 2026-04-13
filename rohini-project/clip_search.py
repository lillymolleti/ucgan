import torch
import torch.nn.functional as F
from torchvision.utils import save_image
from transformers import CLIPProcessor, CLIPModel
from main3 import Generator
import os

# -----------------------
# Config
# -----------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NZ = 100
NUM_SAMPLES = 3000     # increase for better results
TOP_K = 5              # number of images to save

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------
# Load Generator
# -----------------------
print("Loading GAN...")
G = Generator(nz=NZ).to(DEVICE)
G.load_state_dict(torch.load("EMA_G_epoch100.pth", map_location=DEVICE))
G.eval()

# -----------------------
# Load CLIP
# -----------------------
print("Loading CLIP...")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# -----------------------
# Input Text
# -----------------------
text_prompt = input("Enter description: ")

inputs = processor(text=[text_prompt], return_tensors="pt").to(DEVICE)
text_features = clip_model.get_text_features(**inputs)
text_features = F.normalize(text_features, dim=-1)

# -----------------------
# Search Best Images
# -----------------------
best_scores = []
best_images = []

print("Searching...")

with torch.no_grad():
    for i in range(NUM_SAMPLES):

        z = torch.randn(1, NZ, 1, 1, device=DEVICE)

        img = G(z)
        img = (img * 0.5 + 0.5).clamp(0, 1)

        clip_inputs = processor(images=img.squeeze().cpu(), return_tensors="pt").to(DEVICE)

        image_features = clip_model.get_image_features(**clip_inputs)
        image_features = F.normalize(image_features, dim=-1)

        score = (text_features @ image_features.T).item()

        # store top-k
        if len(best_scores) < TOP_K:
            best_scores.append(score)
            best_images.append(img)
        else:
            min_idx = best_scores.index(min(best_scores))
            if score > best_scores[min_idx]:
                best_scores[min_idx] = score
                best_images[min_idx] = img

        if i % 200 == 0:
            print(f"Processed {i}/{NUM_SAMPLES}")

# -----------------------
# Save Results
# -----------------------
print("Saving results...")

for i, img in enumerate(best_images):
    save_image(img, os.path.join(OUTPUT_DIR, f"result_{i}.png"))

print("✅ Done! Check 'outputs/' folder.")                             