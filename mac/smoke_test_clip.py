# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "transformers>=5", "pillow"]
# ///
# Judge D (baseline): CLIPScore
import time

import PIL.Image
import torch
from transformers import CLIPModel, CLIPProcessor

MODEL_ID = "openai/clip-vit-base-patch32"

# Same prompts as Judge B
PROMPTS = [
    "a photo of a dam",
    "an aerial photo of a large concrete dam with a bridge",
    "a photo of a cat",
    "a bowl of fruit on a table",
]


def load_clip():
    model = CLIPModel.from_pretrained(MODEL_ID).to("cpu")
    model.eval()
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    return model, processor


@torch.inference_mode()
def clip_scores(model, processor, img, prompts):
    image_inputs = processor(images=img, return_tensors="pt")
    text_inputs = processor(text=prompts, return_tensors="pt", padding=True)

    # .pooler_output is projected embedding
    image_emb = model.get_image_features(**image_inputs).pooler_output  # (1, 512)
    text_emb = model.get_text_features(**text_inputs).pooler_output  # (n_prompts, 512)

    # Divide by own length to compare directions
    image_emb = image_emb / image_emb.norm(dim=-1, keepdim=True)
    text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)

    # One score per prompt like the other judges
    return (text_emb @ image_emb.T).squeeze(1).tolist()


if __name__ == "__main__":
    img = PIL.Image.open("test_images/hoover.jpg").convert("RGB")
    img.thumbnail((512, 512))

    t0 = time.perf_counter()
    model, processor = load_clip()
    t1 = time.perf_counter()
    scores = clip_scores(model, processor, img, PROMPTS)
    t2 = time.perf_counter()

    print("=== CLIPScore (judge D)")
    for prompt, score in zip(PROMPTS, scores):
        print(f"{prompt[:45]:45s} -> cos={score:.3f}")
    print(f"\nload time:    {t1 - t0:.2f} s")
    print(f"scoring time: {t2 - t1:.2f} s")
