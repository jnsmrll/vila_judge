import os
from collections.abc import Callable

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch
from transformers import CLIPModel, CLIPProcessor

CLIP_MODEL: str = "openai/clip-vit-base-patch32"


def load_clip(model_path=CLIP_MODEL) -> Callable:
    model = CLIPModel.from_pretrained(model_path).to("cuda")
    model.eval()
    processor = CLIPProcessor.from_pretrained(model_path)

    @torch.inference_mode()
    def score(img, prompt) -> float:
        """Cosine similarity between an image and a prompt. (Judge D)"""
        image_inputs = processor(images=img, return_tensors="pt").to("cuda")
        text_inputs = processor(text=prompt, return_tensors="pt", padding=True).to(
            "cuda"
        )

        image_emb = model.get_image_features(**image_inputs)  # (1, 512)
        text_emb = model.get_text_features(**text_inputs)  # (n_prompts, 512)

        # Divide by own length to compare directions
        image_emb = image_emb / image_emb.norm(dim=-1, keepdim=True)
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)

        # One score per prompt like the other judges
        return (text_emb @ image_emb.T).item()

    return score
