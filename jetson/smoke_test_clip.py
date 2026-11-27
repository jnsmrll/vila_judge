# Judge D: CLIPScore
import PIL.Image

from jetson.clip_judge import load_clip

# Same prompts as Judge B
PROMPTS = [
    "a photo of a dam",
    "an aerial photo of a large concrete dam with a bridge",
    "a photo of a cat",
    "a bowl of fruit on a table",
]


if __name__ == "__main__":
    img = PIL.Image.open("test_images/hoover.jpg").convert("RGB")
    img.thumbnail((512, 512))

    score = load_clip()

    print("=== CLIPScore (judge D)")
    for prompt in PROMPTS:
        print(f"{prompt[:45]:45s} -> cos={score(img, prompt):.3f}")
