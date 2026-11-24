import gc
import os

# grows memory in pieces which avoided OOM crash.
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import PIL.Image
import torch
from transformers import AutoModel


def free_gpu():
    # Only one model fits in memory at a time. -> Crash otherwise
    gc.collect()
    torch.cuda.empty_cache()
    # print("GPU MB still in use after freeing:", torch.cuda.memory_allocated() // 2**20)


def test_nvila_main(img):
    model = AutoModel.from_pretrained(
        "Efficient-Large-Model/NVILA-Lite-2B-hf-preview",
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    print("inner LLM:", type(model.llm).__name__)

    # Wrap the inner LLM's generate() so it also hands back the scores
    # Qwen 2 is generating answer text on model.llm.generate
    captured = {}
    _orig = model.llm.generate

    def _generate_with_scores(*args, **kwargs):
        kwargs.update(output_scores=True, return_dict_in_generate=True)
        out = _orig(*args, **kwargs)
        captured["first"] = out.scores[0][0].float()  # logits 1st token
        return out.sequences

    model.llm.generate = _generate_with_scores  # Swap in the wrapper (Monkey Patch)

    tokenizer = model.tokenizer
    yes_ids = [
        tokenizer.encode("Yes", add_special_tokens=False)[0],
        tokenizer.encode("yes", add_special_tokens=False)[0],
    ]
    no_ids = [
        tokenizer.encode("No", add_special_tokens=False)[0],
        tokenizer.encode("no", add_special_tokens=False)[0],
    ]

    # Cut away 'noise' in return
    def answer(text):
        return text.split("assistant\n")[-1].strip()

    @torch.inference_mode()
    def ask(content):
        response = answer(model.generate_content(content))
        p = torch.softmax(captured["first"], 0)
        py, pn = p[yes_ids].sum().item(), p[no_ids].sum().item()
        return response, py / (py + pn)

    # yes/no questions with P(yes) - Judge A
    for query in [
        "Is there a dam in this image?",
        "Is there a cat in this image?",
        "Is there water in this image?",
        "Is there a bridge in this image?",
    ]:
        response, prob = ask([img, query + " Answer with only yes or no."])
        print(f"{query:35s} -> {response:5s} P(yes)={prob:.3f}")

    # several images in one prompt - Judge C
    response, _ = ask(
        [
            "Image 1:",
            img,
            "Image 2:",
            img.rotate(180),
            "Which image is upside down? Answer with the number only.",
        ]
    )
    print("multi-image test ->", repr(response))
    # print("GPU MB peak:", torch.cuda.max_memory_allocated() // 2**20)


def test_verifier(img):
    model = AutoModel.from_pretrained(
        "Efficient-Large-Model/NVILA-Lite-2B-Verifier",
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    # Grab target token IDs
    yes_id = model.tokenizer.encode("yes", add_special_tokens=False)[0]
    no_id = model.tokenizer.encode("no", add_special_tokens=False)[0]

    prompts = [
        "a photo of a dam",
        "an aerial photo of a large concrete dam with a bridge",
        "a photo of a cat",
        "a bowl of fruit on a table",
    ]

    # Judge B
    for prompt in prompts:
        query = (
            f"You are an AI assistant specializing in image analysis and ranking. Your task is to "
            f"analyze and compare image based on how well they match the given prompt. The given "
            f"prompt is:{prompt}. Please consider the prompt and the image to make a decision and "
            f"response directly with 'yes' or 'no'."
        )
        with torch.inference_mode():
            response, scores = model.generate_content([img, query])
        yes, no = float(scores[0][0, yes_id]), float(scores[0][0, no_id])
        prob_yes = torch.softmax(torch.tensor([yes, no]), 0)[0].item()
        print(
            f"{prompt[:45]:45s} -> {response:3s}  yes={yes:6.2f}  no={no:6.2f}  P(yes)={prob_yes:.3f}"
        )
    # print("GPU MB peak:", torch.cuda.max_memory_allocated() // 2**20)


if __name__ == "__main__":
    img = PIL.Image.open("test_images/hoover.jpg").convert("RGB")
    img.thumbnail((512, 512))  # Resize to at most 512x512

    print("=== General model (judges A and C)")
    test_nvila_main(img)
    free_gpu()
    torch.cuda.reset_peak_memory_stats()
    print("\n=== Verifier (judge B)")
    test_verifier(img)
    free_gpu()
