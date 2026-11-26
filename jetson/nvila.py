import gc
import os

# grows memory in pieces which avoided OOM crash.
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from collections.abc import Callable

import torch
from transformers import AutoModel

GENERAL_MODEL: str = "Efficient-Large-Model/NVILA-Lite-2B-hf-preview"
VERIFIER_MODEL: str = "Efficient-Large-Model/NVILA-Lite-2B-Verifier"


def free_gpu():
    # Only one model fits in memory at a time. -> Crash otherwise
    gc.collect()
    torch.cuda.empty_cache()
    # print("GPU MB still in use after freeing:", torch.cuda.memory_allocated() // 2**20)


def _load(path: str):
    model = AutoModel.from_pretrained(
        path,
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    return model


def load_general(model_path: str = GENERAL_MODEL) -> tuple[Callable, Callable]:
    model = _load(model_path)
    # print("inner LLM:", type(model.llm).__name__)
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

    @torch.inference_mode()
    def ask(content) -> str:
        """Free-text answer. content is a list of strings and/or images."""
        text = model.generate_content(content)
        return text.split("assistant\n")[-1].strip()

    def p_yes(img, question) -> tuple[str, float]:
        """P(yes) for one yes/no question about one image (judge A)."""
        response = ask([img, question + " Answer with only yes or no."])
        p = torch.softmax(captured["first"], 0)
        py, pn = p[yes_ids].sum().item(), p[no_ids].sum().item()
        return response, py / (py + pn)

    return ask, p_yes


def load_verifier(model_path: str = VERIFIER_MODEL) -> Callable:
    model = _load(model_path)
    # Grab target token IDs
    yes_id = model.tokenizer.encode("yes", add_special_tokens=False)[0]
    no_id = model.tokenizer.encode("no", add_special_tokens=False)[0]

    @torch.inference_mode()
    def p_yes(img, prompt) -> tuple[str, float]:
        """P(yes) that img matches the whole prompt, using NVIDIA template for judge B."""
        query = (
            f"You are an AI assistant specializing in image analysis and ranking. Your task is to "
            f"analyze and compare image based on how well they match the given prompt. The given "
            f"prompt is:{prompt}. Please consider the prompt and the image to make a decision and "
            f"response directly with 'yes' or 'no'."
        )
        response, scores = model.generate_content([img, query])
        yes, no = float(scores[0][0, yes_id]), float(scores[0][0, no_id])
        prob_yes = torch.softmax(torch.tensor([yes, no]), 0)[0].item()
        return response, prob_yes

    return p_yes
