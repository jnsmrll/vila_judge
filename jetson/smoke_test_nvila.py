import time
from collections.abc import Callable

import PIL.Image
import torch

from jetson import nvila
from shared import config as cfg


def test_four_images(ask: Callable):
    prompt_id = "p004"
    prompt = "a photo of a fork and a knife"
    imgs = [
        PIL.Image.open(cfg.PATH_IMAGES / prompt_id / f"seed{s}.png").convert("RGB")
        for s in range(4)
    ]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    votes, answers = nvila.four_way_votes(ask, imgs, prompt)
    seconds = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated() // 2**20
    print(f"answers {answers} votes per seed {votes} {seconds:.1f}s peak={peak_mb} MB")


def test_nvila_main(img):
    ask, p_yes = nvila.load_general(cfg.GENERAL_MODEL)
    # yes/no questions with P(yes) - Judge A
    for query in [
        "Is there a dam in this image?",
        "Is there a cat in this image?",
        "Is there water in this image?",
        "Is there a bridge in this image?",
    ]:
        response, prob = p_yes(img, query)
        print(f"{query:35s} -> {response:5s} P(yes)={prob:.3f}")

    # several images in one prompt - Judge C
    response = ask(
        [
            "Image 1:",
            img,
            "Image 2:",
            img.rotate(180),
            "Which image is upside down? Answer with the number only.",
        ]
    )
    print("multi-image test ->", repr(response))

    test_four_images(ask)
    # print("GPU MB peak:", torch.cuda.max_memory_allocated() // 2**20)


def test_verifier(img):
    p_yes = nvila.load_verifier(cfg.VERIFIER_MODEL)
    prompts = [
        "a photo of a dam",
        "an aerial photo of a large concrete dam with a bridge",
        "a photo of a cat",
        "a bowl of fruit on a table",
    ]

    # Judge B
    for prompt in prompts:
        response, prob = p_yes(img, prompt)
        print(f"{prompt:35s} -> {response:5s} P(yes)={prob:.3f}")

    # print("GPU MB peak:", torch.cuda.max_memory_allocated() // 2**20)


if __name__ == "__main__":
    img = PIL.Image.open("test_images/hoover.jpg").convert("RGB")
    img.thumbnail((512, 512))  # Resize to at most 512x512

    print("=== General model (judges A and C)")
    test_nvila_main(img)
    nvila.free_gpu()
    torch.cuda.reset_peak_memory_stats()
    print("\n=== Verifier (judge B)")
    test_verifier(img)
    nvila.free_gpu()
