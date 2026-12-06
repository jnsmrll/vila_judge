import argparse
import json
import time

import PIL.Image

from jetson import clip_judge, nvila
from shared import config as cfg


def load_prompts(mode: str | None = None) -> list[dict]:
    if mode:
        path = cfg.PATH_PROMPTS_DEMO
    else:
        path = cfg.PATH_PROMPTS
    with open(path) as f:
        prompts = [json.loads(line) for line in f if line.strip()]
    return prompts


def load_images(prompt_id: str) -> list:
    return [
        PIL.Image.open(cfg.PATH_IMAGES / prompt_id / f"seed{seed}.png").convert("RGB")
        for seed in cfg.SD_SEEDS
    ]


def done() -> set:
    """(judge, id) pairs completed and saved"""
    if not cfg.PATH_SCORES.exists():
        return set()
    with cfg.PATH_SCORES.open() as f:
        return {(row["judge"], row["id"]) for row in map(json.loads, f)}


def save(row: dict):
    with cfg.PATH_SCORES.open("a") as f:
        f.write(json.dumps(row) + "\n")


def judge_a(prompts):
    _, p_yes = nvila.load_general()
    finished = done()
    for prompt in prompts:
        if ("A", prompt["id"]) in finished:
            continue
        imgs = load_images(prompt["id"])
        t0 = time.perf_counter()
        scores = [[p_yes(img, q)[1] for q in prompt["questions"]] for img in imgs]
        secs = time.perf_counter() - t0
        save(
            {"judge": "A", "id": prompt["id"], "scores": scores, "secs": round(secs, 2)}
        )
        print("A", prompt["id"], f"{secs:.2f}s")


def judge_b(prompts):
    p_yes = nvila.load_verifier()
    finished = done()
    for prompt in prompts:
        if ("B", prompt["id"]) in finished:
            continue
        imgs = load_images(prompt["id"])
        t0 = time.perf_counter()
        scores = [p_yes(img, prompt["prompt"])[1] for img in imgs]
        secs = time.perf_counter() - t0
        save(
            {"judge": "B", "id": prompt["id"], "scores": scores, "secs": round(secs, 2)}
        )
        print("B", prompt["id"], f"{secs:.2f}s")


def judge_c(prompts):
    ask, _ = nvila.load_general()
    finished = done()
    for prompt in prompts:
        if ("C", prompt["id"]) in finished:
            continue
        imgs = load_images(prompt["id"])
        t0 = time.perf_counter()
        votes, answers = nvila.four_way_votes(ask, imgs, prompt["prompt"])
        secs = time.perf_counter() - t0
        save(
            {
                "judge": "C",
                "id": prompt["id"],
                "scores": votes,
                "answers": answers,
                "secs": round(secs, 2),
            }
        )
        print("C", prompt["id"], f"{secs:.2f}s")


def judge_d(prompts):
    score = clip_judge.load_clip()
    finished = done()
    for prompt in prompts:
        if ("D", prompt["id"]) in finished:
            continue
        imgs = load_images(prompt["id"])
        t0 = time.perf_counter()
        scores = [score(img, prompt["prompt"]) for img in imgs]
        secs = time.perf_counter() - t0
        save(
            {"judge": "D", "id": prompt["id"], "scores": scores, "secs": round(secs, 2)}
        )
        print("D", prompt["id"], f"{secs:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        nargs="?",
        choices=["demo"],
        help="Optional mode (pass 'demo' to run demo paths)",
    )
    args = parser.parse_args()
    cfg.PATH_SCORES.parent.mkdir(exist_ok=True)
    prompts = load_prompts(args.mode)

    judge_a(prompts)
    nvila.free_gpu()

    judge_c(prompts)
    nvila.free_gpu()

    judge_b(prompts)
    nvila.free_gpu()

    judge_d(prompts)
    nvila.free_gpu()


# python -m jetson.judge demo
