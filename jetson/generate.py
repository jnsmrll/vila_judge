import json
import subprocess
import time
from pathlib import Path

PATH_SD = Path.home() / "stable-diffusion.cpp/build/bin/sd-cli"
PATH_MODEL = Path.home() / "models/sd/v1-5-pruned-emaonly.safetensors"
PATH_PROMPTS: Path = Path("data/demo_prompts.jsonl")
PATH_OUT = Path("data/images")

MODEL_SEEDS = range(4)  # 0,1,2,3
MODEL_STEPS = 20
MODEL_CFG = 7.5
MODEL_SAMPLER = "euler_a"
MODEL_OUTSIZE = 512


if __name__ == "__main__":
    # Read prompts from JSONL file
    with open(PATH_PROMPTS) as f:
        prompts = [json.loads(line) for line in f if line.strip()]

    # Generate images for each prompt and seed
    for prompt in prompts:
        prompt_text = prompt["prompt"]
        prompt_id = prompt["id"]
        out_dir = PATH_OUT / prompt_id
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"Generating images for prompt {prompt_id}: {prompt_text}")
        for seed in MODEL_SEEDS:
            out_file = out_dir / f"seed{seed}.png"
            if out_file.exists():
                print(f"Skipping existing file: {out_file}")
                continue
            tmp_file = out_file.with_suffix(".tmp.png")
            cmd = [
                str(PATH_SD),
                "--model",
                str(PATH_MODEL),
                "--prompt",
                prompt_text,
                "--output",
                str(tmp_file),
                "--height",
                str(MODEL_OUTSIZE),
                "--width",
                str(MODEL_OUTSIZE),
                "--seed",
                str(seed),
                "--steps",
                str(MODEL_STEPS),
                "--cfg-scale",
                str(MODEL_CFG),
                "--sampling-method",
                MODEL_SAMPLER,
            ]
            print("Running command:", " ".join(cmd))
            start_time = time.time()
            subprocess.run(cmd, check=True)
            tmp_file.replace(out_file)
            elapsed_time = time.time() - start_time
            print(f"Generated image saved to {out_file} in {elapsed_time:.2f} seconds")
