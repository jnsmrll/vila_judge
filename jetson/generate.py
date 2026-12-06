import argparse
import json
import subprocess
import time

from shared import config as cfg

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        nargs="?",
        choices=["demo"],
        help="Optional mode (pass 'demo' to run demo paths)",
    )
    args = parser.parse_args()
    # Read prompts from JSONL file

    with open(cfg.PATH_PROMPTS) as f:
        prompts = [json.loads(line) for line in f if line.strip()]
    if args.mode == "demo":
        with open(cfg.PATH_PROMPTS_DEMO) as f:
            prompts = [json.loads(line) for line in f if line.strip()]

    # Generate images for each prompt and seed
    for prompt in prompts:
        prompt_text = prompt["prompt"]
        prompt_id = prompt["id"]
        out_dir = cfg.PATH_IMAGES / prompt_id
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"Generating images for prompt {prompt_id}: {prompt_text}")
        for seed in cfg.SD_SEEDS:
            out_file = out_dir / f"seed{seed}.png"
            if out_file.exists():
                print(f"Skipping existing file: {out_file}")
                continue
            tmp_file = out_file.with_suffix(".tmp.png")
            cmd = [
                str(cfg.SD_CLI),
                "--model",
                str(cfg.SD_WEIGHTS),
                "--prompt",
                prompt_text,
                "--output",
                str(tmp_file),
                "--height",
                str(cfg.SD_OUTSIZE),
                "--width",
                str(cfg.SD_OUTSIZE),
                "--seed",
                str(seed),
                "--steps",
                str(cfg.SD_STEPS),
                "--cfg-scale",
                str(cfg.SD_CFG),
                "--sampling-method",
                cfg.SD_SAMPLER,
            ]
            print("Running command:", " ".join(cmd))
            start_time = time.time()
            subprocess.run(cmd, check=True)
            tmp_file.replace(out_file)
            elapsed_time = time.time() - start_time
            print(f"Generated image saved to {out_file} in {elapsed_time:.2f} seconds")

# python -m jetson.generate demo
