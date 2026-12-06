from pathlib import Path

# Paths
PATH_PROMPTS: Path = Path("data/prompts.jsonl")
PATH_PROMPTS_DEMO: Path = Path("data/demo_prompts.jsonl")
PATH_IMAGES = Path("data/images")
PATH_LABELS: Path = Path("data/labels.json")
PATH_LABELING: Path = Path("shared/label.html")
PATH_SCORES: Path = Path("results/scores.jsonl")

# Models
CLIP_MODEL: str = "openai/clip-vit-base-patch32"
GENERAL_MODEL: str = "Efficient-Large-Model/NVILA-Lite-2B-hf-preview"
VERIFIER_MODEL: str = "Efficient-Large-Model/NVILA-Lite-2B-Verifier"
## Image Generator (SD 1.5)
SD_CLI = Path.home() / "stable-diffusion.cpp/build/bin/sd-cli"
SD_WEIGHTS = Path.home() / "models/sd/v1-5-pruned-emaonly.safetensors"
SD_SEEDS = range(4)  # 0,1,2,3
SD_STEPS = 20
SD_CFG = 7.5
SD_SAMPLER = "euler_a"
SD_OUTSIZE = 512

# Questions
GENEVAL_URL = "https://raw.githubusercontent.com/djghosh13/geneval/main/prompts/evaluation_metadata.jsonl"
PATH_GENEVAL: Path = Path("data/geneval_metadata.jsonl")
Qs_SAMPLES_PER_CATEGORY = {
    "two_object": 15,
    "counting": 15,
    "colors": 15,
    "color_attr": 15,
}
Qs_SAMPLE_SEED = 0

# Labeling
PORT: int = 8765  # Port 8000 already used
