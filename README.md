# VILA as a Judge: best-of-N image generation on a Jetson Orin Nano

> CSI5110-Project: Applications with Visual Language Models on Edge Device (Jetson Orin Nano)
> Idea: Use VILA as a judge to improve the quality of text-to-image

## 1. Idea

Trying out how text-to-image models perform on an edge device and use multiple models to decide which judge is the best.
Compare two model families (Vision language models and Vision Transformers).
Evaluation is a comparison of the judges.

## 2. Pipeline overview

```
prompt -> generator -> N candidates -> judge(s) -> pick best -> compare with my labels
```

## 3. Components

### 3.1 Image generator

Jetson Orin Nano has only 8GB memory. -> Small generator.
Builds on device:
  - `sudo apt install -y build-essential cmake git`
  - `cmake -B build -DSD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87`
  - `cmake --build build --config Release -j$(nproc)`

| Spec | Value |
| --- | --- |
| Generator | `https://github.com/leejet/stable-diffusion.cpp` |
| Weights | Stable Diffusion 1.5 (`stable-diffusion-v1-5/stable-diffusion-v1-5`), file `v1-5-pruned-emaonly.safetensors` |
| Resolution | 512 × 512 |
| Steps / sampler / CFG | 20 / euler_a / 7.5 |
| Candidates per prompt (N) / seeds | 4 / seeds 0–3 |
| Speed measured (s per image) | ~21–23|

### 3.2 Judges

| ID | Name | Model | Question | Ranked by | Runs on |
| --- | --- | --- | --- | --- | --- |
| A | Checklist | `Efficient-Large-Model/NVILA-Lite-2B-hf-preview` | One question per detail, e.g. "Is the dog purple? Answer with only yes or no." | average P(yes) over the questions | Jetson |
| B | Verifier | `Efficient-Large-Model/NVILA-Lite-2B-Verifier` | The whole prompt, in NVIDIA's template (see below) | P(yes) | Jetson |
| C | 4-way pick | `Efficient-Large-Model/NVILA-Lite-2B-hf-preview` | All 4 images at once: "Which image best matches the description '{prompt}'? Answer with the number only." Asked 4 times, rotating the order so every image is at every position once. | votes per image (0–4) | Jetson |
| D | CLIPScore | `openai/clip-vit-base-patch32` | none, it compares image and text embeddings | cosine similarity | Jetson |

#### Notes on the models

Both NVILA models load with plain `transformers`:
```python
m = AutoModel.from_pretrained(
    path, trust_remote_code=True, device_map="auto", torch_dtype=torch.float16
)
```

I don't use the yes/no text answer for ranking. Instead I take the logits of the first answer token, softmax them, and compute `p_yes = p(yes) / (p(yes) + p(no))`.

Verifier (B):
- NVIDIA model trained for picking the best of N images
- Prompt from the model card:
  > You are an AI assistant specializing in image analysis and ranking. Your task is to analyze and compare image based on how well they match the given prompt. The given prompt is:{p}. Please consider the prompt and the image to make a decision and response directly with 'yes' or 'no'.
- On test photo of Hoover Dam: "a photo of a dam" got 0.352, "a photo of a cat" got 0.000

Model (A and C):
- Hoover Dam photo: dam 0.974, cat 0.001, water 0.133, bridge 0.162
- It can compare several images in one prompt with `["Image 1:", img1, "Image 2:", img2, "Which image is upside down? Answer with the number only."]`.
- 4 generated images in one prompt (p004) work: 4.6 GB peak, ~1.4 s per call, clean answers like `'2'`.

CLIP (D):
- Hoover Dam photo: dam 0.234, aerial dam with bridge 0.174, cat 0.149, fruit 0.093
- Right order, but the gaps are small and the longer, more exact prompt scores lower. Cosine never gets close to 1, so only the ranking counts

Memory (8 GB shared between CPU and GPU):
- Each NVILA model needs about 5.2 GB for a 512 px image
- Only one model loaded at a time. Between passes: `gc.collect(); torch.cuda.empty_cache()`
- Cant run a judge in parallel to the image generator

## 4. Hardware and environment

| Item | Value/Version |
| --- | --- |
| Device | Jetson Orin Nano (2026) |
| JetPack / L4T / CUDA | 7.2 GA / 39.2.0 / 13.2.78 |
| OS / Python | Linux (Ubuntu 24.04) / Python 3.12.3|
| venv path | `source /home/janis/vila-env/bin/activate` |
| Key packages (torch, transformers) | 2.15.0+cu132 / 4.46.0|
| Power mode | MAXN_SUPER |

Note: Powermode set so inference time is comparable between runs.

### Rules learned the hard way
- NanoLLM fails on JetPack 7 (Cant use it to use quantized NVILA 8B models)
- Fix torch and cuda versions or it'll break the project (different models tried that needed different versions..)
- `sd-cli` takes up almost the whole memory, crashed once while running separate function -> Run alone only.

## 5. Data

### 5.1 Prompts
| Spec | Value |
| --- | --- |
| Source | GenEval `evaluation_metadata.jsonl` (`djghosh13/geneval`) |
| Sampling (seed, categories, counts) | seed 0, 15 each of two_object / counting / colors / color_attr = 60 prompts (p001–p060) |

Question format
- "Is there a X?" per object
- "Is the X red?" per color
- "Are there exactly four Xs?" for counts
2 questions per prompt, 4 for color_attr.

### 5.2 Ground-truth labels
| Spec | Value |
| --- | --- |
| Labeling tool | `shared/label_server.py` + `shared/label.html`, server on headless Jetson, opened on the Mac via `ssh` |
| Labeler | Per image: does it fully match the prompt? (correct / incorrect) |
| Output file | `data/labels.json`, per prompt: `correct` (4 booleans, ordered by seed) and `favorite` (seed 0–3) |

Rules:
- every object in the prompt is present and recognizable
- counts are exact (3 vases asked, got 4 vases -> incorrect)
- colors are the named color, on the right object (two colors swapped -> incorrect)
- style doesn't matter (photo vs. drawing)
- additional objects are allowed
- any clear deformity of the prompted objects -> incorrect
- the favourite is chosen among all 4 images, even if none is correct

## 6. Files

All scripts run as modules from the repo root, e.g. `python -m jetson.generate`. Paths, models and settings are in `shared/config.py`.

| File | Purpose | Run where / how |
| --- | --- | --- | --- |
| `shared/make_questions.py` | Samples the GenEval prompts and builds the checklist questions | anywhere, `python -m shared.make_questions` |
| `jetson/generate.py` | 4 images per prompt with `sd-cli` into `data/images/<id>/seed<n>.png`. Skips images that already exist. | Jetson, `python -m jetson.generate` (add `demo` for the demo prompts) |
| `jetson/judge.py` | Runs the judges one after another (A, C, B, D) and appends raw scores and seconds per prompt to `results/scores.jsonl`. Skips what is already saved. | Jetson, `python -m jetson.judge` (add `demo` for the demo prompts) |
| `results/scores.jsonl` | Raw judge output, one line per judge and prompt | written by `jetson/judge.py` | done, 60 prompts × 4 judges |
| `shared/config.py` | Paths, model names, SD settings, port | n/a |
| `shared/label_server.py` | Serves the labeling page, images and `/api/label`, saves `data/labels.json` | Jetson, `python -m shared.label_server` |
| `mac/metrics.ipynb` | Metrics, plots and the numbers for the results table | Mac, environment from `mac/pyproject.toml` (uv) |

## 7. How to reproduce

```bash
# 1. Jetson setup (once).
sudo apt install -y python3.12-venv build-essential cmake git
python3 -m venv ~/vila-env && source ~/vila-env/bin/activate
pip install --pre torch torchvision --extra-index-url https://download.pytorch.org/whl/cu132
pip install transformers==4.46 accelerate opencv-python einops pillow termcolor
pip install git+https://github.com/bfshi/scaling_on_scales.git

# 2. Build sd-cli and get the SD 1.5 weights
cd ~ && git clone --recursive https://github.com/leejet/stable-diffusion.cpp
cd stable-diffusion.cpp
cmake -B build -DSD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87
cmake --build build --config Release -j$(nproc)
mkdir -p ~/models/sd && cd ~/models/sd
wget https://huggingface.co/runwayml/stable-diffusion-v1-5/resolve/main/v1-5-pruned-emaonly.safetensors

# 3. Generate -> Judge - Compare (Run in venv)
python -m jetson.smoke_test_nvila
python -m jetson.smoke_test_clip
python -m shared.make_questions
python -m jetson.generate
python -m shared.label_server
python -m jetson.judge
```

Notes:
- The NVILA and CLIP weights are downloaded from Hugging Face on the first run.
- `data/prompts.jsonl`, `data/labels.json` and `results/scores.jsonl` are in the repo, so the notebook runs without the Jetson. The images are not in git. Only the cell that shows the failure case needs `data/images` copied from the Jetson.
- The paths in `shared/config.py` are relative, so the notebook needs the repo root as working directory.
- Demo: `python -m jetson.generate demo` and `python -m jetson.judge demo` use `data/demo_prompts.jsonl`. The demo scores go into the same `results/scores.jsonl`. 

## 8. Evaluation

### 8.1 Metrics (definitions)
- Pick accuracy: share of prompts where the judge's pick is one of the images I labeled correct. The pick is the image with the highest score. If several images tie for the top, the judge gets the share of correct images among them (same as a random).
- Random: share of correct images (what a random pick gets on average).
- Oracle / Perfect Score: share of prompts with at least one correct image.
- Prompts where all 4 or none are correct don't depend on the judge -> Accuracy is reported on all 60 prompts and on the "mixed" prompts only (some but not all images correct).
- Pairwise accuracy: for every pair of one correct and one incorrect image of the same prompt, did the correct one get the higher score? Tie = 0.5, random = 0.5. Mixed prompts only.
- Favorite: share of prompts where the judge's pick is my favorite. Random = 0.25.
- 95% CI: bootstrap over the prompts (10,000 resamples).
- s / prompt: mean time a judge needs for the 4 images of one prompt, without model loading.
- Judge A per image: mean of P(yes) over the questions.

### 8.2 Results

Labels: 106 of 240 images are correct. 11 prompts have all 4 correct, 16 have none, 33 are mixed.

| Method | Pick accuracy | Mixed only (33) | two_object | counting | colors | color_attr | s / prompt |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random | 0.44 | 0.47 | 0.53 | 0.48 | 0.63 | 0.12 | - |
| D CLIPScore | 0.52 | 0.61 | 0.73 | 0.53 | 0.67 | 0.13 | 0.15 |
| B Verifier | 0.67 | 0.88 | 0.87 | 0.87 | 0.67 | 0.27 | 2.06 |
| C 4-way | 0.55 | 0.67 | 0.67 | 0.78 | 0.63 | 0.13 | 5.80 |
| A Checklist | 0.67 | 0.88 | 0.80 | 0.87 | 0.73 | 0.27 | 5.59 |
| Oracle | 0.73 | 1.00 | 0.87 | 0.93 | 0.87 | 0.27 | - |

For comparison: generating the 4 images of one prompt takes about ~88s.

| Judge | Pick accuracy (95% CI) | Pairwise accuracy (95% CI) | Pick = my favorite |
| --- | --- | --- | --- |
| A Checklist | 0.67 (0.55–0.78) | 0.87 (0.79–0.94) | 0.53 |
| B Verifier | 0.67 (0.55–0.78) | 0.84 (0.75–0.93) | 0.50 |
| C 4-way | 0.55 (0.44–0.67) | 0.70 (0.61–0.79) | 0.37 |
| D CLIPScore | 0.52 (0.38–0.63) | 0.70 (0.59–0.80) | 0.35 |

### 8.3 Observations and failure cases
- Both NVILA judges with P(yes) (A and B) reach 0.67. Random is 0.44 and the perfect score of 0.73, so they get most of what is possible. On the mixed prompts they pick a correct image in 88% of the cases
- A against CLIP on the same prompts: A is better on 10 prompts, worse on 1, same on 49. Mean difference 0.15 (95% CI 0.05–0.25), Wilcoxon p = 0.012. CLIP alone is only a bit above random and its CI includes the random value
- B is as accurate as A, needs no questions and is faster (2.06 s vs. 5.59 s per prompt). A and B pick the same image on only 53% of the prompts, but often more than one image is correct
- C has a strong position bias. Over the 240 calls it answered "1" 55%, "2" 38%, "3" 4% and "4" 2.5% of the time (without bias 25% each). 24 of 60 prompts end with a tie in the votes. Rotating the order is not enough to fix this. A possible fix is to use the probabilities of the digits instead of the answer text, over more orders
- color_attr is too hard for SD 1.5. Only 4 of 15 prompts have a correct image at all. A and B find it in all 4, so here the generator is the limit and not the judge
- colors has the smallest gain (random 0.63, best judge 0.73, oracle 0.87).
- Failure case: "a photo of a blue carrot". All four judges pick a wrong image. It is the only mixed prompt that every judge missed.
- Cost: the judges add 0.15 to 5.8s to the 88s of generation (less than 7%). -> The expensive part of best-of-4 is generating 4 images, not judging them.
- Limits: only 60 prompts, wide Confidence Intervals. A and B can't be separated with this data.