import json
import random
from collections import defaultdict
from pathlib import Path
from urllib import request

URL = "https://raw.githubusercontent.com/djghosh13/geneval/main/prompts/evaluation_metadata.jsonl"
METADATA_PATH: Path = Path("data/geneval_metadata.jsonl")
OUTPUT_PATH: Path = Path("data/prompts.jsonl")
SAMPLES_PER_CATEGORY = {
    "two_object": 15,
    "counting": 15,
    "colors": 15,
    "color_attr": 15,
}
SEED = 0

PLURAL_NOUNS = {"skis", "scissors"}


def download_geneval() -> None:
    """Download GenEval metadata set for list of prompts and categories."""
    if METADATA_PATH.exists():
        print("GenEval metadata found locally, skipping download.")
        return
    request.urlretrieve(URL, METADATA_PATH)
    print("Downloaded GenEval metadata.")


def load_metadata() -> list[dict]:
    """Load the GenEval metadata entries."""
    with METADATA_PATH.open() as file:
        entries = [json.loads(line) for line in file if line.strip()]
    return entries


def group_by_tag(entries: list[dict]) -> dict[str, list[dict]]:
    """Group the metadata entries by tag group."""
    grouped_entries = defaultdict(list)
    for entry in entries:
        if entry["tag"] in SAMPLES_PER_CATEGORY:
            grouped_entries[entry["tag"]].append(entry)
    return dict(grouped_entries)


def sample_entries(groups: dict) -> list[dict]:
    """Take `n` samples of each tag at random."""
    rng = random.Random(SEED)
    results = []
    for tag, n in SAMPLES_PER_CATEGORY.items():
        results.extend(rng.sample(groups[tag], n))
    return results


def existence_questions(entry: dict) -> list[str]:
    """Return a question to the existence of objects in the picture."""

    def a_or_an(word: str) -> str:
        """Return 'an' for vowels and 'a' for consonants."""
        if word.startswith(("a", "e", "i", "o", "u")):
            return "an"
        return "a"

    questions = []
    for item in entry["include"]:
        word = item["class"]
        article = a_or_an(word)
        question = f"Is there {article} {word}?"
        if word in PLURAL_NOUNS:
            # Overwrite question for these.
            question = f"Are there {word}?"
        questions.append(question)
    return questions


def color_questions(entry: dict) -> list[str]:
    """Return a question to the color of an object in the picture."""
    questions = []
    for item in entry["include"]:
        if "color" not in item:
            continue
        word = item["class"]
        question = f"Is the {word} {item['color']}?"
        if word in PLURAL_NOUNS:
            question = f"Are the {word} {item['color']}?"
        questions.append(question)
    return questions


def counting_questions(entry: dict) -> list[str]:
    """Return a question about the number of occurrences of an object."""
    phrase = entry["prompt"].removeprefix("a photo of ")
    if any(item["count"] > 1 for item in entry["include"]):
        return [f"Are there {phrase}?"]
    return []


def questions_for(entry: dict) -> list[str]:
    """Create all questions for this entry."""
    questions = []
    questions.extend(existence_questions(entry))
    questions.extend(color_questions(entry))
    questions.extend(counting_questions(entry))
    return questions


if __name__ == "__main__":
    download_geneval()
    entries = load_metadata()
    groups = group_by_tag(entries)
    sampled = sample_entries(groups)
    records = []
    for index, entry in enumerate(sampled, start=1):
        id_ = f"p{index:03d}"
        questions = questions_for(entry)
        records.append(
            {
                "id": id_,
                "category": entry["tag"],
                "prompt": entry["prompt"],
                "questions": questions,
            }
        )
    with OUTPUT_PATH.open("w") as file:
        for record in records:
            line = json.dumps(record)
            file.write(line + "\n")
