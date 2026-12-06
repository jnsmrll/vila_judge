import json
import random
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from shared import config as cfg

with cfg.PATH_PROMPTS.open() as f:
    PROMPTS = [json.loads(line) for line in f if line.strip()]
PROMPT_IDS = {prompt["id"] for prompt in PROMPTS}
LABELS = json.loads(cfg.PATH_LABELS.read_text()) if cfg.PATH_LABELS.exists() else {}
IMAGE_RE = re.compile(r"^/images/(p\d{3})/seed([0-3])\.png$")


def save_labels():
    tmp = cfg.PATH_LABELS.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(LABELS, indent=1))
    tmp.replace(cfg.PATH_LABELS)


def valid(data) -> bool:
    if not isinstance(data, dict):
        return False
    correct = data.get("correct")
    favorite = data.get("favorite")
    return (
        data.get("id") in PROMPT_IDS
        and isinstance(correct, list)
        and len(correct) == 4
        and all(isinstance(x, bool) for x in correct)
        and isinstance(favorite, int)
        and not isinstance(favorite, bool)
        and favorite in range(4)
    )


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self.send_body("text/html", cfg.PATH_LABELING.read_bytes())
        elif self.path == "/api/state":
            state = {
                "prompts": [
                    {
                        "id": p["id"],
                        "prompt": p["prompt"],
                        # shuffled for blind labeling
                        "order": random.sample(range(4), 4),
                    }
                    for p in PROMPTS
                ],
                "labels": LABELS,
                # first unlabeled prompt, len(PROMPTS) if all are done
                "start": next(
                    (i for i, p in enumerate(PROMPTS) if p["id"] not in LABELS),
                    len(PROMPTS),
                ),
            }
            self.send_body("application/json", json.dumps(state).encode())
        elif m := IMAGE_RE.match(self.path):
            prompt_id, seed = m.group(1), m.group(2)
            image_file = cfg.PATH_IMAGES / prompt_id / f"seed{seed}.png"
            self.send_body("image/png", image_file.read_bytes())
        else:
            self.send_error(404)

    def send_body(self, content_type: str, body: bytes, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/api/label":
            return self.send_error(404)
        length = int(self.headers["Content-Length"])
        data = json.loads(self.rfile.read(length))
        if not valid(data):
            return self.send_error(400)
        LABELS[data["id"]] = {"correct": data["correct"], "favorite": data["favorite"]}
        save_labels()
        self.send_body("application/json", b'{"ok": true}')


if __name__ == "__main__":
    print(f"Labeling on http://localhost:{cfg.PORT}")
    ThreadingHTTPServer(("127.0.0.1", cfg.PORT), Handler).serve_forever()

    # python -m shared.label_server
