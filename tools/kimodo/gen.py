import hashlib
import importlib
import json
import os
import sys

import numpy as np
import torch
from kimodo.scripts import generate

registry = importlib.import_module("kimodo.model.load_model")

CACHE = "embeddings.npz"


def key(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


class CachedTextEncoder:
    def __init__(self) -> None:
        self.store = dict(np.load(CACHE)) if os.path.exists(CACHE) else {}
        self.real, self.device = None, "cpu"

    def to(self, device=None, dtype=None):
        self.device = device or self.device
        return self

    def eval(self):
        return self

    def get_device(self):
        return self.device

    def encode(self, text: str) -> np.ndarray:
        if os.environ.get("KIMODO_ENCODE") != "1":
            sys.exit(f"sem embedding para o texto (rode com KIMODO_ENCODE=1 onde o Llama-3 estiver acessível): {text!r}")
        self.real = self.real or registry.instantiate_from_dict(registry._build_local_text_encoder_conf(os.environ.get("KIMODO_FP32") == "1"))
        vector, _ = self.real(text)
        self.store[key(text)] = vector.float().cpu().numpy().reshape(-1)
        np.savez(CACHE, **self.store)
        return self.store[key(text)]

    def __call__(self, text):
        texts = [text] if isinstance(text, str) else list(text)
        vectors = np.stack([self.store[key(t)] if key(t) in self.store else self.encode(t) for t in texts])[:, None]
        tensor = torch.tensor(vectors).to(self.device)
        return (tensor[0], 1) if isinstance(text, str) else (tensor, [1] * len(texts))


if __name__ == "__main__":
    encoder = CachedTextEncoder()
    jobs = json.load(open(sys.argv[1]))
    if os.environ.get("KIMODO_ENCODE") == "1":
        for job in jobs:
            texts, _ = generate.get_texts_and_num_frames_from_prompt(job["prompt"], "1", 30)
            assert len(texts) == 1, job["prompt"]
            encoder(texts)
        print(f"{len(encoder.store)} embeddings em {CACHE}")
        sys.exit(0)
    load, loaded = generate.load_model, {}

    def load_once(name, *args, **kwargs):
        loaded[name] = loaded.get(name) or load(name, *args, text_encoder=encoder, **kwargs)
        return loaded[name]

    generate.load_model = load_once
    for job in jobs:
        if os.path.exists(job["name"]) or os.path.exists(job["name"] + ".npz"):
            continue
        sys.argv = ["kimodo_gen", job["prompt"], "--model", job["model"], "--duration", str(job["seconds"]),
                    "--seed", str(job["seed"]), "--num_samples", str(job.get("samples", 1)), "--output", job["name"]]
        generate.main()
