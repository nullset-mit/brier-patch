"""Rollouts from a vLLM server that holds the start model and is handed the
policy's LoRA adapter after every optimizer step (grpo.py --rollouts vllm).

The server is started with --enable-lora and VLLM_ALLOW_RUNTIME_LORA_UPDATING=True.
Each step the trainer saves its adapter, loads it under a new name and unloads the
previous one, so sampling always uses the current policy. The prompt goes as token
ids and the reply comes back as token ids, so the trainer scores exactly the tokens
that were sampled.
"""

import json
import os
import shutil
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def post(url: str, body: dict, timeout: float = 600) -> dict:
    """POST JSON, return the JSON reply (an HTTP error raises, with the server's message)."""
    headers = {"Content-Type": "application/json"}
    if os.environ.get("VLLM_API_KEY"):  # a server started with an API key wants it
        headers["Authorization"] = f"Bearer {os.environ['VLLM_API_KEY']}"
    request = urllib.request.Request(url, json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            text = reply.read().decode()
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"{url}: {error.code} {error.read().decode()[:500]}") from error
    return json.loads(text) if text.strip().startswith("{") else {"text": text}


def hand_over(model, server: "Server", out: Path, step: int) -> None:
    """Save the adapter where the server can read it and switch sampling to it."""
    folder = out / "rollout_adapters" / f"step{step}"
    model.save_pretrained(folder)
    server.use_adapter(f"step{step}", folder.resolve())
    previous = out / "rollout_adapters" / f"step{step - 2}"
    if previous.exists():
        shutil.rmtree(previous)


class Server:
    """A vLLM server's completion and LoRA endpoints, and which adapter is loaded."""

    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self.adapter: str | None = None

    def use_adapter(self, name: str, path: Path) -> None:
        """Load the adapter saved at path as name, then drop the one before it."""
        post(f"{self.url}/v1/load_lora_adapter", {"lora_name": name, "lora_path": str(path)})
        if self.adapter is not None:
            post(f"{self.url}/v1/unload_lora_adapter", {"lora_name": self.adapter})
        self.adapter = name

    def sample(self, ids: list[int], group: int, temperature: float, max_tokens: int,
               end_ids: list[int]) -> tuple[list[list[int]], list[bool], list[list[float]]]:
        """group replies to one prompt (token ids, ending with an end-of-turn id when
        finished: end_ids[0] if the server left it out) and whether each was cut off
        at max_tokens, and the log-probabilities the server reports for the tokens it
        sampled (for checking the trainer's replay against them)."""
        reply = post(f"{self.url}/v1/completions", {
            "model": self.adapter, "prompt": ids, "n": group, "temperature": temperature,
            "top_p": 1.0, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0,
            "presence_penalty": 0.0, "frequency_penalty": 0.0,   # pure temperature sampling
            "max_tokens": max_tokens, "return_token_ids": True, "logprobs": 0,
            "skip_special_tokens": False, "include_stop_str_in_output": True})
        replies, truncated, logprobs = [], [], []
        for choice in reply["choices"]:
            tokens = list(choice["token_ids"])
            cut = choice["finish_reason"] == "length"
            if not cut and (not tokens or tokens[-1] not in end_ids):
                # The stop token, if the server left it out: the one it says it stopped
                # on, else the turn's end. Scoring an EOS the model did not produce
                # would put a token in the update that it never sampled.
                stop = choice.get("stop_reason")
                tokens.append(stop if isinstance(stop, int) else end_ids[0])
            replies.append(tokens)
            truncated.append(cut)
            logprobs.append([x for x in ((choice.get("logprobs") or {}).get("token_logprobs") or [])
                             if x is not None])
        return replies, truncated, logprobs

    def continuations(self, heads: list[list[int]], n: int, seed: int, stop: list[str],
                      max_tokens: int = 400, workers: int = 16) -> list[list[tuple[str, list[int]]]]:
        """n pure-temperature-1 continuations of each prompt (token ids), as (text, the
        sampled token ids), stopping at a stop string (kept in both). Prompt i is seeded
        seed + i, so a rerun draws the same text. An incomplete group is an error."""
        def one(item):
            i, head = item
            reply = post(f"{self.url}/v1/completions", {
                "model": self.adapter, "prompt": head, "n": n, "seed": seed + i,
                "temperature": 1., "top_p": 1., "top_k": -1, "min_p": 0.,
                "repetition_penalty": 1., "max_tokens": max_tokens, "stop": stop,
                "return_token_ids": True, "include_stop_str_in_output": True,
                "skip_special_tokens": False})
            if len(reply["choices"]) != n:
                raise ValueError("incomplete rationale group")
            return [(c["text"], c["token_ids"]) for c in reply["choices"]]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(one, enumerate(heads)))

    def sample_many(self, prompts: list[list[int]], group: int, temperature: float,
                    max_tokens: int, end_ids: list[int]) -> list[tuple[list, list, list]]:
        """sample() for several prompts at once, in the order given."""
        with ThreadPoolExecutor(max_workers=len(prompts) or 1) as pool:
            return list(pool.map(lambda ids: self.sample(ids, group, temperature, max_tokens,
                                                         end_ids), prompts))
