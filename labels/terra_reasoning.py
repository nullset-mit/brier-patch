"""SFT targets written by a strong model: gpt-6.1-terra answers each MFHHD pair's
plain-answer prompt (prompts.answer_prompt, the first turn of stated confidence,
reasoning then level), and a reply is kept only when its level is Jev's rounded
level. A pair whose first reply disagrees is asked again at temperature 1, up to
RETRIES more times.

    OPENAI_API_KEY=... python -m labels.terra_reasoning labels/data/mfhhd_train.json labels/logs/jev_mfhhd_train labels/logs/terra_answers.json

Writes {pair id: {"reasoning": ..., "level": ..., "jev": ..., "tries": n}} for the
agreeing pairs (builders.py's text_terra reads it).
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

from elicitation import prompts
from labels import sources

MODEL = "gpt-6.1-terra"
RETRIES = 2


def ask(client: OpenAI, pair: dict, temperature: float | None) -> dict | None:
    """terra's reply as {"reasoning", "level"}, or None if it is not one."""
    extra = {} if temperature is None else {"temperature": temperature}
    reply = client.chat.completions.create(
        model=MODEL, reasoning_effort="none", max_completion_tokens=400,
        messages=[{"role": "user", "content": prompts.answer_prompt(pair)}], **extra)
    try:
        data = json.loads(reply.choices[0].message.content or "")
        level = str(data[prompts.NAME])
        names = list(prompts.question().criteria)    # "inaccurate" ... "accurate", level 0 to 3
        level = str(names.index(level)) if level in names else level
        return {"reasoning": str(data["reasoning"]), "level": level} if level in prompts.levels() else None
    except (json.JSONDecodeError, KeyError, TypeError):
        return None


def target(client: OpenAI, pair: dict, jev: str) -> dict | None:
    for tries in range(1, RETRIES + 2):
        answer = ask(client, pair, None if tries == 1 else 1.0)
        if answer and answer["level"] == jev:
            return {**answer, "jev": jev, "tries": tries}
    return None


def main() -> int:
    pairs_path, jev_log, out = map(Path, sys.argv[1:4])
    outcome = sources.outcomes(jev_log)
    pairs = [p for p in json.loads(pairs_path.read_text())["articles"] if p["id"] in outcome]
    client = OpenAI()
    with ThreadPoolExecutor(max_workers=32) as pool:
        found = list(pool.map(lambda p: target(client, p, outcome[p["id"]]), pairs))
    kept = {p["id"]: t for p, t in zip(pairs, found) if t}
    out.write_text(json.dumps(kept, indent=0))
    by_split = {s: sum(1 for p in pairs if p["split"] == s and p["id"] in kept) for s in ("train", "validation")}
    print(json.dumps({"pairs": len(pairs), "kept": len(kept), **by_split,
                      "first_try": sum(t["tries"] == 1 for t in kept.values())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
