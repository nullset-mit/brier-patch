"""MFHHD's train pairs in HedBench's article-set format, for one group of languages.

Write English pairs to labels/data/mfhhd_train.json and the other languages
to labels/data/mfhhd_other.json. Shuffle sorted IDs with seed 0 and hold out
the first tenth. This reproduces the original English split and includes the
language of each pair.

    python -m labels.make_mfhhd_pairs en
    python -m labels.make_mfhhd_pairs other
"""

import json
import random
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]   # judge/ sits beside hedbench/
SOURCE = WORKSPACE / "hedbench" / "data" / "mfhhd" / "all_train.json"
DATA = Path(__file__).with_name("data")
GROUPS = {"en": ("mfhhd_train.json", {"en"}, "English"),
          "other": ("mfhhd_other.json", {"pt", "de", "fr", "es"}, "Portuguese, German, French and Spanish")}
VALIDATION_SHARE = 0.1


def main(group: str) -> int:
    name, languages, described = GROUPS[group]
    rows = [r for r in json.loads(SOURCE.read_text()) if r["language"] in languages]
    ids = sorted(f"mfhhd-{r['exampleID']}" for r in rows)
    random.Random(0).shuffle(ids)
    validation = set(ids[: round(len(ids) * VALIDATION_SHARE)])
    pairs = []
    for r in rows:
        pair_id = f"mfhhd-{r['exampleID']}"
        pairs.append({"id": pair_id, "article_id": pair_id, "source": "mfhhd_train",
                      "split": "validation" if pair_id in validation else "train",
                      "headline": r["label"], "article": r["passage"], "words": len(r["passage"].split()),
                      "annotator_class": r["coarse_grained_class"], "language": r["language"]})
    DATA.mkdir(exist_ok=True)
    out = DATA / name
    out.write_text(json.dumps({
        "source": "MFHHD (Shen et al. 2024) train split; not redistributed",
        "made_by": f"judge_training: MFHHD's {described} train pairs, 90/10 split by pair (seed 0)",
        "articles": pairs}, indent=1, ensure_ascii=False))
    print(f"{out}: {len(pairs)} pairs ({len(validation)} validation)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
