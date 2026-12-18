"""The judge-training job's orchestration (jobs/judge_training/run.sh), run without a GPU.

The job's own script runs, against stand-ins for the trainer, the merge,
``inspect`` and ``vllm`` that take a moment, leave the files the real ones
leave, and record when they ran. So the tests are about order and sharing:
what waits for what, how many trainers and servers run at once, what the
preflight stops, and what is tried again. ``sleep`` is shortened so that the
script's polling does not set the pace.
"""

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

RUN = Path(__file__).resolve().parents[1] / "jobs" / "judge_training" / "run.sh"
LIB = Path(__file__).resolve().parents[2] / "vastrun" / "src" / "vastrun" / "box" / "lib.sh"
METHODS = ["option", "p_true", "verbalized", "stated_confidence", "sampled", "stated_binned"]

COMMON = r'''
import json, os, sys, time

def event(**kw):
    with open(os.environ["EVENTS"], "a") as f:
        f.write(json.dumps(kw) + "\n")

def fails(key):
    """FAIL_ALWAYS: keys separated by commas. FAIL_ONCE: a directory with a file per key."""
    if key in os.environ.get("FAIL_ALWAYS", "").split(","):
        return True
    marker = os.path.join(os.environ.get("FAIL_ONCE", "/nonexistent"), key)
    if os.path.exists(marker):
        os.remove(marker)
        return True
    return False

args = sys.argv[1:]
'''

PYTHON = COMMON + r'''
if "sft.train" in args:
    variant = args[args.index("sft.train") + 1]
    out, logs = args[args.index("--out") + 1], args[args.index("--logs") + 1]
    missing = [d for d in json.loads(os.environ.get("NEEDS", "{}")).get(variant, [])
               if not os.path.isdir(os.path.join(logs, d))]
    t0 = time.time()
    time.sleep(float(os.environ.get("TRAIN_SECONDS", "0.3")))
    bad = bool(missing) or fails("train:" + variant)
    os.makedirs(out)      # a failing trainer may have saved a checkpoint already
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        open(os.path.join(out, name), "w").write("{}")
    print(json.dumps({"validation_loss": 0.1}))
    event(what="train", name=variant, t0=t0, t1=time.time(), where=logs, args=args,
          missing=missing)
    sys.exit(1 if bad else 0)
elif "model.merge" in args:
    os.makedirs(args[args.index("model.merge") + 3], exist_ok=True)
elif args[:1] == ["-c"] and "inspect.signature" in args[1]:
    sys.exit(1 if fails("no_articles") else 0)
elif args[:1] == ["-c"] and "import torch" in args[1]:
    print("torch stand-in")
elif args[:1] == ["-c"] and "snapshot_download" in args[1]:
    pass
else:
    os.execv(sys.executable, [sys.executable] + args)
'''

INSPECT = COMMON + r'''
import urllib.request
task, log_dir = args[1], args[args.index("--log-dir") + 1]
name = args[args.index("--model") + 1].rsplit("/", 1)[1]
method = [a for a in args if a.startswith("method=")][0][len("method="):]
what = "ask" if "rubric_questions" in task else "eval"
url = os.environ["VLLM_BASE_URL"]
t0 = time.time()
try:
    served = urllib.request.urlopen(url.replace("/v1", "/health")).read().decode()
except OSError:
    served = None
time.sleep(float(os.environ.get(what.upper() + "_SECONDS", "0.2")))
bad = served != name or fails(f"{what}:{name}:{method}")
os.makedirs(log_dir, exist_ok=True)
open(os.path.join(log_dir, "partial.eval" if bad else "log.eval"), "w").write("")
event(what=what, name=name, method=method, port=int(url.split(":")[2].split("/")[0]),
      t0=t0, t1=time.time(), where=log_dir, args=args, served=served)
sys.exit(1 if bad else 0)
'''

VLLM = COMMON + r'''
import signal
from http.server import BaseHTTPRequestHandler, HTTPServer
name = args[args.index("--served-model-name") + 1]
port = int(args[args.index("--port") + 1])
if fails("serve:" + name):
    sys.exit(1)

class Health(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(name.encode())

    def log_message(self, *a):
        pass

def stop(*a):
    raise SystemExit(0)

signal.signal(signal.SIGTERM, stop)
server = HTTPServer(("", port), Health)
t0 = time.time()
try:
    server.serve_forever()
finally:
    event(what="serve", name=name, port=port, t0=t0, t1=time.time(), args=args)
'''


class Job:
    def __init__(self, tmp_path: Path) -> None:
        self.dir = tmp_path / "job"
        self.events_file = tmp_path / "events.jsonl"
        self.fail_once = tmp_path / "fail_once"
        self.fail_once.mkdir()
        venv, tools = tmp_path / "venv" / "bin", tmp_path / "tools"
        venv.mkdir(parents=True)
        tools.mkdir()
        for path, body in ((venv / "python", PYTHON), (venv / "inspect", INSPECT),
                           (tools / "vllm", VLLM)):
            path.write_text(f"#!{sys.executable}\n{body}")
            path.chmod(path.stat().st_mode | stat.S_IEXEC)
        (tools / "sleep").write_text(f"#!/bin/sh\nexec {shutil.which('sleep')} 0.05\n")
        (tools / "sleep").chmod(0o755)

        data = self.dir / "labels" / "data"
        data.mkdir(parents=True)
        rows = [{"id": f"{split}-{n}", "split": split}
                for n in range(30) for split in ("train", "validation")]
        (data / "mfhhd_train.json").write_text(json.dumps({"articles": rows}))
        jev = self.dir / "labels" / "logs" / "jev_mfhhd_train"
        jev.mkdir(parents=True)
        (jev / "jev.eval").write_text("")
        shutil.copy(RUN.parents[2] / "labels/stage.sh", self.dir / "labels")
        shutil.copy(RUN, self.dir / "run.sh")
        shutil.copy(LIB, self.dir / "vastrun_lib.sh")   # as vastrun-launch ships it
        self.env = {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}",
                    "VENV": str(venv.parent), "WORK": str(tmp_path / "work"),
                    "EVENTS": str(self.events_file), "FAIL_ONCE": str(self.fail_once),
                    "TRAIN_FIRST": "answer_sft option_b2", "PROB_MODELS": "option_b2",
                    "TRAIN_SECOND": "text_b2", "EVAL_REST": "answer_sft text_b2",
                    "NEEDS": json.dumps({"answer_sft": ["base_stated"],
                                         "m_answer_sft": ["base_stated"],
                                         "text_b2": ["option_b2_on_pairs", "base_verbalized"]})}
        for name in ("PAIRS_FILE", "BASE_PAIRS", "LEVELS_FILE", "LIMIT", "PREFLIGHT", "BASE_METHODS", "TRAIN_JOBS", "SERVERS", "EPOCHS",
                     "BASE", "BASE_NAME", "SECRETS", "HF_TOKEN", "START_ADAPTER", "PAIRS_METHODS"):
            self.env.pop(name, None)

    def run(self, **env) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", "run.sh"], cwd=self.dir, env={**self.env, **env},
                              capture_output=True, text=True, timeout=300)

    def events(self, what: str, preflight: bool = False, **match) -> list[dict]:
        """What ran, in the order it started; the full run's unless preflight."""
        rows = [json.loads(line) for line in self.events_file.read_text().splitlines()]
        rows = [r for r in rows if r["what"] == what
                and ("/preflight/" in r.get("where", "")) == preflight
                and all(r[k] == v for k, v in match.items())]
        return sorted(rows, key=lambda r: r["t0"])

    def evaluated(self, name: str, root: str = "out") -> bool:
        return all((self.dir / root / "eval" / name / m / "log.eval").exists() for m in METHODS)


@pytest.fixture
def job(tmp_path):
    return Job(tmp_path)


def most_at_once(rows: list[dict]) -> int:
    edges = sorted([(r["t0"], 1) for r in rows] + [(r["t1"], -1) for r in rows])
    running = most = 0
    for _, change in edges:
        running += change
        most = max(most, running)
    return most


def test_the_preflight_then_the_full_run(job):
    r = job.run()
    assert r.returncode == 0, r.stdout + r.stderr
    assert (job.dir / "out/logs/jev/jev.eval").is_file()
    assert str(job.dir / "labels/data/mfhhd_train.json") in job.events("train")[0]["args"]
    lines = r.stdout.splitlines()
    passed = next(n for n, line in enumerate(lines) if line.endswith("preflight: passed"))
    assert all("preflight: " in line for line in lines[1:passed])
    assert not any("preflight" in line for line in lines[passed + 1:])
    assert lines[-1].endswith(" done")
    for root in ("out", "out/preflight"):
        for name in ("base", "answer_sft", "option_b2", "text_b2"):
            assert job.evaluated(name, root), (root, name)
    for name in ("answer_sft", "option_b2", "text_b2"):
        assert (job.dir / "out" / "adapters" / name / "adapter_model.safetensors").exists()
    # The preflight's adapters do not travel back, and it used a few pairs only.
    assert not list((job.dir / "out" / "preflight").rglob("*.safetensors"))
    small = json.loads((job.dir / "out" / "preflight" / "pairs.json").read_text())["articles"]
    assert [sum(row["split"] == s for row in small) for s in ("train", "validation")] == [16, 16]
    assert "limit=8" in job.events("eval", preflight=True)[0]["args"]
    assert not any(a.startswith("limit=") for a in job.events("eval")[0]["args"])


def test_each_variant_starts_as_soon_as_its_targets_exist(job):
    r = job.run(PREFLIGHT="0", ASK_SECONDS="1.5")
    assert r.returncode == 0, r.stdout + r.stderr
    base_done = max(e["t1"] for e in job.events("ask", name="base"))
    start = {e["name"]: e["t0"] for e in job.events("train")}
    assert not any(e["missing"] for e in job.events("train"))
    # Jev's labels are enough for option_b2; answer_sft needs the base model's answer.
    assert start["option_b2"] < base_done <= start["answer_sft"]
    pairs_done = job.events("ask", name="option_b2")[0]["t1"]
    assert pairs_done <= start["text_b2"]
    # An adapter is evaluated while others are still training.
    assert job.events("eval", name="option_b2")[0]["t0"] < job.events("train", name="text_b2")[0]["t1"]


def test_round_3_names_wait_or_not_like_their_variants(job):
    variants = "m_conftuner m_option_b2 m_p_true_b2k m_answer_sft"
    r = job.run(PREFLIGHT="0", ASK_SECONDS="1.5", TRAIN_FIRST=variants, PROB_MODELS="",
                TRAIN_SECOND="", EVAL_REST=variants,
                NEEDS=json.dumps({"m_conftuner": ["base_stated"], "m_answer_sft": ["base_stated"]}))
    assert r.returncode == 0, r.stdout + r.stderr
    base_done = max(e["t1"] for e in job.events("ask", name="base"))
    start = {e["name"]: e["t0"] for e in job.events("train")}
    assert max(start["m_option_b2"], start["m_p_true_b2k"]) < base_done
    assert base_done <= min(start["m_conftuner"], start["m_answer_sft"])


def test_qwen_is_served_for_text_alone_with_thinking_off(job):
    r = job.run(PREFLIGHT="0", TRAIN_FIRST="option_b2", PROB_MODELS="", TRAIN_SECOND="",
                EVAL_REST="option_b2")
    assert r.returncode == 0, r.stdout + r.stderr
    base, adapter = (job.events("serve", name=n)[0]["args"] for n in ("base", "option_b2"))
    assert base[1] == "Qwen/Qwen3.5-2B" and "--language-model-only" in base
    assert "--language-model-only" in adapter
    train, ask = job.events("train")[0]["args"], job.events("ask")[0]["args"]
    assert train[train.index("--base") + 1] == "Qwen/Qwen3.5-2B"
    assert "enable_thinking" in ask[ask.index("--extra-body") + 1]
    assert "enable_thinking" in " ".join(job.events("eval")[0]["args"])


def test_trainers_and_servers_share_the_gpu_within_their_limits(job):
    variants = "option_b2 option_b2n option_b2k p_true_b2 p_true_b2k m_option_b2"
    r = job.run(PREFLIGHT="0", TRAIN_FIRST=variants, PROB_MODELS="", TRAIN_SECOND="",
                EVAL_REST=variants, TRAIN_JOBS="3", SERVERS="2", TRAIN_SECONDS="1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert most_at_once(job.events("train")) == 3
    servers = job.events("serve")
    assert len(servers) == 7 and most_at_once(servers) == 2
    assert {s["port"] for s in servers} == {8001, 8002}
    for port in (8001, 8002):       # a port has one server at a time
        assert most_at_once([s for s in servers if s["port"] == port]) == 1
    # Each evaluation asked the server of its own model, every method at once.
    assert all(e["served"] == e["name"] for e in job.events("eval"))
    assert most_at_once(job.events("eval", name="p_true_b2")) == len(METHODS)


def test_a_variant_that_cannot_train_stops_the_job_in_the_preflight(job):
    r = job.run(FAIL_ALWAYS="train:option_b2")
    assert r.returncode == 1
    assert "preflight: FAILED: option_b2 text_b2" in r.stdout
    assert "the full run was not started" in r.stdout
    assert len(job.events("train", preflight=True, name="option_b2")) == 2    # and once alone
    assert job.events("train") == [] and job.events("serve", name="answer_sft") != []
    assert not (job.dir / "out" / "adapters").exists()


def test_what_fails_while_the_gpu_is_shared_is_tried_again_alone(job):
    for key in ("train:answer_sft", "eval:option_b2:sampled", "serve:text_b2"):
        (job.fail_once / key).write_text("")
    r = job.run(PREFLIGHT="0")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "retrying what failed, one at a time: answer_sft option_b2 text_b2" in r.stdout
    for name in ("base", "answer_sft", "option_b2", "text_b2"):
        assert job.evaluated(name), name
    assert not list((job.dir / "out").rglob("partial.eval"))
    # Only what was missing was redone: one more training, and option_b2 not retrained.
    assert [len(job.events("train", name=n)) for n in ("answer_sft", "option_b2", "text_b2")] == [2, 1, 1]
    assert len(job.events("ask", name="base")) == 2


def test_a_failure_that_stays_is_reported_and_the_rest_still_runs(job):
    r = job.run(PREFLIGHT="0", FAIL_ALWAYS="eval:answer_sft:verbalized")
    assert r.returncode == 1
    assert "done, with failures: answer_sft" in r.stdout
    assert job.evaluated("text_b2") and not job.evaluated("answer_sft")


def test_a_smoke_run_has_no_preflight(job):
    r = job.run(LIMIT="4")
    assert r.returncode == 0, r.stdout + r.stderr
    assert not (job.dir / "out" / "preflight").exists()
    train, ask, gold = (job.events(w)[0]["args"] for w in ("train", "ask", "eval"))
    assert train[train.index("--limit") + 1] == "4"
    assert ask[ask.index("--limit") + 1] == "4" and "limit=4" in gold


def test_a_resumed_run_skips_what_prior_holds(job):
    prior = job.dir / "prior"
    for name in ("base_sampled", "base_verbalized", "base_stated"):
        (prior / "logs" / name).mkdir(parents=True)
        (prior / "logs" / f"{name}.done").write_text("")
    for method in METHODS:
        (prior / "eval" / "base" / method).mkdir(parents=True)
        (prior / "eval" / "base" / method / "log.eval").write_text("")
    (prior / "adapters" / "option_b2").mkdir(parents=True)
    (prior / "adapters" / "option_b2" / "adapter_config.json").write_text("{}")
    r = job.run(PREFLIGHT="0")
    assert r.returncode == 0, r.stdout + r.stderr
    assert job.events("serve", name="base") == [] and job.events("train", name="option_b2") == []
    assert {e["name"] for e in job.events("train")} == {"answer_sft", "text_b2"}
    assert job.evaluated("option_b2") and job.evaluated("text_b2")


def test_binned_stated_confidence_is_asked_where_named(job):
    """A prior evaluated before stated_binned existed gets that method alone; PAIRS_METHODS
    has the PROB_MODELS answer the pairs binned as well, into a folder of its own."""
    prior = job.dir / "prior"
    for name in ("base_sampled", "base_verbalized", "base_stated"):
        (prior / "logs" / name).mkdir(parents=True)
        (prior / "logs" / f"{name}.done").write_text("")
    for model in ("base", "option_b2"):
        for method in METHODS[:-1]:
            (prior / "eval" / model / method).mkdir(parents=True)
            (prior / "eval" / model / method / "log.eval").write_text("")
    (prior / "adapters" / "option_b2").mkdir(parents=True)
    (prior / "adapters" / "option_b2" / "adapter_config.json").write_text("{}")
    r = job.run(PREFLIGHT="0", TRAIN_FIRST="", PROB_MODELS="option_b2", TRAIN_SECOND="",
                EVAL_REST="", PAIRS_METHODS="option stated_binned")
    assert r.returncode == 0, r.stdout + r.stderr
    for model in ("base", "option_b2"):
        evals = job.events("eval", name=model)
        assert len(evals) == 1 and evals[0]["where"].endswith(f"{model}/stated_binned")
        assert "confidence_bins=10" in evals[0]["args"] and "method=stated_confidence" in evals[0]["args"]
    asked = {Path(e["where"]).name: e["args"] for e in job.events("ask", name="option_b2")}
    assert set(asked) == {"option_b2_on_pairs", "option_b2_stated_binned_on_pairs"}
    assert "confidence_bins=10" in asked["option_b2_stated_binned_on_pairs"]
    assert "confidence_bins=10" not in asked["option_b2_on_pairs"]


def test_a_start_adapter_is_merged_once_and_stands_in_for_the_base(job):
    prior = job.dir / "prior"
    (prior / "adapters" / "m_option_b2").mkdir(parents=True)
    (prior / "adapters" / "m_option_b2" / "adapter_config.json").write_text("{}")
    r = job.run(PREFLIGHT="0", START_ADAPTER="m_option_b2", BASE_NAME="s_base",
                BASE_METHODS="option stated_binned", TRAIN_FIRST="s_option_b2 s_conftuner_b",
                PROB_MODELS="", TRAIN_SECOND="", EVAL_REST="s_option_b2 s_conftuner_b")
    assert r.returncode == 0, r.stdout + r.stderr
    start = job.env["WORK"] + "/start_model"
    for event in job.events("train"):
        assert event["args"][event["args"].index("--base") + 1] == start
    assert job.events("serve", name="s_base")[0]["args"][1] == start
    # Still Qwen underneath: served for text alone.
    assert all("--language-model-only" in e["args"] for e in job.events("serve"))
    asked = {Path(e["where"]).name for e in job.events("ask", name="s_base")}
    assert asked == {"base_option", "base_stated_binned"}


def test_a_sweep_name_gets_its_own_flags_on_top_of_the_shared_ones(job):
    r = job.run(PREFLIGHT="0", TRAIN_FIRST="m_option_b2__fast m_option_b2__slow", PROB_MODELS="",
                TRAIN_SECOND="", EVAL_REST="m_option_b2__fast", TRAIN_FLAGS="--clip 1",
                FLAGS_fast="--lr-x 2", BASE_METHODS="sampled")
    assert r.returncode == 0, r.stdout + r.stderr
    args = {e["name"]: e["args"] for e in job.events("train")}
    assert "--clip" in args["m_option_b2__fast"] and "--lr-x" in args["m_option_b2__fast"]
    assert "--clip" in args["m_option_b2__slow"] and "--lr-x" not in args["m_option_b2__slow"]


def test_non_english_training_can_use_english_base_replies(job):
    data = job.dir / "labels/data"
    shutil.copy(data / "mfhhd_train.json", data / "mfhhd_other.json")
    other = job.dir / "labels/logs/jev_mfhhd_other"
    other.mkdir()
    (other / "other.eval").touch()
    prior = job.dir / "prior/logs/jev"
    prior.mkdir(parents=True)
    (prior / "mixed.eval").touch()
    result = job.run(PREFLIGHT="0", PAIRS_FILE="mfhhd_other.json", BASE_PAIRS="mfhhd_train.json",
                     BASE_METHODS="sampled", TRAIN_FIRST="m_option_b2l", TRAIN_SECOND="",
                     PROB_MODELS="", EVAL_REST="")
    assert result.returncode == 0, result.stdout + result.stderr
    assert [p.name for p in (job.dir / "out/logs/jev").iterdir()] == ["other.eval"]
    assert str(data / "mfhhd_other.json") in job.events("train")[0]["args"]
    assert f"articles={data / 'mfhhd_train.json'}" in job.events("ask")[0]["args"]


def test_option_only_skips_training_pair_queries(job):
    opts = dict(PREFLIGHT="0", FAIL_ALWAYS="no_articles", TRAIN_FIRST="m_option_b2l",
                TRAIN_SECOND="", PROB_MODELS="", EVAL_REST="m_option_b2l")
    assert job.run(**opts).returncode != 0
    assert not job.events_file.exists()
    answers = job.dir / "labels/data/answers.json"
    answers.write_text(json.dumps({"train-0": 1, "validation-0": 2}))
    result = job.run(BASE_METHODS="", LEVELS_FILE="answers.json", **opts)
    assert (job.dir / "out/logs/levels.json").read_text() == answers.read_text()
    assert result.returncode == 0, result.stdout + result.stderr
    assert job.evaluated("m_option_b2l") and not job.events("ask")
