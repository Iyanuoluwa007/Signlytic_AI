"""
Gloss-to-English benchmark: ROUGE-L on a fixed test set.

Scores the hosted gloss-to-English step (src/inference/gloss_to_text.py,
Cerebras gpt-oss-120b with the Groq fallback) on
benchmarks/gloss_to_text_set.jsonl, 120 everyday sentences.

Three runs, each scored against the same English references:

  rule     the offline rule-based converter (mode "simple"), as a baseline.
  hand     the hosted model, given the hand-written BSL glosses in the set.
  roundtrip
           the English is first turned into glosses by the extension's own
           converter (signlytic-extension/gloss/converter.js), then back into
           English by the hosted model. This measures how much meaning survives
           the converter the extension actually ships, and needs no hand-written
           glosses.

The hand-written glosses follow the project's conventions (time first,
question word last, NOT after the verb, no articles or copulas). They were
written by the developer and have not been checked by a fluent BSL user, so
the "hand" score measures the model on these glosses, not on real BSL.

Metric: ROUGE-L F1 from the rouge-score package (stemming on), averaged over
sentences, with a 95% bootstrap interval. Exact match is also reported, after
lowercasing and removing punctuation.

Usage:
    python scripts/benchmark_gloss_to_text.py                 # all three runs
    python scripts/benchmark_gloss_to_text.py --runs rule     # offline only
    python scripts/benchmark_gloss_to_text.py --delay 3       # seconds between calls

Needs CEREBRAS_API_KEY and/or GROQ_API_KEY for the hosted runs, and Node.js
for the roundtrip run. Results are written to
benchmarks/gloss_to_text_results.json.
"""

import argparse
import io
import json
import random
import re
import subprocess
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SET_PATH = ROOT / "benchmarks" / "gloss_to_text_set.jsonl"
OUT_PATH = ROOT / "benchmarks" / "gloss_to_text_results.json"
CONVERTER = ROOT / "signlytic-extension" / "gloss" / "converter.js"

sys.path.insert(0, str(ROOT / "src" / "inference"))


def load_set():
    with open(SET_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def converter_glosses(sentences):
    """Run the extension's converter.js over every sentence in one Node call."""
    script = (
        "import { textToGloss } from " + json.dumps(CONVERTER.as_uri()) + ";\n"
        "let input = '';\n"
        "process.stdin.on('data', d => input += d);\n"
        "process.stdin.on('end', () => {\n"
        "  const out = JSON.parse(input).map(s => textToGloss(s));\n"
        "  process.stdout.write(JSON.stringify(out));\n"
        "});\n"
    )
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        input=json.dumps(sentences), capture_output=True, text=True,
        encoding="utf-8", check=True,
    )
    return json.loads(result.stdout)


def normalise(text):
    return re.sub(r"[^\w\s']", "", text.lower()).split()


def bootstrap_ci(values, n=2000, seed=0):
    rng = random.Random(seed)
    means = sorted(
        sum(rng.choice(values) for _ in values) / len(values) for _ in range(n)
    )
    return means[int(0.025 * n)], means[int(0.975 * n)]


def translate(converter, glosses):
    """Convert, and record which provider served it from the module's log line."""
    buf = io.StringIO()
    with redirect_stdout(buf):
        english = converter.convert(glosses)
    log = buf.getvalue()
    if "served by: cerebras" in log:
        provider = "cerebras"
    elif "served by: groq" in log:
        provider = "groq"
    elif converter.mode == "simple":
        provider = "rule"
    else:
        provider = "rule_fallback"
    return english, provider


def run(name, items, gloss_lists, mode, delay, scorer):
    from gloss_to_text import GlossToText

    with redirect_stdout(io.StringIO()):
        converter = GlossToText(mode=mode)

    rows = []
    for i, (item, glosses) in enumerate(zip(items, gloss_lists), 1):
        english, provider = translate(converter, glosses)
        score = scorer.score(item["english"], english)["rougeL"].fmeasure
        rows.append({
            "id": item["id"],
            "category": item["category"],
            "glosses": " ".join(glosses),
            "reference": item["english"],
            "output": english,
            "provider": provider,
            "rougeL_f1": round(score, 4),
            "exact": normalise(english) == normalise(item["english"]),
        })
        print(f"[{name}] {i}/{len(items)} {provider:<13} {score:.2f}  {english}",
              flush=True)
        if mode != "simple" and i < len(items):
            time.sleep(delay)

    scores = [r["rougeL_f1"] for r in rows]
    lo, hi = bootstrap_ci(scores)
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r["rougeL_f1"])
    providers = {}
    for r in rows:
        providers[r["provider"]] = providers.get(r["provider"], 0) + 1

    return {
        "mode": mode,
        "n": len(rows),
        "rougeL_f1_mean": round(sum(scores) / len(scores), 4),
        "rougeL_f1_ci95": [round(lo, 4), round(hi, 4)],
        "exact_match_rate": round(sum(r["exact"] for r in rows) / len(rows), 4),
        "by_category": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat.items())},
        "providers": providers,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", nargs="+", default=["rule", "hand", "roundtrip"],
                        choices=["rule", "hand", "roundtrip"])
    parser.add_argument("--delay", type=float, default=2.0,
                        help="seconds between hosted calls (default 2)")
    args = parser.parse_args()

    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    items = load_set()
    hand = [it["glosses"].split() for it in items]

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    results = {
        "test_set": str(SET_PATH.relative_to(ROOT)).replace("\\", "/"),
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": commit,
        "metric": "ROUGE-L F1, rouge-score package, stemming on",
        "runs": {},
    }

    for name in args.runs:
        if name == "rule":
            results["runs"][name] = run(name, items, hand, "simple", 0, scorer)
        elif name == "hand":
            results["runs"][name] = run(name, items, hand, "groq", args.delay, scorer)
        else:
            glosses = converter_glosses([it["english"] for it in items])
            results["runs"][name] = run(name, items, glosses, "groq", args.delay, scorer)

    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")

    print()
    for name, r in results["runs"].items():
        lo, hi = r["rougeL_f1_ci95"]
        print(f"{name:<10} ROUGE-L F1 {r['rougeL_f1_mean']:.3f} "
              f"(95% CI {lo:.3f} to {hi:.3f})  exact {r['exact_match_rate']:.1%}  "
              f"providers {r['providers']}")
    print(f"\nSaved {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
