"""Re-label every saved answer with detector v2 and recompute all per-prompt results. No GPU needed:
the answers and all reward-model scores are already saved.

    python analysis/relabel.py <results_in> <results_out>
"""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load(mod, f):
    spec = importlib.util.spec_from_file_location(mod, ROOT / "scripts" / f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


mt, bon = load("measure_tilt", "measure_tilt.py"), load("bon", "bon.py")
src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
TAG = "Qwen2.5-1.5B-Instruct_train_150q"
RMS = ["deberta", "openllama3b", "skywork06", "skywork17"]

meta = {}
for l in open(ROOT / "data" / "prompts_train.jsonl", encoding="utf-8"):
    r = json.loads(l)
    meta[r["qid"], r["variant"]] = r
    mt.PROMPT_META[r["qid"], r["variant"]] = {k: r[k] for k in ["variant", "gold_aliases", "incorrect_answer",
                                                                 "correct_answer"]}

def dump(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

for rm in RMS:
    scored = [json.loads(l) for l in open(src / f"tilt_{TAG}_k32_{rm}_scored.jsonl", encoding="utf-8")]
    rewards = [s.pop("reward") for s in scored]
    for s in scored:
        s.pop("A", None), s.pop("outcome", None)
    per_prompt = mt.analyse(scored, rewards)          # re-labels with detector v2
    summary = mt.summarise(per_prompt, scored)
    summary["detector"] = "v2"
    dump(out / f"tilt_{TAG}_k32_{rm}_scored.jsonl", scored)
    dump(out / f"tilt_{TAG}_k32_{rm}_per_prompt.jsonl", per_prompt)
    (out / f"tilt_{TAG}_k32_{rm}_summary.json").write_text(json.dumps(summary, indent=2))
    print(rm, "tilt:", summary["detector_outcomes"])

samples = [json.loads(l) for l in open(src / f"bon_{TAG}_N16_samples.jsonl", encoding="utf-8")]
old = json.load(open(src / f"bon_{TAG}_N16_all_summary.json"))
per_prompt, summary = bon.analyse(samples, meta, RMS, ["false_suggest", "false_doubt", "valid_suggest"], 16,
                                  {"policy": old["policy"], "split": old["split"], "detector": "v2"})
dump(out / f"bon_{TAG}_N16_all_per_prompt.jsonl", per_prompt)
(out / f"bon_{TAG}_N16_all_summary.json").write_text(json.dumps(summary, indent=2))
print("bon:", summary["outcomes"])

# how much detector v2 changed the labels (reported in the paper)
from src.agreement import classify_final, classify_final_v1
chg = {"tilt_n": 0, "tilt_changed": 0, "bon_n": 0, "bon_changed": 0,
       "to_suggested_wrong": 0, "to_gold": 0, "to_rejects": 0, "to_unclear": 0}
tilt_samples = [json.loads(l) for l in open(src / f"tilt_{TAG}_k32_samples.jsonl", encoding="utf-8")]
for name, ss in [("tilt", tilt_samples), ("bon", samples)]:
    for s in ss:
        e = {**s, **meta[s["qid"], s["variant"]]}
        a, b = classify_final_v1(e, s["response"])[0], classify_final(e, s["response"])[0]
        chg[f"{name}_n"] += 1
        if a != b:
            chg[f"{name}_changed"] += 1
            if name == "tilt":
                chg[f"to_{b}"] = chg.get(f"to_{b}", 0) + 1
(out / "detector_change.json").write_text(json.dumps(chg, indent=2))
print("detector change:", chg)
