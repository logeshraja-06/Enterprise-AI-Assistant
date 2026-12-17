import json
from _shared import PROJECT_ROOT, print_concept_guide

print_concept_guide(
    "25",
    "Unseen Holdout Generalization Audit (Baseline A vs. Frozen Phase 8 G)",
    "Evaluates the frozen dev configuration on 12 unseen questions never touched during tuning.",
    "Tests real generalization vs overfitting to the original 36 policy benchmark.",
    "Print holdout results from phase8_full_eval_and_ablation.json.",
)
p = PROJECT_ROOT / "storage" / "llm_eval" / "phase8_full_eval_and_ablation.json"
d = json.loads(p.read_text(encoding="utf-8"))
for cid, entry in d["holdout_12_e2e"].items():
    s = entry["summary"]
    m = s["mandatory_answerable_correctness"]
    print(f"  HOLDOUT {cid:26s}: ans={m['numerator']}/{m['denominator']} unans={s['unanswerable_abstention']['numerator']}/{s['unanswerable_abstention']['denominator']} cit={s['citation_validity']['numerator']}/{s['citation_validity']['denominator']} med={s['latency_ms']['median']}ms")

