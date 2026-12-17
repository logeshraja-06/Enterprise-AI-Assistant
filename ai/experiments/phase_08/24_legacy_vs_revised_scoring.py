import json
from _shared import PROJECT_ROOT, print_concept_guide

print_concept_guide(
    "24",
    "Legacy Verbatim vs. Revised Mandatory/Optional Claim Scoring",
    "Separates core required answer facts from optional bonus trivia (like 3pm Slack deadline in EVAL-001).",
    "Explains why Phase 7 strict substring matching underscored accurate grounded answers without weakening truthfulness rules.",
    "Compare mandatory vs legacy scores across primary_36_e2e_ablation.",
)
p = PROJECT_ROOT / "storage" / "llm_eval" / "phase8_full_eval_and_ablation.json"
d = json.loads(p.read_text(encoding="utf-8"))
for cid, entry in d["primary_36_e2e_ablation"].items():
    s = entry["summary"]
    m = s["mandatory_answerable_correctness"]
    l = s["legacy_answerable_correctness"]
    print(f"  {cid:26s}: mandatory={m['numerator']}/{m['denominator']} ({m['rate']}) | legacy={l['numerator']}/{l['denominator']} ({l['rate']})")

