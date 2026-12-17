import json
from _shared import PROJECT_ROOT, print_concept_guide

print_concept_guide(
    "23",
    "7-Configuration Retrieval & End-to-End Ablation Inspection",
    "Audits real observed metrics across Configs A-G without cherry-picking.",
    "Confirms which components genuinely help vs hurt on this corpus.",
    "Read persisted phase8_full_eval_and_ablation.json metrics.",
)
p = PROJECT_ROOT / "storage" / "llm_eval" / "phase8_full_eval_and_ablation.json"
d = json.loads(p.read_text(encoding="utf-8"))
for row in d["primary_retrieval_ablation_a_to_g"]["configurations"]:
    print(f"  {row['config_id']:26s} Hit@1={row['hit_at_1']['numerator']}/{row['hit_at_1']['denominator']} MRR={row['mrr']} lat={row['retrieval_latency_ms']['median']}ms")

