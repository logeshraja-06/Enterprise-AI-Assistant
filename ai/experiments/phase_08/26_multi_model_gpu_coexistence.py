import json
from _shared import PROJECT_ROOT, print_concept_guide

print_concept_guide(
    "26",
    "3-Model RTX 4050 GPU Coexistence Memory Telemetry",
    "Measures actual VRAM when MiniLM (CUDA), ms-marco-MiniLM-L6-v2 (CUDA), and Qwen2.5:3b Q4_K_M reside concurrently.",
    "Verifies 6GB VRAM headroom so retrieval + generation never trigger host RAM paging spikes.",
    "Inspect persisted coexistence snapshot from Stage 2.",
)
p = PROJECT_ROOT / "storage" / "llm_eval" / "phase8_full_eval_and_ablation.json"
d = json.loads(p.read_text(encoding="utf-8"))
gpu = d["coexistence_memory"]["all_three_resident"]["gpu"]
print("RTX 4050 Coexistence VRAM:", gpu)
assert gpu["vram_used_mib"] < gpu["vram_total_mib"]

