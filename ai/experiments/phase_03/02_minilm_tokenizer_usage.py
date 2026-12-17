"""
Experiment 02: Actual MiniLM AutoTokenizer Usage

Purpose:
    Load the real Hugging Face WordPiece tokenizer for `sentence-transformers/all-MiniLM-L6-v2`
    using local cache (no PyTorch or model weights required).
Input:
    Nexora Technologies policy rule text.
Parameter effects:
    `use_fast=True` enables the Rust-backed fast tokenizer with character offset mapping.
Common mistakes:
    Downloading full model weights when only counting tokens or chunking text.
"""

from pathlib import Path
from transformers import AutoTokenizer

# Step 1: Point to project tokenizer cache
cache_dir = Path(__file__).resolve().parents[3] / "storage" / "tokenizer_cache"

# Step 2: Load fast tokenizer safely without remote custom code
tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2",
    use_fast=True,
    trust_remote_code=False,
    cache_dir=str(cache_dir),
)

# Step 3: Tokenize sample text
text = "POL-HR-001 (v2.1): Employees receive 20 PTO days."
tokens = tokenizer.tokenize(text)
print("Tokenizer class:", tokenizer.__class__.__name__)
print("Tokens:", tokens)
print("Token count:", len(tokens))

