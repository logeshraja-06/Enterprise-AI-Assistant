# Phase 4 Manual Implementation Guide (Standalone Python / Colab)

Follow these step-by-step code blocks to implement neural embeddings, Transformer inspection, mean pooling, L2 normalization, and similarity calculations manually using only `torch`, `transformers`, and `numpy`.

## Step 1: Load Model & Tokenizer Manually
```python
import torch
from transformers import AutoTokenizer, AutoModel

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REV)
model = AutoModel.from_pretrained(MODEL_ID, revision=REV, trust_remote_code=False)
model.to(device).eval()
for p in model.parameters():
    p.requires_grad_(False)
```

## Step 2: Tokenize & Run Inference Without Gradients
```python
sentences = [
    "Full-time employees receive 20 business days of annual Paid Time Off.",
    "Multi-factor authentication is mandatory on all corporate accounts.",
]
encoded = tokenizer(sentences, padding=True, truncation=False, return_tensors="pt").to(device)
assert encoded["input_ids"].shape[1] <= 256, "Exceeds MiniLM effective limit!"

with torch.inference_mode():
    outputs = model(**encoded)
# Shape: (batch=2, seq_len, hidden_size=384)
last_hidden = outputs.last_hidden_state
```

## Step 3: Attention-Mask-Aware Mean Pooling & L2 Normalization
```python
def mean_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
    summed = torch.sum(hidden_states * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts

pooled = mean_pool(last_hidden, encoded["attention_mask"])
normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
vectors = normalized.cpu().numpy().astype("float32")
```

## Step 4: Verify Against Official `SentenceTransformer`
```python
from sentence_transformers import SentenceTransformer
import numpy as np

st = SentenceTransformer(MODEL_ID, revision=REV, device=device)
official = st.encode(sentences, normalize_embeddings=True, convert_to_numpy=True)
print("Max coordinate diff:", np.max(np.abs(vectors - official)))  # ~0.0 to 1e-7
```

## Step 5: Compute Pairwise Similarity Manually
```python
v1, v2 = vectors[0], vectors[1]
cosine = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
euclid = float(np.linalg.norm(v1 - v2))
print(f"Cosine similarity: {cosine:.6f}, Euclidean L2 distance: {euclid:.6f}")
```

