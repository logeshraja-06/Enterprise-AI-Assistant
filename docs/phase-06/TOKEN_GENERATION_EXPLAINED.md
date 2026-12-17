# Token Generation, Logits & Softmax Explained

## 1. Two Distinct Phases of LLM Inference
1. **Prompt Prefill (Prompt Evaluation):** All prompt tokens pass through the 36 decoder layers in parallel matrix multiplications to populate the initial KV Cache (`prompt_eval_duration_ms`). On RTX 4050 CUDA, `qwen2.5:3b` prefill runs at `~1,000–1,900+ tok/s`.
2. **Autoregressive Decode (Token Generation):** Each new token attends to all cached KV keys/values one step at a time (`eval_duration_ms`), bounded primarily by GPU VRAM memory bandwidth (`~66–73 tok/s` measured on RTX 4050).

## 2. Logits → Softmax → Stopping
At each decode step:
1. Final hidden vector $h_t \in \mathbb{R}^{2048}$ multiplies the LM Head matrix $W \in \mathbb{R}^{2048 \times V}$ to produce raw unnormalized scores $z \in \mathbb{R}^V$.
2. Temperature scales logits $z' = z / T$, and numerically stable **Softmax** turns them into probabilities:
   $$P(y = i) = \frac{\exp(z_i' - \max z')}{\sum_j \exp(z_j' - \max z')}$$
3. Sampling selects the next token ID and emits its UTF-8 text piece immediately over HTTP streaming.
4. Generation stops cleanly on `<|im_end|>` (EOS), matching `stop_sequences`, or hitting `max_tokens` (`num_predict`).

Implemented cleanly in Experiments `07` ([07_next_token_prediction_sim.py](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/experiments/phase_06/07_next_token_prediction_sim.py)) and `08` ([08_logits_and_softmax.py](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/experiments/phase_06/08_logits_and_softmax.py)).

