# Transformer Architecture Concepts Explained (Phase 4)

Every concept covers: **1. Meaning**, **2. Why needed**, **3. Internal mechanism**, **4. Real-world analogy**, **5. Python/math example**, **6. Project code**, **7. Manual code**, **8. Verification**, **9. Common mistake**.

---

## 1. Transformer Architecture & Encoder vs. Decoder
1. **Meaning**: Sequence neural network built on self-attention instead of recurrence. **Encoders** (BERT/MiniLM) read all tokens bi-directionally to produce rich representations/embeddings; **Decoders** (GPT/Llama) use causal left-to-right masking to generate next words.
2. **Why needed**: Phase 4 needs deep bidirectional understanding of whole policy clauses (`BertModel`), whereas Phase 6 LLM generation will use a Decoder.
3. **Internal mechanics**: 6 stacked `BertLayer` blocks, each containing Multi-Head Self-Attention + Add&Norm + Feed-Forward Network + Add&Norm.
4. **Real-world analogy**: Reading an entire sentence carefully to summarize its topic (Encoder) vs. writing an answer one word at a time (Decoder).
5. **Math/Python**: `auto_model.config.architectures == ['BertModel']`, `num_hidden_layers == 6`.
6. **Project code**: [`ai/embeddings/model_loader.py`](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/embeddings/model_loader.py) & `TransformerInspectorPanel`.
7. **Manual code**: Load `AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")`.
8. **Verification**: Inspect layer count (`6`), attention heads (`12`), hidden size (`384`).
9. **Common mistake**: Using an un-pooled causal Decoder directly for embeddings without specialized embedding training.

## 2. Token Embeddings & Positional Embeddings
1. **Meaning**: `Token Embeddings` map vocabulary ID `[0..30521]` → 384-d vector; `Positional Embeddings` add index `[0..511]` → 384-d vector so word order matters.
2. **Why needed**: Without positional embeddings, `"employees pay company"` and `"company pays employees"` look identical to attention!
3. **Internal mechanics**: Element-wise sum `E_token + E_position + E_segment` followed by LayerNorm + Dropout (disabled in `eval()`).
4. **Real-world analogy**: Each word gets an ID card plus a seat number in the row.
5. **Python**: `initial_emb = auto_model.embeddings(input_ids=input_ids)` -> shape `(1, seq_len, 384)`.
6. **Project code**: [`ai/embeddings/encoder.py`](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/embeddings/encoder.py#L186).
7. **Manual code**: Access `auto_model.embeddings.word_embeddings` & `position_embeddings`.
8. **Verification**: Experiment 09 shows static `'leave'` vs. layer-6 contextual `'leave'` similarity drops as context enters.
9. **Common mistake**: Assuming embeddings exceeding `effective_max_seq_length` (256) remain reliable up to 512.

## 3. Self-Attention, Query/Key/Value (Q, K, V), and Multi-Head Attention
1. **Meaning**: Mechanism allowing every token to dynamically blend context from other tokens in the sentence. Each token projects its vector into **Query** (what am I looking for?), **Key** (what do I contain?), and **Value** (what info do I pass along?). **Multi-Head** runs 12 smaller parallel heads (`d_k = 32` each, total `12 * 32 = 384`) simultaneously.
2. **Why needed**: Disambiguates polysemous terms (`"sick leave"` vs `"leave the building"`) and links pronouns/numbers cleanly to subjects.
3. **Internal mechanics**:
   $$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}} + M_{\text{mask}}\right)V$$
   All 12 head outputs `(batch, seq, 32)` concatenate back to `384`.
4. **Real-world analogy**: Searching a library (Query = question, Key = book spine labels, Value = book content); 12 readers focus on syntax, negation, dates, quantities in parallel.
5. **Python**: `(Q @ K.T) / math.sqrt(32)` masked with `-1e9` on padding positions.
6. **Project code**: [`ai/experiments/phase_04/10_qkv_self_attention.py`](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/experiments/phase_04/10_qkv_self_attention.py), `TransformerInspectorPanel`.
7. **Manual code**: See Experiment 10 (`nn.Linear` projections + `F.softmax`).
8. **Verification**: Confirm `[1, 12, seq, seq]` attention tensor in `POST /api/embeddings/inspect` and verify row softmax sums equal `1.0`.
9. **Common mistake**: Treating attention heatmap scores as complete causal explanations of model reasoning.

## 4. Feed-Forward Networks (FFN), Residual Connections, and Layer Normalization
1. **Meaning**: Inside each encoder layer after attention: FFN applies `Linear(384 -> 1536) -> GELU -> Linear(1536 -> 384)`; **Residual connections** add skip link `x + Sublayer(x)`; **LayerNorm** normalizes features across the 384 dimension per token.
2. **Why needed**: Non-linear FFNs process combined token meanings; residuals prevent vanishing signals across 6 layers; LayerNorm stabilizes activations.
3. **Internal mechanics**: `LayerNorm(x + FFN(LayerNorm(x + Attn(x))))`.
4. **Real-world analogy**: Highway bypass lanes (residuals) + toll calibration gates (LayerNorm).
5. **Python**: Observe `intermediate_size = 1536` (`4 * 384`) and `layer_norm_eps = 1e-12` in `GET /api/embeddings/model/info`.
6. **Project code**: [`ai/embeddings/model_loader.py`](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/embeddings/model_loader.py#L331-L339).
7. **Manual code**: `layer = auto_model.encoder.layer[0]; print(layer)`.
8. **Verification**: Hidden states preserve `(1, 19, 384)` shape through all 7 outputs (embeddings + 6 layers).
9. **Common mistake**: Confusing `BatchNorm` (across batch) with `LayerNorm` (across embedding channels per token).

## 5. Hidden States & Attention Masks
1. **Meaning**: **Hidden states** are the `(batch, seq_len, 384)` contextual token vectors at each layer; **Attention masks** (`1` for real tokens, `0` for `[PAD]`) mark valid positions.
2. **Why needed**: Batched inputs pad shorter sentences with `[PAD]` tokens; masks stop self-attention and mean pooling from reading garbage `[PAD]` vectors.
3. **Internal mechanics**: `attention_mask == 0` assigns `-1e9` prior to softmax in attention, and multiplies masked hidden states by `0.0` before pooling.
4. **Real-world example**: Packing boxes of different lengths with foam filler and labeling which sections are foam (`0`) vs cargo (`1`).
5. **Python**: `mask = encoded["attention_mask"]` — all real tokens `1`, trailing padding `0`.
6. **Project code**: [`ai/embeddings/pooling.py`](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/embeddings/pooling.py), [`ai/experiments/phase_04/11_transformer_hidden_states.py`](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/experiments/phase_04/11_transformer_hidden_states.py).
7. **Manual code**: See Experiment 11 & 12.
8. **Verification**: `test_attention_mask_mean_pooling_ignores_padding` sets PAD values to `9999.0` and confirms pooled output stays `[3.0, 6.0]`.
9. **Common mistake**: Calling `.mean(dim=1)` blindly without multiplying by `attention_mask.unsqueeze(-1)`.

