# Laboratory 9 Report — Abstractive Text Summarisation with Seq2Seq LSTMs

> **Trained on:** `Tesla T4` (Google Colab GPU) · `latent_dim=256`, `embedding_dim=128`, `max_epochs=15`, `batch_size=128`

## 1. Dataset & Length Analysis (Exercise 1)
- **Source:** Amazon Fine Food Reviews (`Reviews.csv`, first `30,000` rows -> `28,063` deduplicated -> `13,228` train / `3,307` validation after length & degenerate-row filtering).
- **Cut-offs:** `max_text_len = 35`, `max_summary_len = 8` (`10` padded with `sostok`/`eostok`).
- **Truncated/Excluded Fraction:** `39.07%` of reviews exceed `35` words (`60.93%` covered); `5.87%` of summaries exceed `8` words (`94.13%` covered).
- **Vocabularies (train-only):** `X_voc = 4,957`, `y_voc = 919`.

![Length Distribution](figures/length_distribution.png)

## 2. Main Model Training & BLEU Evaluation (3-Layer Stacked LSTM + Global Attention)
- **Parameters:** `3,062,679` | **Training Time:** `51.2s` (15 epochs).
- **Best Val Loss:** `1.6953` | **Best Val Token Accuracy:** `71.05%`.

![Loss Curve](figures/loss_curve.png)

| Split | Ind BLEU-1 | Ind BLEU-2 | Ind BLEU-3 | Ind BLEU-4 | Cum BLEU-1 | Cum BLEU-2 | Cum BLEU-3 | Cum BLEU-4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train (n=500) | 0.0609 | 0.0122 | 0.0001 | 0.0001 | 0.0609 | 0.0273 | 0.0045 | 0.0018 |
| Validation (n=500) | 0.0652 | 0.0100 | 0.0001 | 0.0001 | 0.0652 | 0.0255 | 0.0043 | 0.0018 |

## 3. Architectural Ablations (Exercises 2 & 3)

| Model | Params | Epochs | Train Time (s) | Best Val Loss | Best Val Acc (%) | Cum BLEU-1 | Cum BLEU-2 | Cum BLEU-4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3-Layer Encoder + Attention (Main) | 3,062,679 | 15 | 51.2 | 1.6953 | 71.05 | 0.0652 | 0.0255 | 0.0018 |
| 3-Layer Encoder (No Attention) | 2,827,415 | 15 | 49.9 | 1.7095 | 71.01 | 0.0635 | 0.0245 | 0.0018 |
| 1-Layer Encoder + Attention | 2,012,055 | 15 | 30.8 | 1.7263 | 70.91 | 0.0533 | 0.0190 | 0.0016 |

### Exercise 2 — Five Sample Outputs (Attention vs. No-Attention)

| # | Review (truncated) | Reference | With Attention | Without Attention |
|---|---|---|---|---|
| 1 | buy exact kit target regular price save outrageous price ridiculous shipping costs normally like deals amazon | not deal | great product | great product |
| 2 | used past weekend tastes pretty standard suppose variety ingredients put inside ok | mix | great product | great product |
| 3 | would buy desperate dessert anything else prepared would probably satisfy cravings plan serve guests though |  | great product | great product |
| 4 | tried sample package nice cold mornings coffee drinker hot tea stay | milk cocoa | great product | great product |
| 5 | excellent cereal get shipment every months boxes damaged contents okay kashi golean good source protein fiber recommend fruit mixing another | kashi cereal oz | great product | great product |

![Ablation & Decoding Comparison](figures/ablation_comparison.png)

## 4. Qualitative Failure Analysis (Exercise 4)
- **Validation Index #26:** Review = `lemon grass gives tea little richer flavor mint strong one favorite green teas automatic delivery means dont sale`
- **Reference:** `nice tea` | **Predicted:** `great tea` | **BLEU-1:** `0.5000` | **BLEU-4:** `0.1495` | **Polarity Flip:** `True`

- **Factual Contradiction Highlight (Validation Index #473):** The reviewer switched away from coffee to **jasmine green tea** (`reference: great coffee substitute`), yet the model dropped `substitute` and predicted `great coffee`—factually contradicting the review while scoring **BLEU-1 = 0.6065** and **BLEU-4 = 0.1918**.
- **Interpretation:** BLEU counts overlapping surface *n*-grams without understanding negation or factual polarity; a summary that drops a negation word or echoes a product noun while inverting sentiment can still score well on BLEU.

## 5. Home Assignment — Beam Search Comparison (n=200 Validation Reviews)

| Strategy | Cum BLEU-1 | Cum BLEU-2 | Cum BLEU-3 | Cum BLEU-4 | Mean Sent BLEU-4 | Total Runtime (s) | ms / Review |
|---|---:|---:|---:|---:|---:|---:|---:|
| Greedy (k=1) | 0.0612 | 0.0141 | 0.0040 | 0.0021 | 0.0178 | 19.07 | 95.35 |
| Beam Search (k=3) | 0.0317 | 0.0024 | 0.0010 | 0.0007 | 0.0140 | 23.74 | 118.71 |
| Beam Search (k=5) | 0.0014 | 0.0001 | 0.0000 | 0.0000 | 0.0093 | 25.60 | 128.01 |

### Why Greedy Decoding Can Be Locally Optimal Yet Globally Poor
Greedy decoding commits irreversibly to the single highest-probability token at each decoding step without considering how that choice constrains future tokens. A high-frequency opening word that looks locally optimal at step 1 (such as a generic word like `great` or `good`) can steer the decoder's hidden state into a generic or low-probability continuation, reducing the overall joint sequence probability. Beam search preserves the top-*k* length-normalized partial hypotheses at each step, enabling a slightly lower-probability opening token that unlocks a much stronger, specific phrase to win globally at the cost of roughly *k*× more decoder evaluations per step.
