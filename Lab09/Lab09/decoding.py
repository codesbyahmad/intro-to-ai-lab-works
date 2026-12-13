"""Inference decoding (Greedy + Beam Search) and BLEU evaluation for Lab 09.

Fixes two classic issues in the starter notebook:
1. Guards against index 0 (padding) during argmax / beam token lookup so decoding
   never raises KeyError.
2. Computes true corpus-level and mean sentence-level word-tokenized BLEU with
   smoothing (instead of overwriting variables inside a loop and passing raw
   character strings to sentence_bleu).
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu, sentence_bleu

from seq2seq_models import Seq2SeqBundle


def seq2text(input_seq: Sequence[int], reverse_source_word_index: Dict[int, str]) -> str:
    """Convert a padded integer review sequence back to words."""
    return " ".join(
        reverse_source_word_index[int(idx)]
        for idx in input_seq
        if int(idx) != 0 and int(idx) in reverse_source_word_index
    )


def seq2summary(
    input_seq: Sequence[int],
    reverse_target_word_index: Dict[int, str],
    target_word_index: Dict[str, int],
) -> str:
    """Convert a padded integer target summary sequence back to words (excluding sentinels)."""
    sos = target_word_index["sostok"]
    eos = target_word_index["eostok"]
    return " ".join(
        reverse_target_word_index[int(idx)]
        for idx in input_seq
        if int(idx) not in (0, sos, eos) and int(idx) in reverse_target_word_index
    )


def _decoder_step(
    bundle: Seq2SeqBundle,
    token_ids: np.ndarray,
    enc_out: tf.Tensor,
    h: tf.Tensor,
    c: tf.Tensor,
) -> Tuple[np.ndarray, tf.Tensor, tf.Tensor]:
    """Run one batched step of the inference decoder without Keras .predict() overhead."""
    tok_tensor = tf.convert_to_tensor(token_ids, dtype=tf.int32)
    if bundle.use_attention:
        probs, h_next, c_next = bundle.decoder_model([tok_tensor, enc_out, h, c], training=False)
    else:
        probs, h_next, c_next = bundle.decoder_model([tok_tensor, h, c], training=False)
    return probs.numpy()[:, -1, :], h_next, c_next


def decode_greedy(
    bundle: Seq2SeqBundle,
    input_seq: np.ndarray,
    target_word_index: Dict[str, int],
    reverse_target_word_index: Dict[int, str],
    max_summary_len: int,
) -> str:
    """Greedy step-by-step decoding for a single review sequence."""
    x_tensor = tf.convert_to_tensor(input_seq.reshape(1, -1), dtype=tf.int32)
    enc_out, h, c = bundle.encoder_model(x_tensor, training=False)

    sos_idx = target_word_index["sostok"]
    eos_idx = target_word_index["eostok"]
    cur_tok = np.array([[sos_idx]], dtype=np.int32)

    decoded_words: List[str] = []
    for _ in range(max_summary_len):
        probs, h, c = _decoder_step(bundle, cur_tok, enc_out, h, c)
        # Mask padding index 0 and sostok so greedy never emits sentinel/padding
        probs = probs[0].copy()
        probs[0] = -1.0
        probs[sos_idx] = -1.0
        sampled_idx = int(np.argmax(probs))

        if sampled_idx == eos_idx:
            break
        word = reverse_target_word_index.get(sampled_idx, "")
        if not word:
            break
        decoded_words.append(word)
        cur_tok = np.array([[sampled_idx]], dtype=np.int32)

    return " ".join(decoded_words)


def decode_greedy_batch(
    bundle: Seq2SeqBundle,
    input_seqs: np.ndarray,
    target_word_index: Dict[str, int],
    reverse_target_word_index: Dict[int, str],
    max_summary_len: int,
    batch_size: int = 128,
) -> List[str]:
    """Vectorized batched greedy decoding (exact same result as decode_greedy, much faster)."""
    sos_idx = target_word_index["sostok"]
    eos_idx = target_word_index["eostok"]
    n = len(input_seqs)
    results: List[str] = []

    for start in range(0, n, batch_size):
        batch = input_seqs[start : start + batch_size]
        bsz = len(batch)
        x_tensor = tf.convert_to_tensor(batch, dtype=tf.int32)
        enc_out, h, c = bundle.encoder_model(x_tensor, training=False)

        cur_tok = np.full((bsz, 1), sos_idx, dtype=np.int32)
        finished = np.zeros(bsz, dtype=bool)
        tokens_out: List[List[str]] = [[] for _ in range(bsz)]

        for _ in range(max_summary_len):
            probs, h, c = _decoder_step(bundle, cur_tok, enc_out, h, c)
            probs[:, 0] = -1.0
            probs[:, sos_idx] = -1.0
            sampled = np.argmax(probs, axis=-1)

            for i in range(bsz):
                if finished[i]:
                    continue
                idx = int(sampled[i])
                if idx == eos_idx:
                    finished[i] = True
                else:
                    word = reverse_target_word_index.get(idx, "")
                    if not word:
                        finished[i] = True
                    else:
                        tokens_out[i].append(word)

            if np.all(finished):
                break
            cur_tok = sampled.reshape(bsz, 1).astype(np.int32)

        results.extend(" ".join(w) for w in tokens_out)

    return results


def decode_beam_search(
    bundle: Seq2SeqBundle,
    input_seq: np.ndarray,
    target_word_index: Dict[str, int],
    reverse_target_word_index: Dict[int, str],
    max_summary_len: int,
    beam_width: int = 3,
    length_penalty: float = 0.6,
) -> str:
    """Beam search decoding of width `beam_width` for a single review sequence.

    Maintains the top-k partial hypotheses by length-normalized log probability:
        score = log_prob / ((5 + len(seq)) / 6) ** length_penalty
    """
    x_tensor = tf.convert_to_tensor(input_seq.reshape(1, -1), dtype=tf.int32)
    enc_out, h0, c0 = bundle.encoder_model(x_tensor, training=False)

    sos_idx = target_word_index["sostok"]
    eos_idx = target_word_index["eostok"]
    eps = 1e-12

    # Each beam entry: (log_prob, token_id_list, h, c, finished)
    beams = [(0.0, [sos_idx], h0, c0, False)]

    def _norm_score(log_p: float, seq: List[int]) -> float:
        gen_len = max(1, len(seq) - 1)
        return log_p / (((5.0 + gen_len) / 6.0) ** length_penalty)

    for _ in range(max_summary_len):
        active = [b for b in beams if not b[4]]
        completed = [b for b in beams if b[4]]
        if not active:
            break

        # Batch all active beams in a single decoder forward pass
        k = len(active)
        last_tokens = np.array([[b[1][-1]] for b in active], dtype=np.int32)
        h_batch = tf.concat([b[2] for b in active], axis=0)
        c_batch = tf.concat([b[3] for b in active], axis=0)
        enc_batch = tf.tile(enc_out, [k, 1, 1]) if bundle.use_attention else enc_out

        probs_batch, h_next_batch, c_next_batch = _decoder_step(
            bundle, last_tokens, enc_batch, h_batch, c_batch
        )

        candidates = list(completed)
        for i, (log_p, seq, _, _, _) in enumerate(active):
            probs = probs_batch[i].copy()
            probs[0] = 0.0
            probs[sos_idx] = 0.0

            top_indices = np.argpartition(probs, -beam_width)[-beam_width:]
            h_i = h_next_batch[i : i + 1]
            c_i = c_next_batch[i : i + 1]

            for tok_idx in top_indices:
                tok_idx = int(tok_idx)
                p = float(probs[tok_idx])
                if p <= 0.0:
                    continue
                new_log_p = log_p + float(np.log(p + eps))
                if tok_idx == eos_idx:
                    candidates.append((new_log_p, seq, h_i, c_i, True))
                else:
                    candidates.append((new_log_p, seq + [tok_idx], h_i, c_i, False))

        if not candidates:
            break
        candidates.sort(key=lambda b: _norm_score(b[0], b[1]), reverse=True)
        beams = candidates[:beam_width]

    best_seq = max(beams, key=lambda b: _norm_score(b[0], b[1]))[1]
    words = [
        reverse_target_word_index[idx]
        for idx in best_seq[1:]
        if idx in reverse_target_word_index and idx not in (0, sos_idx, eos_idx)
    ]
    return " ".join(words)


def evaluate_bleu(
    references: Sequence[str], candidates: Sequence[str]
) -> Dict[str, float]:
    """Compute proper word-tokenized corpus and mean-sentence BLEU scores."""
    smooth = SmoothingFunction().method1
    ref_tokens_corpus = [[ref.split()] for ref in references]
    cand_tokens_corpus = [cand.split() for cand in candidates]

    weights_ind = {
        "individual_bleu1": (1.0, 0.0, 0.0, 0.0),
        "individual_bleu2": (0.0, 1.0, 0.0, 0.0),
        "individual_bleu3": (0.0, 0.0, 1.0, 0.0),
        "individual_bleu4": (0.0, 0.0, 0.0, 1.0),
    }
    weights_cum = {
        "cumulative_bleu1": (1.0, 0.0, 0.0, 0.0),
        "cumulative_bleu2": (0.5, 0.5, 0.0, 0.0),
        "cumulative_bleu3": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0),
        "cumulative_bleu4": (0.25, 0.25, 0.25, 0.25),
    }

    metrics: Dict[str, float] = {}
    for name, w in {**weights_ind, **weights_cum}.items():
        metrics[name] = float(
            corpus_bleu(ref_tokens_corpus, cand_tokens_corpus, weights=w, smoothing_function=smooth)
        )

    sent_b1, sent_b4 = [], []
    for ref, cand in zip(references, candidates):
        r_tok = ref.split()
        c_tok = cand.split()
        if not r_tok or not c_tok:
            sent_b1.append(0.0)
            sent_b4.append(0.0)
        else:
            sent_b1.append(
                float(sentence_bleu([r_tok], c_tok, weights=(1, 0, 0, 0), smoothing_function=smooth))
            )
            sent_b4.append(
                float(
                    sentence_bleu(
                        [r_tok], c_tok, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth
                    )
                )
            )
    metrics["mean_sentence_bleu1"] = float(np.mean(sent_b1))
    metrics["mean_sentence_bleu4"] = float(np.mean(sent_b4))
    return metrics


def benchmark_decoding_strategies(
    bundle: Seq2SeqBundle,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    target_word_index: Dict[str, int],
    reverse_target_word_index: Dict[int, str],
    max_summary_len: int,
    n_samples: int = 200,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, List[str]]]:
    """Compare Greedy, Beam Search (width=3), and Beam Search (width=5) on the same n_samples."""
    X_sub = X_eval[:n_samples]
    references = [
        seq2summary(y_eval[i], reverse_target_word_index, target_word_index)
        for i in range(n_samples)
    ]

    preds: Dict[str, List[str]] = {"reference": references}
    summary_metrics: Dict[str, Dict[str, float]] = {}

    # Greedy (item-by-item timing for fair apples-to-apples comparison with single-sample beam search)
    t0 = time.perf_counter()
    greedy_preds = [
        decode_greedy(bundle, X_sub[i], target_word_index, reverse_target_word_index, max_summary_len)
        for i in range(n_samples)
    ]
    t_greedy = time.perf_counter() - t0
    preds["greedy"] = greedy_preds
    m_greedy = evaluate_bleu(references, greedy_preds)
    m_greedy["runtime_sec"] = t_greedy
    m_greedy["ms_per_review"] = (t_greedy / n_samples) * 1000.0
    summary_metrics["Greedy (k=1)"] = m_greedy

    for k in (3, 5):
        t0 = time.perf_counter()
        beam_preds = [
            decode_beam_search(
                bundle,
                X_sub[i],
                target_word_index,
                reverse_target_word_index,
                max_summary_len,
                beam_width=k,
            )
            for i in range(n_samples)
        ]
        t_beam = time.perf_counter() - t0
        preds[f"beam_{k}"] = beam_preds
        m_beam = evaluate_bleu(references, beam_preds)
        m_beam["runtime_sec"] = t_beam
        m_beam["ms_per_review"] = (t_beam / n_samples) * 1000.0
        summary_metrics[f"Beam Search (k={k})"] = m_beam

    return summary_metrics, preds
