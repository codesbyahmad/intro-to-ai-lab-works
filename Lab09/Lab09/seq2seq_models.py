"""Seq2Seq LSTM Encoder-Decoder model builders for Lab 09.

Supports:
- 3-layer stacked LSTM encoder + 1-layer LSTM decoder with Global Attention (main model)
- 3-layer stacked LSTM encoder + 1-layer LSTM decoder without Attention (Exercise 2)
- 1-layer LSTM encoder + 1-layer LSTM decoder with Global Attention (Exercise 3)
- Separate inference-time encoder and step-by-step decoder models sharing trained weights
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from tensorflow.keras import backend as K
from tensorflow.keras.layers import (
    Attention,
    Concatenate,
    Dense,
    Embedding,
    Input,
    LSTM,
    TimeDistributed,
)
from tensorflow.keras.models import Model

if TYPE_CHECKING:
    import numpy as np


@dataclass
class Seq2SeqBundle:
    """Container holding training and inference Keras models."""

    train_model: Model
    encoder_model: Model
    decoder_model: Model
    use_attention: bool
    encoder_layers: int
    latent_dim: int
    embedding_dim: int
    max_text_len: int


def build_seq2seq_bundle(
    x_voc: int,
    y_voc: int,
    max_text_len: int,
    latent_dim: int = 128,
    embedding_dim: int = 100,
    encoder_layers: int = 3,
    use_attention: bool = True,
    dropout: float = 0.3,
    recurrent_dropout: float = 0.0,
    clear_session: bool = False,
) -> Seq2SeqBundle:
    """Build training and inference models for Seq2Seq abstractive summarization.

    Args:
        x_voc: Source vocabulary size (+1 for padding index 0).
        y_voc: Target vocabulary size (+1 for padding index 0).
        max_text_len: Padded source sequence length.
        latent_dim: Hidden state dimensionality for encoder and decoder LSTMs.
        embedding_dim: Word embedding dimensionality.
        encoder_layers: Number of stacked LSTM layers in the encoder (1 or 3).
        use_attention: Whether to include Keras global Attention over encoder outputs.
        dropout: Input dropout rate for LSTM layers.
        recurrent_dropout: Recurrent dropout rate (0.0 enables fast fused LSTM kernels).
        clear_session: Whether to call K.clear_session() before building.

    Returns:
        Seq2SeqBundle with compiled `train_model`, `encoder_model`, and `decoder_model`.
    """
    if encoder_layers < 1:
        raise ValueError("encoder_layers must be >= 1")

    if clear_session:
        K.clear_session()

    prefix = f"e{encoder_layers}_{'attn' if use_attention else 'noattn'}"

    # ---------------- Encoder ----------------
    encoder_inputs = Input(shape=(max_text_len,), name=f"{prefix}_enc_input")
    enc_emb = Embedding(x_voc, embedding_dim, trainable=True, name=f"{prefix}_enc_emb")(encoder_inputs)

    x = enc_emb
    state_h = None
    state_c = None
    for layer_idx in range(1, encoder_layers + 1):
        enc_lstm = LSTM(
            latent_dim,
            return_sequences=True,
            return_state=True,
            dropout=dropout,
            recurrent_dropout=recurrent_dropout,
            name=f"{prefix}_enc_lstm_{layer_idx}",
        )
        x, state_h, state_c = enc_lstm(x)

    encoder_outputs = x

    # ---------------- Decoder (Training) ----------------
    decoder_inputs = Input(shape=(None,), name=f"{prefix}_dec_input")
    dec_emb_layer = Embedding(y_voc, embedding_dim, trainable=True, name=f"{prefix}_dec_emb")
    dec_emb = dec_emb_layer(decoder_inputs)

    decoder_lstm = LSTM(
        latent_dim,
        return_sequences=True,
        return_state=True,
        dropout=dropout,
        recurrent_dropout=recurrent_dropout,
        name=f"{prefix}_dec_lstm",
    )
    decoder_outputs, _, _ = decoder_lstm(dec_emb, initial_state=[state_h, state_c])

    attn_layer = None
    if use_attention:
        attn_layer = Attention(name=f"{prefix}_attention")
        attn_out = attn_layer([decoder_outputs, encoder_outputs])
        decoder_features = Concatenate(axis=-1, name=f"{prefix}_concat")([decoder_outputs, attn_out])
    else:
        decoder_features = decoder_outputs

    decoder_dense = TimeDistributed(
        Dense(y_voc, activation="softmax"),
        name=f"{prefix}_dense",
    )
    final_outputs = decoder_dense(decoder_features)

    train_model = Model([encoder_inputs, decoder_inputs], final_outputs, name=f"{prefix}_seq2seq")
    train_model.compile(
        optimizer="rmsprop",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # ---------------- Inference Models ----------------
    encoder_model = Model(
        inputs=encoder_inputs,
        outputs=[encoder_outputs, state_h, state_c],
        name=f"{prefix}_encoder_inf",
    )

    dec_step_input = Input(shape=(1,), name=f"{prefix}_dec_step_in")
    dec_state_h_in = Input(shape=(latent_dim,), name=f"{prefix}_dec_h_in")
    dec_state_c_in = Input(shape=(latent_dim,), name=f"{prefix}_dec_c_in")

    dec_emb_inf = dec_emb_layer(dec_step_input)
    dec_out_inf, state_h_inf, state_c_inf = decoder_lstm(
        dec_emb_inf, initial_state=[dec_state_h_in, dec_state_c_in]
    )

    if use_attention:
        enc_out_inf_in = Input(shape=(max_text_len, latent_dim), name=f"{prefix}_enc_out_in")
        attn_out_inf = attn_layer([dec_out_inf, enc_out_inf_in])
        dec_feat_inf = Concatenate(axis=-1, name=f"{prefix}_concat_inf")([dec_out_inf, attn_out_inf])
        dec_probs_inf = decoder_dense(dec_feat_inf)
        decoder_model = Model(
            inputs=[dec_step_input, enc_out_inf_in, dec_state_h_in, dec_state_c_in],
            outputs=[dec_probs_inf, state_h_inf, state_c_inf],
            name=f"{prefix}_decoder_inf",
        )
    else:
        dec_probs_inf = decoder_dense(dec_out_inf)
        decoder_model = Model(
            inputs=[dec_step_input, dec_state_h_in, dec_state_c_in],
            outputs=[dec_probs_inf, state_h_inf, state_c_inf],
            name=f"{prefix}_decoder_inf",
        )

    return Seq2SeqBundle(
        train_model=train_model,
        encoder_model=encoder_model,
        decoder_model=decoder_model,
        use_attention=use_attention,
        encoder_layers=encoder_layers,
        latent_dim=latent_dim,
        embedding_dim=embedding_dim,
        max_text_len=max_text_len,
    )


def prepare_teacher_forcing_io(
    X: np.ndarray, y: np.ndarray
) -> Tuple[list, np.ndarray]:
    """Create teacher-forcing inputs [X, y[:, :-1]] and shifted targets y[:, 1:, None]."""
    return [X, y[:, :-1]], y[:, 1:, None]
