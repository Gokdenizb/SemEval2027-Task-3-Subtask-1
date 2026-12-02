"""
Encode the target word of each usage with frozen xlm-roberta-large.

The model is not fine-tuned. Each usage contributes the hidden state of
the subwords that cover the target, pooled by the config. The publication
year, the language code, and any sense definition are not model inputs:
sense ids have to stay comparable across the ten time periods.

Importing this module loads torch and transformers. Scripts that only
cluster a saved cache should not import it.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from semeval_dwsi.config import EncoderSettings
from semeval_dwsi.data.schema import Usage
from semeval_dwsi.data.targets import TargetSpanError, resolve_span, select_window
from semeval_dwsi.embeddings.layers import vectors_from_batch

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreparedUsage:
    """Token ids for one usage and the positions of its target subwords."""

    usage_id: str
    input_ids: tuple[int, ...]
    target_positions: tuple[int, ...]


class TargetEncoder:
    """
    Frozen contextual encoder for target-word vectors.

    The transformer weights are loaded on the first call to encode.
    """

    def __init__(self, settings: EncoderSettings) -> None:
        """
        Store the encoder settings without loading weights yet.

        Inputs:
            settings: Model name, layer, pooling, window length, batch
                size, and device. The project default model is
                xlm-roberta-large.

        Outputs:
            An encoder whose model is loaded on the first encode call.
        """
        self.settings = settings
        self._tokenizer: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._device: Any = None

    def encode(self, usages: Sequence[Usage]) -> np.ndarray:
        """
        Embed the target word of every usage.

        Inputs:
            usages: Records in the order the rows should be returned.
                Each record must already have an alignable target span.

        Outputs:
            A float32 matrix of shape (n, hidden). Row i is the pooled
            target vector of usages[i]. An empty input returns shape (0, 0).
        """
        if not usages:
            return np.zeros((0, 0), dtype=np.float32)
        tokenizer, model = self._load()
        prepared = [self._prepare(tokenizer, usage) for usage in usages]
        logger.info(
            "Encoding %d usages with %s, layer %s, pooling %s.",
            len(prepared),
            self.settings.model_name,
            self.settings.layer,
            self.settings.pooling,
        )
        chunks = []
        batch_size = self.settings.batch_size
        for start in range(0, len(prepared), batch_size):
            batch = prepared[start : start + batch_size]
            chunks.append(self._encode_prepared(tokenizer, model, batch))
            done = min(start + batch_size, len(prepared))
            if start == 0 or done == len(prepared) or (start // batch_size) % 20 == 0:
                logger.info("Encoded %d/%d usages.", done, len(prepared))
        return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)

    def _load(self) -> tuple[Any, Any]:
        """
        Load the tokenizer and the frozen transformer.

        Inputs:
            None. self.settings names the checkpoint.

        Outputs:
            The fast tokenizer and the evaluation-mode model on the
            selected device. Later calls return the same objects.
        """
        if self._model is not None:
            return self._tokenizer, self._model
        import torch
        from transformers import AutoModel, AutoTokenizer

        device = resolve_device(self.settings.device, torch)
        kwargs: dict[str, str] = {}
        if self.settings.model_revision:
            kwargs["revision"] = self.settings.model_revision
        # from_pretrained reads the checkpoint from the local cache or
        # downloads it. use_fast is required: offset mapping aligns the
        # target characters to SentencePiece pieces.
        tokenizer = AutoTokenizer.from_pretrained(
            self.settings.model_name, use_fast=True, **kwargs
        )
        if not getattr(tokenizer, "is_fast", False):
            raise RuntimeError(
                f"{self.settings.model_name} did not load a fast tokenizer, "
                "so the target span cannot be aligned to subwords."
            )
        self._check_window(tokenizer)
        # AutoModel returns the encoder stack. It is used frozen: no labels
        # are passed and no optimizer is built.
        model = AutoModel.from_pretrained(self.settings.model_name, **kwargs)
        model.eval()
        model.to(device)
        self._tokenizer = tokenizer
        self._model = model
        self._torch = torch
        self._device = device
        return tokenizer, model

    def _check_window(self, tokenizer: Any) -> None:
        """
        Reject a window longer than the checkpoint allows.

        Inputs:
            tokenizer: The loaded fast tokenizer. Its model_max_length is
                the positional limit. Some tokenizers report a placeholder
                larger than any real limit; those values are ignored.

        Outputs:
            None. The function returns when the configured window fits.
        """
        limit = getattr(tokenizer, "model_max_length", None)
        if isinstance(limit, int) and limit < 100_000 and self.settings.max_length > limit:
            raise RuntimeError(
                f"max_length {self.settings.max_length} exceeds the model limit of {limit}."
            )

    def _prepare(self, tokenizer: Any, usage: Usage) -> PreparedUsage:
        """
        Tokenize one sentence and keep a window around the target.

        Inputs:
            tokenizer: Fast tokenizer with offset mapping.
            usage: The sentence and the target location.

        Outputs:
            Token ids and the positions of the target subwords inside them.
        """
        try:
            char_start, char_end = resolve_span(usage)
        except TargetSpanError:
            raise
        # The tokenizer returns ids and character offsets for every piece.
        # Truncation is off; select_window cuts around the target so a long
        # sentence cannot drop the word off the left edge.
        encoded = tokenizer(
            usage.sentence,
            add_special_tokens=True,
            truncation=False,
            return_offsets_mapping=True,
            return_attention_mask=False,
        )
        try:
            window = select_window(
                encoded["input_ids"],
                encoded["offset_mapping"],
                char_start,
                char_end,
                self.settings.max_length,
            )
        except ValueError as exc:
            raise TargetSpanError(str(exc), usage.usage_id) from exc
        return PreparedUsage(usage.usage_id, window.input_ids, window.target_positions)

    def _encode_prepared(
        self, tokenizer: Any, model: Any, prepared: list[PreparedUsage]
    ) -> np.ndarray:
        """
        Encode one batch, splitting it if the GPU runs out of memory.

        Inputs:
            tokenizer: Used only to pad the batch.
            model: Frozen transformer.
            prepared: Windows for this batch.

        Outputs:
            Float matrix of shape (batch, hidden).
        """
        try:
            return self._forward_batch(tokenizer, model, prepared)
        except RuntimeError as exc:
            if not _is_out_of_memory(exc) or len(prepared) == 1:
                raise
            # empty_cache releases reserved accelerator memory before the retry.
            _release_device_cache(self._torch, self._device)
            middle = len(prepared) // 2
            left = self._encode_prepared(tokenizer, model, prepared[:middle])
            right = self._encode_prepared(tokenizer, model, prepared[middle:])
            return np.concatenate([left, right], axis=0)

    def _forward_batch(
        self, tokenizer: Any, model: Any, prepared: list[PreparedUsage]
    ) -> np.ndarray:
        """
        Run one padded batch and pool the target positions.

        Inputs:
            tokenizer: Pads input ids and builds the attention mask.
            model: Frozen transformer.
            prepared: Windows for this batch.

        Outputs:
            Float matrix of shape (batch, hidden).
        """
        features = [{"input_ids": list(item.input_ids)} for item in prepared]
        # pad builds a rectangular input_ids tensor and an attention mask.
        # Padding is on the right, so target positions still index the
        # unpadded prefix of each row.
        batched = tokenizer.pad(features, padding=True, return_tensors="pt")
        model_inputs = {
            "input_ids": batched["input_ids"].to(self._device),
            "attention_mask": batched["attention_mask"].to(self._device),
        }
        lengths = batched["attention_mask"].sum(dim=1).tolist()
        need_states = self.settings.layer != "last"
        torch = self._torch
        with torch.inference_mode():
            if self._device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    # The forward inputs are token ids and the mask. Year,
                    # language, and definition are not passed in.
                    outputs = model(**model_inputs, output_hidden_states=need_states)
            else:
                outputs = model(**model_inputs, output_hidden_states=need_states)
            layer_batch = self._layer_numpy(outputs)
        return vectors_from_batch(
            layer_batch,
            lengths=[int(length) for length in lengths],
            target_positions=[item.target_positions for item in prepared],
            pooling=self.settings.pooling,
            usage_ids=[item.usage_id for item in prepared],
        )

    def _layer_numpy(self, outputs: Any) -> np.ndarray:
        """
        Copy the requested hidden layers to a NumPy stack.

        Inputs:
            outputs: Transformer output. last_hidden_state is the final
                layer. hidden_states includes the embedding at index 0
                when output_hidden_states was requested.

        Outputs:
            Array of shape (layers, batch, seq, dim). "last" has one
            layer. "mean_last_4" has four. An integer layer has one.
        """
        torch = self._torch
        layer = self.settings.layer
        if layer == "last":
            chosen = (outputs.last_hidden_state,)
        else:
            states = outputs.hidden_states
            if states is None:
                raise RuntimeError("The model did not return hidden states.")
            if layer == "mean_last_4":
                chosen = states[-4:]
            else:
                chosen = (states[_hidden_state_index(layer, len(states))],)
        # stack joins the selected layers on a new leading axis, then the
        # copy to CPU leaves the pooling code independent of torch.
        return torch.stack(tuple(chosen)).float().cpu().numpy()


def resolve_device(requested: str, torch_module: Any) -> Any:
    """
    Choose the torch device.

    Inputs:
        requested: "auto", "cpu", "mps", or a CUDA device string.
        torch_module: The imported torch module. Passing it keeps this
            function free of its own import.

    Outputs:
        A torch.device. "auto" selects CUDA, then Apple MPS, then CPU.
    """
    if requested == "auto":
        if torch_module.cuda.is_available():
            return torch_module.device("cuda")
        mps = getattr(torch_module.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch_module.device("mps")
        return torch_module.device("cpu")
    return torch_module.device(requested)


def _release_device_cache(torch_module: Any, device: Any) -> None:
    """
    Free reserved memory on the accelerator that just ran out of memory.

    Inputs:
        torch_module: The imported torch module.
        device: The device used for the failed batch.

    Outputs:
        None. CUDA or MPS reserved memory is released when that device
        exposes an empty_cache function.
    """
    if device.type == "cuda":
        torch_module.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch_module, "mps"):
        torch_module.mps.empty_cache()


def _hidden_state_index(layer: str | int, n_states: int) -> int:
    """
    Map a layer specifier onto an index of hidden_states.

    Inputs:
        layer: A non-zero integer. Positive values count transformer
            layers, and hidden_states[0] is the embedding, so layer 1 is
            index 1. Negative values index from the end.
        n_states: Length of hidden_states, including the embedding.

    Outputs:
        An index that can be applied to hidden_states.
    """
    index = int(layer)
    position = index if index > 0 else n_states + index
    if not 0 <= position < n_states:
        raise ValueError(
            f"Layer {layer} is outside the model, which returned {n_states} states."
        )
    return index if index < 0 else position


def _is_out_of_memory(exc: BaseException) -> bool:
    """
    Detect an accelerator out-of-memory failure.

    Inputs:
        exc: RuntimeError raised by the model forward.

    Outputs:
        True when the message describes an out-of-memory condition.
    """
    text = str(exc).lower()
    return "out of memory" in text or ("cuda" in text and "memory" in text)
