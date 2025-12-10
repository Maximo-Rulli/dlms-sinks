# coding=utf-8
# Copyright 2024 The Dream team, HKUNLP Group and the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import warnings
import copy
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.distributions as dists
from torch.nn import functional as F
from transformers import __version__
from transformers.generation.configuration_utils import (
    GenerationConfig
)
from transformers.utils import (
    ModelOutput,
    is_torchdynamo_compiling,
    logging,
)

logger = logging.get_logger(__name__)



#def sink_metric_epsilon_generation(attention_weights, epsilon=0.0, exclude_self=False):
#    """
#    Compute sink positions from attention weights.
#    
#    Args:
#        attention_weights: (L, H, S, S) tensor from current forward pass
#        epsilon: threshold for sink detection
#        exclude_self: if True, zero diagonal and renormalize
#    
#    Returns:
#        dict with 'is_sink' (S,) boolean tensor indicating sink positions
#    """
#    if len(attention_weights.shape) == 5:
#        attention_weights = attention_weights[0]
#    
#    L, H, S, *_ = attention_weights.shape
#    W = attention_weights.unsqueeze(0)  # (1, L, H, S, S)
#    
#    A = W.mean(dim=(1, 2))  # (1, S, S)
#    
#    if exclude_self:
#        I = torch.eye(S, device=A.device, dtype=A.dtype).unsqueeze(0)
#        A = A * (1.0 - I)
#    
#    row_sums = A.sum(dim=-1, keepdim=True).clamp(min=1e-12)
#    A = A / row_sums
#    
#    incoming = A.sum(dim=-2)
#    bar_A = incoming.mean(dim=0)
#    
#    total = bar_A.sum()
#    denom = max(bar_A.numel() - 1, 1)
#    others_mean = (total - bar_A) / denom
#    delta = bar_A - others_mean
#    is_sink = delta > epsilon
#    
#    return {"is_sink": is_sink, "delta": delta, "bar_A": bar_A}

#def sink_metric_epsilon_generation(attention_weights, epsilon=1000.0, exclude_self=False):
#    """
#    Compute sink positions from attention weights efficiently, avoiding GPU OOM.
#
#    Args:
#        attention_weights: tuple of length L, each tensor shaped (B, H, S, S)
#                           typically from model(..., output_attentions=True)
#        epsilon: float, threshold multiplier (acts as z-score cutoff)
#        exclude_self: bool, whether to zero self-attention diagonal
#
#    Returns:
#        dict with:
#            - 'is_sink': (S,) boolean tensor (on CPU)
#    """
#    with torch.no_grad():
#        accum = None
#        for attn_l in attention_weights:
#            # attn_l: (B, H, S, S)
#            a = attn_l[0].float()  # take first batch element
#            if exclude_self:
#                S = a.shape[-1]
#                idx = torch.arange(S, device=a.device)
#                a[:, idx, idx] = 0.0
#            a = a.mean(0)  # mean over heads -> (S, S)
#            a = a.to('cpu', non_blocking=True)  # move to CPU immediately
#            accum = a if accum is None else accum + a
#            del a
#
#        # average across layers -> (S, S)
#        mean_attn = accum / max(1, len(attention_weights))
#        col = mean_attn.mean(0)  # per-token incoming attention (S,)
#
#        thr = col.mean() + epsilon * col.std(unbiased=False)
#        is_sink = (col > thr)
#
#        return {"is_sink": is_sink}

def sink_metric_epsilon_generation(attention_weights, epsilon=0.0, exclude_self=False, top_k=1):
    """
    Compute sink positions from attention weights efficiently, avoiding GPU OOM.

    Args:
        attention_weights: tuple of length L, each tensor shaped (B, H, S, S)
                           typically from model(..., output_attentions=True)
        epsilon: float, threshold multiplier (acts as z-score cutoff)
        exclude_self: bool, whether to zero self-attention diagonal
        top_k: int or None, if specified, returns only the top k sinks

    Returns:
        dict with:
            - 'is_sink': (S,) boolean tensor (on CPU)
    """
    with torch.no_grad():
        accum = None
        for attn_l in attention_weights:
            # attn_l: (B, H, S, S)
            a = attn_l[0].float()  # take first batch element
            if exclude_self:
                S = a.shape[-1]
                idx = torch.arange(S, device=a.device)
                a[:, idx, idx] = 0.0
            a = a.mean(0)  # mean over heads -> (S, S)
            a = a.to('cpu', non_blocking=True)  # move to CPU immediately
            accum = a if accum is None else accum + a
            del a

        # average across layers -> (S, S)
        mean_attn = accum / max(1, len(attention_weights))
        col = mean_attn.mean(0)  # per-token incoming attention (S,)

        thr = col.mean() + epsilon * col.std(unbiased=False)
        is_sink = (col > thr)

        # We want to take only top-k of detected sinks
        if top_k is not None:
            # Find the indices of all sinks that passed the initial threshold
            sink_indices = torch.where(is_sink)[0]
            
            # Proceed only if any sinks were found
            if sink_indices.numel() > 0:
                # Get the attention scores of ONLY the identified sinks
                sink_scores = col[sink_indices]
                
                # Determine how many sinks to select (cannot be more than found)
                num_to_select = min(top_k, sink_indices.numel())
                
                # Find the top k scores among the sinks
                _, top_sink_relative_indices = torch.topk(sink_scores, k=num_to_select)
                
                # Map these back to the original sequence indices
                top_sink_absolute_indices = sink_indices[top_sink_relative_indices]
                
                # Create a new, all-False mask
                new_is_sink = torch.zeros_like(is_sink)
                # Set only the top-k sink positions to True
                new_is_sink[top_sink_absolute_indices] = True
                is_sink = new_is_sink
            else:
                # If no sinks were found initially, return an all-False mask
                is_sink = torch.zeros_like(is_sink)

        return {"is_sink": is_sink}

def _memory_efficient_sink_metric(attentions_tuple, epsilon=3.0, exclude_self=False, top_k_mask=None):
    """
    A memory-efficient version of sink metric calculation that avoids stacking all attention heads.
    It computes the mean attention iteratively.

    Args:
        attentions_tuple: A tuple of attention tensors from the model's output.
                          Each tensor has shape (B, H, S, S).
        epsilon: Additive threshold for sink detection.
        exclude_self: If True, zero the diagonal and renormalize per row.
        top_k_mask: int or None, if specified, returns only the top k sinks.

    Returns:
        A dictionary with sink metrics, including the final 'is_sink' mask.
    """
    if not attentions_tuple:
        return {}

    first_attn = attentions_tuple[0]
    B, H, S, _ = first_attn.shape
    device = first_attn.device
    dtype = first_attn.dtype
    num_layers = len(attentions_tuple)

    if B > 1:
        raise NotImplementedError("Memory-efficient sink metric currently supports batch size of 1.")

    # Initialize an accumulator for the sum of all attention maps.
    sum_A = torch.zeros((S, S), device=device, dtype=dtype)

    # Iterate over each layer's attention tensor and accumulate the sum.
    for layer_attn in attentions_tuple:
        # layer_attn shape is (1, H, S, S). Sum across batch and head dimensions.
        sum_A += layer_attn.sum(dim=(0, 1))

    # Calculate the final average attention map by dividing by the total number of heads.
    total_heads = num_layers * H
    A = sum_A / total_heads

    # Mask self-attention and renormalize per row.
    if exclude_self:
        I = torch.eye(S, device=A.device, dtype=A.dtype)
        A = A * (1.0 - I)

    # Row-normalize (rows are queries; sum over columns -> 1).
    row_sums = A.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    A = A / row_sums

    # Incoming attention per position.
    incoming = A.sum(dim=-2) # Shape: (S,)
    bar_A = incoming

    # Mean of "other tokens" for each position j.
    total = bar_A.sum()
    S_eff = bar_A.numel()
    denom = max(S_eff - 1, 1)
    others_mean = (total - bar_A) / denom

    delta = bar_A - others_mean
    is_sink = delta > epsilon

    # 
    if top_k_mask is not None:
        # Find the indices of all sinks that passed the initial threshold
        sink_indices = torch.where(is_sink)[0]
        
        # Proceed only if any sinks were found
        if sink_indices.numel() > 0:
            # Get the 'delta' scores of ONLY the identified sinks
            sink_scores = delta[sink_indices]
            
            # Determine how many sinks to select (cannot be more than found)
            num_to_select = min(top_k_mask, sink_indices.numel())
            
            # Find the top k scores among the sinks
            _, top_sink_relative_indices = torch.topk(sink_scores, k=num_to_select)
            
            # Map these back to the original sequence indices
            top_sink_absolute_indices = sink_indices[top_sink_relative_indices]
            
            # Create a new, all-False mask
            new_is_sink = torch.zeros_like(is_sink)
            # Set only the top-k sink positions to True
            new_is_sink[top_sink_absolute_indices] = True
            is_sink = new_is_sink
        else:
            # If no sinks were found initially, ensure is_sink is all-False
            is_sink = torch.zeros_like(is_sink)
    

    return {
        "bar_A": bar_A,
        "others_mean": others_mean,
        "delta": delta,
        "is_sink": is_sink
    }



def top_p_logits(logits, top_p=None):
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    sorted_indices_to_remove = cumulative_probs > top_p
    # Shift the indices to the right to keep the first token above the threshold
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = 0

    mask = torch.zeros_like(logits, dtype=torch.bool, device=logits.device)
    mask = mask.scatter_(-1, sorted_indices, sorted_indices_to_remove)
    logits = logits.masked_fill(mask, torch.finfo(logits.dtype).min)
    return logits

def top_k_logits(logits, top_k=None):
    top_k = min(top_k, logits.size(-1))  # Safety check
    # Remove all tokens with a probability less than the last token of the top-k
    indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
    logits = logits.masked_fill(indices_to_remove, torch.finfo(logits.dtype).min)
    return logits


def sample_tokens(logits, temperature=0.0, top_p=None, top_k=None, margin_confidence=False, neg_entropy=False):

    if temperature > 0:
        logits = logits / temperature
    if top_p is not None and top_p < 1:
        logits = top_p_logits(logits, top_p)
    if top_k is not None:
        logits = top_k_logits(logits, top_k)
    probs = torch.softmax(logits, dim=-1)

    if temperature > 0:
        try:
            x0 = dists.Categorical(probs=probs).sample()
            confidence = torch.gather(probs, -1, x0.unsqueeze(-1)).squeeze(-1)
        except:
            confidence, x0 = probs.max(dim=-1)
    else:
        confidence, x0 = probs.max(dim=-1)
    
    if margin_confidence:
        sorted_probs, _ = torch.sort(probs, dim=-1, descending=True)
        # Extract top1 and top2 probabilities
        top1_probs = sorted_probs[:, 0] 
        top2_probs = sorted_probs[:, 1] 
        # Calculate confidence as top1 - top2
        confidence = top1_probs - top2_probs 
    
    if neg_entropy:
        epsilon = 1e-10
        log_probs = torch.log(probs + epsilon)
        confidence = torch.sum(probs * log_probs, dim=-1)
    
    return confidence, x0


@dataclass
class DreamModelOutput(ModelOutput):
    sequences: torch.LongTensor = None
    history: Optional[Tuple[torch.FloatTensor]] = None


class DreamGenerationConfig(GenerationConfig):
    def __init__(self, **kwargs):
        self.temperature: float = kwargs.pop("temperature", 0.0)
        self.top_p: Optional[float] = kwargs.pop("top_p", None)
        self.top_k: Optional[int] = kwargs.pop("top_k", None)
        self.max_length = kwargs.pop("max_length", 20)
        self.max_new_tokens = kwargs.pop("max_new_tokens", None)
        # diffusion specific params
        self.eps: float = kwargs.pop("eps", 1e-3)
        self.steps: int = kwargs.pop("steps", 512)
        self.alg: str = kwargs.pop("alg", 'origin')
        self.alg_temp: Optional[float] = kwargs.pop("alg_temp", None)

        # Parameters that define the output variables of `generate`
        self.num_return_sequences: int = kwargs.pop("num_return_sequences", 1)
        self.return_dict_in_generate: bool = kwargs.pop("return_dict_in_generate", False)
        self.output_history: bool = kwargs.pop("output_history", False)

        # Special tokens that can be used at generation time
        self.mask_token_id = kwargs.pop("mask_token_id", None)
        self.pad_token_id = kwargs.pop("pad_token_id", None)
        self.bos_token_id = kwargs.pop("bos_token_id", None)
        self.eos_token_id = kwargs.pop("eos_token_id", None)

        # Wild card
        self.generation_kwargs = kwargs.pop("generation_kwargs", {})

        # The remaining attributes do not parametrize `.generate()`, but are informative and/or used by the hub
        # interface.
        self._from_model_config = kwargs.pop("_from_model_config", False)
        self._commit_hash = kwargs.pop("_commit_hash", None)
        self.transformers_version = kwargs.pop("transformers_version", __version__)

        # Additional attributes without default values
        if not self._from_model_config:
            # we don't want to copy values from the model config if we're initializing a `GenerationConfig` from a
            # model's default configuration file
            for key, value in kwargs.items():
                try:
                    setattr(self, key, value)
                except AttributeError as err:
                    logger.error(f"Can't set {key} with value {value} for {self}")
                    raise err

        # Validate the values of the attributes
        self.validate(is_init=True)

    def validate(self, is_init=False):
        pass

class DreamGenerationMixin:
    @staticmethod
    def _expand_inputs_for_generation(
        expand_size: int = 1,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.LongTensor] = None
    ) -> Tuple[torch.LongTensor, Dict[str, Any]]:
        """Expands tensors from [batch_size, ...] to [batch_size * expand_size, ...]"""
        # Do not call torch.repeat_interleave if expand_size is 1 because it clones
        # the input tensor and thus requires more memory although no change is applied
        if expand_size == 1:
            return input_ids, attention_mask
        if input_ids is not None:
            input_ids = input_ids.repeat_interleave(expand_size, dim=0)
        if attention_mask is not None:
            attention_mask = attention_mask.repeat_interleave(expand_size, dim=0)
        return input_ids, attention_mask

    def _validate_generated_length(self, generation_config, input_ids_length, has_default_max_length):
        """Performs validation related to the resulting generated length"""

        # Can't throw warnings/exceptions during compilation
        if is_torchdynamo_compiling():
            return

        # 1. Max length warnings related to poor parameterization
        if has_default_max_length and generation_config.max_new_tokens is None and generation_config.max_length == 20:
            # 20 is the default max_length of the generation config
            warnings.warn(
                f"Using the model-agnostic default `max_length` (={generation_config.max_length}) to control the "
                "generation length. We recommend setting `max_new_tokens` to control the maximum length of the "
                "generation.",
                UserWarning,
            )
        if input_ids_length >= generation_config.max_length:
            input_ids_string = "input_ids"
            raise ValueError(
                f"Input length of {input_ids_string} is {input_ids_length}, but `max_length` is set to"
                f" {generation_config.max_length}. This can lead to unexpected behavior. You should consider"
                " increasing `max_length` or, better yet, setting `max_new_tokens`."
            )

    def _prepare_generated_length(
        self,
        generation_config,
        has_default_max_length,
        input_ids_length,
    ):
        """Prepared max and min length in generation configs to avoid clashes between similar attributes"""

        if generation_config.max_new_tokens is not None:
            if not has_default_max_length and generation_config.max_length is not None:
                logger.warning(
                    f"Both `max_new_tokens` (={generation_config.max_new_tokens}) and `max_length`(="
                    f"{generation_config.max_length}) seem to have been set. `max_new_tokens` will take precedence. "
                    "Please refer to the documentation for more information. "
                    "(https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)"
                )
            generation_config.max_length = generation_config.max_new_tokens + input_ids_length

        elif has_default_max_length:
            if generation_config.max_length == DreamGenerationConfig().max_length:
                generation_config.max_length = generation_config.max_length + input_ids_length
                max_position_embeddings = getattr(self.config, "max_position_embeddings", None)
                if max_position_embeddings is not None:
                    generation_config.max_length = min(generation_config.max_length, max_position_embeddings)

        return generation_config

    def _prepare_generation_config(
        self, generation_config: Optional[DreamGenerationConfig], **kwargs: Dict
    ) -> DreamGenerationConfig:
        """
        Prepares the base generation config, then applies any generation configuration options from kwargs. This
        function handles retrocompatibility with respect to configuration files.
        """
        # priority: `generation_config` argument > `model.generation_config` (the default generation config)
        using_model_generation_config = False
        if generation_config is None:
            generation_config = DreamGenerationConfig.from_model_config(self.config)
            using_model_generation_config = True

        # `torch.compile` can't compile `copy.deepcopy`, arguments in `kwargs` that are part of `generation_config`
        # will mutate the object with `.update`. As such, passing these arguments through `kwargs` is disabled -- an
        # exception will be raised in `_validate_model_kwargs`
        if not is_torchdynamo_compiling():
            generation_config = copy.deepcopy(generation_config)
            _kwargs = generation_config.update(**kwargs)
            # If `generation_config` is provided, let's fallback ALL special tokens to the default values for the model
            if not using_model_generation_config:
                if generation_config.bos_token_id is None:
                    generation_config.bos_token_id = self.generation_config.bos_token_id
                if generation_config.eos_token_id is None:
                    generation_config.eos_token_id = self.generation_config.eos_token_id
                if generation_config.pad_token_id is None:
                    generation_config.pad_token_id = self.generation_config.pad_token_id
                if generation_config.mask_token_id is None:
                    generation_config.mask_token_id = self.generation_config.mask_token_id

        return generation_config

    def _prepare_special_tokens(
        self,
        generation_config: DreamGenerationConfig,
        device: Optional[Union[torch.device, str]] = None,
    ):
        """
        Prepares the special tokens for generation, overwriting the generation config with their processed versions
        converted to tensor.

        Note that `generation_config` is changed in place and stops being serializable after this method is called.
        That is no problem if called within `generate` (`generation_config` is a local copy that doesn't leave the
        function). However, if called outside `generate`, consider creating a copy of `generation_config` first.
        """

        # Convert special tokens to tensors
        def _tensor_or_none(token, device=None):
            if token is None:
                return token

            device = device if device is not None else self.device
            if isinstance(token, torch.Tensor):
                return token.to(device)
            return torch.tensor(token, device=device, dtype=torch.long)

        bos_token_tensor = _tensor_or_none(generation_config.bos_token_id, device=device)
        eos_token_tensor = _tensor_or_none(generation_config.eos_token_id, device=device)
        pad_token_tensor = _tensor_or_none(generation_config.pad_token_id, device=device)
        mask_token_tensor = _tensor_or_none(generation_config.mask_token_id, device=device)

        # We can have more than one eos token. Always treat it as a 1D tensor (when it exists).
        if eos_token_tensor is not None and eos_token_tensor.ndim == 0:
            eos_token_tensor = eos_token_tensor.unsqueeze(0)

        # Set pad token if unset (and there are conditions to do so)
        if pad_token_tensor is None and eos_token_tensor is not None:
            pad_token_tensor = eos_token_tensor[0]
            logger.warning(f"Setting `pad_token_id` to `eos_token_id`:{pad_token_tensor} for open-end generation.")

        # Update generation config with the updated special tokens tensors
        # NOTE: this must be written into a different attribute name than the one holding the original special tokens
        # (in their non-tensor form), in order to enable end-to-end compilation. See
        # https://pytorch.org/docs/stable/torch.compiler_cudagraph_trees.html#limitations
        generation_config._bos_token_tensor = bos_token_tensor
        generation_config._eos_token_tensor = eos_token_tensor
        generation_config._pad_token_tensor = pad_token_tensor
        generation_config._mask_token_tensor = mask_token_tensor

    @torch.no_grad()
    def diffusion_generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        generation_config: Optional[DreamGenerationConfig] = None,
        enable_sink_masking: bool = True, 
        sink_epsilon: float = 0.3,           
        sink_exclude_self: bool = False,
        sink_top_k: Optional[int] = None,
        **kwargs,
    ) -> Union[DreamModelOutput, torch.LongTensor]:
        # 1. Handle `generation_config` and kwargs that might update it, and validate the `.generate()` call
        generation_config = self._prepare_generation_config(generation_config, **kwargs)
        generation_tokens_hook_func = kwargs.pop("generation_tokens_hook_func", lambda step, x, logits: x)
        generation_logits_hook_func = kwargs.pop("generation_logits_hook_func", lambda step, x, logits: logits)

        # 2. Define model inputs
        assert inputs is not None
        input_ids = inputs
        device = input_ids.device
        attention_mask = kwargs.pop("attention_mask", None)
        self._prepare_special_tokens(generation_config, device=device)

        # 3. Prepare `max_length`.
        input_ids_length = input_ids.shape[-1]
        has_default_max_length = kwargs.get("max_length") is None and generation_config.max_length is not None
        generation_config = self._prepare_generated_length(
            generation_config=generation_config,
            has_default_max_length=has_default_max_length,
            input_ids_length=input_ids_length,
        )

        self._validate_generated_length(generation_config, input_ids_length, has_default_max_length)
        
        # 4. Check input_ids
        if not is_torchdynamo_compiling() and self.device.type != input_ids.device.type:
            warnings.warn(
                "You are calling .generate() with the `input_ids` being on a device type different"
                f" than your model's device. `input_ids` is on {input_ids.device.type}, whereas the model"
                f" is on {self.device.type}. You may experience unexpected behaviors or slower generation."
                " Please make sure that you have put `input_ids` to the"
                f" correct device by calling for example input_ids = input_ids.to('{self.device.type}') before"
                " running `.generate()`.",
                UserWarning,
            )
        if (
            hasattr(generation_config, "pad_token_id") and
            torch.any(input_ids == generation_config.pad_token_id) and 
            attention_mask is None
        ):
            warnings.warn(
                "Padding was detected but no attention mask is passed here. For correct "
                "generation results, please set `attention_mask` when batch-padding inputs.",
                UserWarning,
            )

        input_ids, attention_mask = self._expand_inputs_for_generation(
            expand_size=generation_config.num_return_sequences,
            input_ids=input_ids,
            attention_mask=attention_mask 
        )

        result = self._sample(
            input_ids,
            attention_mask=attention_mask,
            generation_config=generation_config,
            generation_tokens_hook_func=generation_tokens_hook_func,
            generation_logits_hook_func=generation_logits_hook_func,
            enable_sink_masking=enable_sink_masking,      
            sink_epsilon=sink_epsilon,                    
            sink_exclude_self=sink_exclude_self,
            sink_top_k=sink_top_k,
        )
        return result

    def _sample(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.LongTensor],
        generation_config: DreamGenerationConfig,
        generation_tokens_hook_func,
        generation_logits_hook_func,
        enable_sink_masking: bool = True,
        sink_epsilon: float = 0.3,
        sink_exclude_self: bool = False,
        sink_top_k: Optional[int] = None,
    ) -> Union[DreamModelOutput, torch.LongTensor]:
        # init values
        output_history = generation_config.output_history
        return_dict_in_generate = generation_config.return_dict_in_generate
        max_length = generation_config.max_length
        mask_token_id = generation_config.mask_token_id
        steps = generation_config.steps
        eps = generation_config.eps
        alg = generation_config.alg
        alg_temp = generation_config.alg_temp
        temperature = generation_config.temperature
        top_p = generation_config.top_p
        top_k = generation_config.top_k

        histories = [] if (return_dict_in_generate and output_history) else None

        # pad input_ids to max_length
        x = F.pad(input_ids, (0, max_length - input_ids.shape[1]), value=mask_token_id)

        # Store whether we're using full attention (no padding)
        use_full_attention = False

        random_attention = False
        num_att_tokens = 5
        
        if attention_mask is not None and torch.any(attention_mask == 0.0):
            # we do not mask the [MASK] tokens so value = 1.0
            attention_mask = F.pad(attention_mask, (0, max_length - attention_mask.shape[1]), value=1.0)
            tok_idx = attention_mask.long().cumsum(-1) - 1
            tok_idx.masked_fill_(attention_mask == 0, 1)
            # attention_mask is of shape [B, N]
            # broadcast to [B, 1, N, N]
            attention_mask = torch.logical_and(
                attention_mask.unsqueeze(1).unsqueeze(-2),
                attention_mask.unsqueeze(1).unsqueeze(-1),
            )
        else:
            # Create a proper tensor mask for full attention instead of string
            tok_idx = None
            batch_size = x.shape[0]
            seq_len = x.shape[1]
            # Create boolean tensor for full attention [B, 1, N, N]
            attention_mask = torch.ones(batch_size, 1, seq_len, seq_len, 
                                       dtype=torch.bool, device=x.device)
            use_full_attention = True

        timesteps = torch.linspace(1, eps, steps + 1, device=x.device)

        # this allows user-defined token control of the intermediate steps
        x = generation_tokens_hook_func(None, x, None)
        
        # ============================================================
        # ATTENTION MASKING: Initialize (for both sink and random)
        # ============================================================
        if enable_sink_masking or random_attention:
            # Store original attention mask (now always a tensor)
            original_attention_mask = attention_mask.clone()
            # Track statistics
            masking_stats = []
        # ============================================================
        
        for i in range(steps):
            mask_index = (x == mask_token_id)
            
            # ============================================================
            # ATTENTION MASKING: Forward pass with attention output
            # ============================================================
            if enable_sink_masking or random_attention:
                outputs = self(x, attention_mask, tok_idx, output_attentions=True)
                logits = outputs.logits
                attention_weights = outputs.attentions  # Tuple of (L, B, H, S, S) or similar
            else:
                logits = self(x, attention_mask, tok_idx).logits
            # ============================================================
            
            logits = torch.cat([logits[:,:1], logits[:, :-1]], dim=1)

            # this allows user-defined logits control of the intermediate steps
            logits = generation_logits_hook_func(i, x, logits)

            mask_logits = logits[mask_index]
            t = timesteps[i]
            s = timesteps[i + 1]
        
            if alg == 'origin':
                p_transfer = 1 - s / t if i < steps - 1 else 1
                x0 = torch.zeros_like(x[mask_index], device=self.device, dtype=torch.long) + mask_token_id
                transfer_index_t_s = torch.rand(*x0.shape, device=self.device) < p_transfer
                _, x0[transfer_index_t_s]= sample_tokens(mask_logits[transfer_index_t_s], temperature=temperature, top_p=top_p, top_k=top_k)
                x[mask_index] = x0.clone()
            else:
                if alg == 'maskgit_plus':
                    confidence, x0 = sample_tokens(mask_logits, temperature=temperature, top_p=top_p, top_k=top_k)
                elif alg == 'topk_margin':
                    confidence, x0 = sample_tokens(mask_logits, temperature=temperature, top_p=top_p, top_k=top_k, margin_confidence=True)
                elif alg == 'entropy':
                    confidence, x0 = sample_tokens(mask_logits, temperature, top_p=top_p, top_k=top_k, neg_entropy=True)
                else:
                    raise RuntimeError(f"Unknown alg: {alg}")
                num_mask_token = mask_index.sum() / mask_index.shape[0]
                number_transfer_tokens = int(num_mask_token * (1 - s / t)) if i < steps - 1 else int(num_mask_token)
                full_confidence = torch.full_like(x, -torch.inf, device=self.device, dtype=logits.dtype)
                full_confidence[mask_index] = confidence
                if number_transfer_tokens > 0:
                    if alg_temp is None or alg_temp == 0:
                        _, transfer_index = torch.topk(full_confidence, number_transfer_tokens)
                    else:
                        full_confidence = full_confidence / alg_temp
                        full_confidence = F.softmax(full_confidence, dim=-1)
                        transfer_index = torch.multinomial(full_confidence, num_samples=number_transfer_tokens)
                    x_ = torch.zeros_like(x, device=self.device, dtype=torch.long) + mask_token_id
                    x_[mask_index] = x0.clone()
                    row_indices = torch.arange(x.size(0), device=self.device).unsqueeze(1).expand_as(transfer_index)
                    x[row_indices,transfer_index] = x_[row_indices,transfer_index]

            # this allows user-defined token control of the intermediate steps
            x = generation_tokens_hook_func(i, x, logits)

            # ============================================================
            # ATTENTION MASKING: Compute masked positions and update mask for NEXT iteration
            # ============================================================
            if (enable_sink_masking or random_attention) and i < steps - 1:  
                seq_len = x.shape[1]
                batch_size = x.shape[0]
                
                if random_attention:
                    # ============================================================
                    # RANDOM ATTENTION: Randomly select tokens to mask
                    # ============================================================
                    # Randomly select num_att_tokens positions to remask
                    random_indices = torch.randperm(seq_len, device=x.device)[:num_att_tokens]
                    is_masked = torch.zeros(seq_len, dtype=torch.bool, device=x.device)
                    is_masked[random_indices] = True
                    
                    n_masked = is_masked.sum().item()
                    masking_stats.append({
                        'step': i,
                        'n_masked': n_masked,
                        'masked_positions': random_indices.cpu().tolist(),
                        'type': 'random'
                    })
                    
                    if n_masked > 0:
                        # Create mask: zero out attention TO masked positions
                        attention_block_mask = torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool)
                        attention_block_mask[:, random_indices] = False
                        
                        # Combine with original attention_mask
                        attention_block_mask_4d = attention_block_mask.unsqueeze(0).unsqueeze(0).repeat(batch_size, 1, 1, 1)
                        attention_mask = torch.logical_and(original_attention_mask, attention_block_mask_4d)
                    # ============================================================
                    
                elif enable_sink_masking:
                    # ============================================================
                    # SINK MASKING: Use sink detection to mask tokens
                    # ============================================================
                    if attention_weights is not None:
                        # Convert to (L, H, S, S) format
                        aw = attention_weights if isinstance(attention_weights, tuple) else (attention_weights,)

                        # Compute sinks
                        sink_result = _memory_efficient_sink_metric(
                            aw, 
                            epsilon=sink_epsilon,
                            exclude_self=sink_exclude_self,
                            top_k_mask=sink_top_k
                        )
                        is_sink = sink_result['is_sink']  # (S,) boolean tensor
                        n_sinks = is_sink.sum().item()
                        masking_stats.append({
                            'step': i,
                            'n_masked': n_sinks,
                            'masked_positions': is_sink.nonzero(as_tuple=True)[0].cpu().tolist(),
                            'type': 'sink'
                        })
                        
                        if n_sinks > 0:
                            # Create sink mask: zero out attention TO sink positions
                            sink_mask = torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool)
                            
                            # Zero out columns corresponding to sinks (prevent attending TO sinks)
                            sink_indices = is_sink.nonzero(as_tuple=True)[0]
                            sink_mask[:, sink_indices] = False
                            
                            # Combine with original attention_mask
                            sink_mask_4d = sink_mask.unsqueeze(0).unsqueeze(0).repeat(batch_size, 1, 1, 1)
                            attention_mask = torch.logical_and(original_attention_mask, sink_mask_4d)
                            
                        del aw, sink_result, is_sink
                    # ============================================================
            # ============================================================

            if histories is not None:
                histories.append(x.clone())
        
        # ============================================================
        # ATTENTION MASKING: Print statistics
        # ============================================================
        if (enable_sink_masking or random_attention) and masking_stats:
            total_masked = sum(s['n_masked'] for s in masking_stats)
            avg_masked = total_masked / len(masking_stats)
            masking_type = masking_stats[0]['type'] if masking_stats else 'unknown'
            print(f"\n{masking_type.capitalize()} Masking Statistics:")
            print(f"  Total steps: {len(masking_stats)}")
            print(f"  Avg masked tokens per step: {avg_masked:.2f}")
            print(f"  Total masked token instances: {total_masked}")
            print(f"  Epsilon: {sink_epsilon}")
        # ============================================================
        
        if return_dict_in_generate:
            return DreamModelOutput(
                sequences=x,
                history=histories,
            )
        else:
            return x
