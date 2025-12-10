import torch
import numpy as np
import torch.nn.functional as F
import argparse

from transformers import AutoTokenizer, AutoModel
from modeling_llada_attention import LLaDAModelLM
import datasets

import time
import os

# file path to store attention weights with timestamp
attn_weights_file_template = 'runs/{timestamp}/attn_weights/block_{block_num}_attn_weights.pt'
STORE_ATTENTION_WEIGHTS = False
MASK_FUTURE_TOKENS = False

entropy_template = 'runs/{timestamp}/decoding_metrics/{metric_name}.pt'
STORE_ENTROPY = False


def remove_g(item):
  if isinstance(item, list):
    return [remove_g(i) for i in item]
  else:
    return item.replace("Ä ", " ")

def compute_exit_metric(exit_metric_name, normalized_probs, **kwargs):
    if exit_metric_name == 'entropy':
        return -torch.sum(normalized_probs * torch.log(normalized_probs), dim=-1)
    elif exit_metric_name == 'softmax_response':
        # difference between top 2 highest probs
        sorted_probs, _ = torch.sort(normalized_probs, dim=-1, descending=True)
        return sorted_probs[:, :, 0] - sorted_probs[:, :, 1]
    elif exit_metric_name == "cosine_sim":
        previous_token_probs = kwargs['previous_token_probs']
        return torch.nn.functional.cosine_similarity(normalized_probs, previous_token_probs, dim=-1)
    else:
        raise ValueError(f"Exit metric {exit_metric_name} not supported")

def reduce_exit_metric(exit_metric_per_token, reduction_type):
    if reduction_type == 'mean':
        return exit_metric_per_token.mean()
    elif reduction_type == 'max':
        return exit_metric_per_token.max()
    elif reduction_type == 'min':
        return exit_metric_per_token.min()
    else:
        raise ValueError(f"Reduction type {reduction_type} not supported")

def add_gumbel_noise(logits, temperature):
    '''
    The Gumbel max is a method for sampling categorical distributions.
    According to arXiv:2409.02908, for MDM, low-precision Gumbel Max improves perplexity score but reduces generation quality.
    Thus, we use float64.
    '''
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise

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


def sink_metric_epsilon_generation(attention_weights, epsilon=3.0, exclude_self=False):
    """
    [Original function, kept for reference but no longer used by generate()]
    Args:
        attention_weights: Tensor of shape (L, H, S, S) from current forward pass
                          where L=layers, H=heads, S=sequence_length
        epsilon: additive threshold for sink detection
        exclude_self: if True, zero the diagonal and renormalize per row

    Returns:
        dict with:
            - is_sink: boolean tensor (S,) indicating which positions are sinks
            - delta: delta values (S,)
            - bar_A: mean incoming attention per position (S,)
    """
    # Input should be (L, H, S, S) - if it's (B, L, H, S, S), remove batch dim
    if len(attention_weights.shape) == 5:
        attention_weights = attention_weights[0]  # Remove batch dimension

    L, H, S, _ = attention_weights.shape

    # Since we only have one time step during generation, we add a time dimension
    # to match the original function's expected input format (T, L, H, S, S)
    W = attention_weights.unsqueeze(0)  # (1, L, H, S, S)
    T = 1

    # Follow exact implementation from analyze_sinks_a.py
    A = W.mean(dim=(1, 2))  # (T, S, S) average over layers & heads

    # mask self-attention and renormalize per row (per-step)
    if exclude_self:
        I = torch.eye(S, device=A.device, dtype=A.dtype).unsqueeze(0)  # (1, S, S)
        A = A * (1.0 - I)

    # row-normalize (rows are queries; sum over columns -> 1)
    row_sums = A.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    A = A / row_sums

    # Incoming attention per step & position, then average across steps
    incoming = A.sum(dim=-2)        # (T, S) sum over queries
    bar_A = incoming.mean(dim=0)    # (S,) - since T=1, this just removes the time dim

    # Mean of "other tokens" for each j - exact implementation from original
    total = bar_A.sum()
    S_eff = bar_A.numel()
    denom = max(S_eff - 1, 1)
    others_mean = (total - bar_A) / denom

    delta = bar_A - others_mean
    is_sink = delta > epsilon

    return {
        "bar_A": bar_A,
        "others_mean": others_mean,
        "delta": delta,
        "is_sink": is_sink
    }

def get_num_transfer_tokens(mask_index, steps):
    '''
    In the reverse process, the interval [0, 1] is uniformly discretized into steps intervals.
    Furthermore, because LLaDA employs a linear noise schedule (as defined in Eq. (8)),
    the expected number of tokens transitioned at each step should be consistent.

    This function is designed to precompute the number of tokens that need to be transitioned at each step.
    '''
    mask_num = mask_index.sum(dim=1, keepdim=True)

    base = mask_num // steps
    remainder = mask_num % steps

    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base

    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1

    return num_transfer_tokens

def map_entropy_to_tranfer_tokens(entropy, num_transfer_tokens, alpha = 1.0):
    """
    Map continuous eta values [0, alpha] to discrete values [1, K]

    Args:
        eta: torch.Tensor - input values (can be any shape)
        alpha: float - maximum value of eta range
        K: int - maximum discrete output value

    Returns:
        torch.Tensor - discrete values in range [1, K]
    """
    entropy = entropy.mean()
    # Clamp eta to [0, alpha] range
    eta_clamped = torch.clamp(entropy, 0, alpha)

    # Normalize to [0, 1]
    eta_normalized = eta_clamped / alpha

    # Scale to [0, K-1] and add 1 to get [1, K]
    discrete_values = torch.floor(eta_normalized * num_transfer_tokens) + 1

    # Ensure maximum value is K (handle edge case where eta_normalized = 1.0)
    discrete_values = torch.clamp(discrete_values, 1, num_transfer_tokens)

    return discrete_values.long()

def reverse_map_continuous_to_discrete_alt(x, alpha, K):
    """
    Alternative implementation using floor function.
    """
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if K < 1:
        raise ValueError("K must be at least 1")
    if x <= 0 or x >= alpha:
        raise ValueError(f"x must be in range (0, {alpha})")

    # Normalize and reverse
    normalized = 1 - (x / alpha)

    # Map to discrete range
    discrete_value = torch.floor(normalized * K) + 1

    # Handle edge case where normalized * K might equal K
    # return int
    return torch.min(discrete_value, K)

@ torch.no_grad()
def generate(model, prompt, steps=128, gen_length=64, block_length=32, temperature=0.,
             cfg_scale=0., remasking='low_confidence', mask_id=126336, tokenizer=None,
             adaptive_decoding=False, sink_remasking_config=None):
    '''
    Args:
        model: Mask predictor.
        prompt: A tensor of shape (1, L).
        steps: Sampling steps, less than or equal to gen_length.
        gen_length: Generated answer length.
        block_length: Block length, less than or equal to gen_length. If less than gen_length, it means using semi_autoregressive remasking.
        temperature: Categorical distribution sampling temperature.
        cfg_scale: Unsupervised classifier-free guidance scale.
        remasking: Remasking strategy. 'low_confidence', 'random', or 'sink_tokens'.
        mask_id: The toke id of [MASK] is 126336.
        sink_remasking_config: Dict with sink remasking parameters:
            - epsilon: float, threshold for sink detection (default: 0.0)
            - exclude_self: bool, whether to exclude self-attention (default: True)
            - mask_sink_ratio: float, fraction of sink tokens to mask (default: 1.0, meaning mask all sinks)
    '''
    need_attentions = True

    prompt_len = prompt.shape[1]
    x = torch.full((1, prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    prompt_index = (x != mask_id)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    # Default sink remasking configuration
    if sink_remasking_config is None:
        sink_remasking_config = {
            'epsilon': 1.5,
            'exclude_self': False,
            'mask_sink_ratio': 1.0,  # Mask all detected sinks
        }

    # only to store attention weights
    timestamp = time.strftime("%m%d_%H%M%S", time.localtime())
    per_step_input_tokens = []

    count=0
    
    if STORE_ENTROPY:
            entropy_list = []
            entropy_file = entropy_template.format(timestamp=timestamp, metric_name=adaptive_decoding['exit_metric'])
            os.makedirs(os.path.dirname(entropy_file), exist_ok=True)
    for num_block in range(num_blocks):
        remaining_tokens_in_block = block_length
        if STORE_ATTENTION_WEIGHTS:
            block_attention_weights = []
            block_attn_weights_file = attn_weights_file_template.format(timestamp=timestamp, block_num=num_block)
            os.makedirs(os.path.dirname(block_attn_weights_file), exist_ok=True)


        attention_mask = None
        if MASK_FUTURE_TOKENS:
            print(f"Masking future tokens for block {num_block} out of {num_blocks}")
            attention_mask = torch.ones_like(x)
            if num_block < num_blocks - 1:
                attention_mask[:, prompt.shape[1] + (num_block + 1) * block_length:] = 0.0
            print(f"Attention mask {attention_mask.shape} for block {num_block} \n{attention_mask}")

        block_mask_index = (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length:] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)

        for i in range(steps):
            mask_index = (x == mask_id)

            # TODO WARNING I assumed the cfg_scale is 0.0 for now, both for store attention weights and attn_mask edits
            if cfg_scale > 0.:
                if attention_mask is not None:
                    raise ValueError("CFG scale is not supported for now")
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                out = model(x_)
                logits = out.logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                out = model(x, attention_mask=attention_mask)
                logits = out.logits



            if STORE_ATTENTION_WEIGHTS:
                block_attention_weights.append(torch.cat(out.attentions, dim=0).cpu())
                input_tokens = remove_g(tokenizer.convert_ids_to_tokens(x[0], skip_special_tokens=False))
                per_step_input_tokens.append(input_tokens)

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1) # b, l

            # Remasking strategy selection
            if remasking == 'low_confidence':
                p = F.softmax(logits.to(torch.float64), dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1) # b, l
            

            elif remasking == 'low_confidence_random_masked':
                # (A) Use standard low confidence scoring for token selection
                p = F.softmax(logits.to(torch.float64), dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1
                )  # b, l

                # (B) Create attention mask for NEXT iteration with random tokens
                num_tokens_to_mask = 1

                # Get the range of valid positions (excluding prompt)
                valid_positions = torch.arange(
                    prompt.shape[1],  # Start after prompt
                    x.shape[1],       # End of sequence
                    device=x.device
                )

                if len(valid_positions) >= num_tokens_to_mask and num_tokens_to_mask > 0:
                    # Randomly select positions to mask
                    random_perm = torch.randperm(len(valid_positions), device=x.device)
                    positions_to_mask = valid_positions[random_perm[:num_tokens_to_mask]]

                    # Create attention mask (1.0 = attend, 0.0 = don't attend)
                    attention_mask = torch.ones_like(x, dtype=torch.float)
                    attention_mask[:, positions_to_mask] = 0.0  # Zero out attention TO these positions

                    if i % 8 == 0:
                        print(
                            f"[low_confidence_random_masked] Step {i}, Block {num_block}: "
                            f"Randomly masking attention to {num_tokens_to_mask} tokens"
                        )
                else:
                    if i == 0:
                        print(f"Warning: Cannot mask {num_tokens_to_mask} tokens from {len(valid_positions)} valid positions")


            elif remasking == 'low_confidence_sink_masked':
                # (A) Use standard low confidence scoring for token selection
                p = F.softmax(logits.to(torch.float64), dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1
                )  # b, l

                # (B) Detect sinks and create attention mask for NEXT iteration
                if need_attentions and hasattr(out, 'attentions') and out.attentions is not None:
                    # ================================================================= #
                    # ============== REFACTORED SINK CALCULATION CALL ================= #
                    # ================================================================= #
                    sink_result = _memory_efficient_sink_metric(
                        out.attentions,
                        epsilon=sink_remasking_config['epsilon'],
                        exclude_self=sink_remasking_config['exclude_self'],
                        top_k_mask=sink_remasking_config['sink_top_k']
                    )
                    # ================================================================= #
                    
                    is_sink = sink_result['is_sink']          # (S,) boolean
                    delta_scores = sink_result['delta']       # (S,) attention deltas

                    # Get sink positions
                    sink_positions = torch.nonzero(is_sink, as_tuple=False).squeeze(-1)
                    num_sinks = sink_positions.numel()

                    if num_sinks > 0:
                        # Apply mask_sink_ratio to select subset of sinks
                        ratio = float(sink_remasking_config.get('mask_sink_ratio', 1.0))
                        if ratio < 1.0:
                            k_keep = max(1, int(round(ratio * num_sinks)))
                            sink_deltas = delta_scores[sink_positions]
                            _, top_idx = torch.topk(sink_deltas, k=min(k_keep, num_sinks), largest=True)
                            chosen_sinks = sink_positions[top_idx]
                        else:
                            chosen_sinks = sink_positions

                        # Create attention mask for NEXT iteration
                        attention_mask = torch.ones_like(x, dtype=torch.float)
                        attention_mask[:, chosen_sinks] = 0.0  # Zero out attention TO sinks
                        
                        if num_block == num_blocks-1:
                            count=count+1
                            if count == 15:
                                print(
                                    f"[low_confidence_sink_masked] Step {i}, Block {num_block}: "
                                    f"Masking attention to {chosen_sinks.numel()} sinks, "
                                    f"eps={sink_remasking_config['epsilon']:.2f}"
                                )

                    else:
                        # No sinks detected - no attention masking needed
                        if i % 16 == 0:
                            print(f"Step {i}, Block {num_block}: no sinks detected (eps={sink_remasking_config['epsilon']})")

                

            elif remasking == 'random':
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(f"Remasking strategy '{remasking}' not implemented")



            # Ensure tokens outside current block are not selected for transfer
            x0_p[:, prompt.shape[1] + (num_block + 1) * block_length:] = -np.inf

            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -np.inf)

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                if adaptive_decoding and adaptive_decoding['early_exit']:
                    if exit_metric > adaptive_decoding['threshold']:
                        print(f"Flipping {remaining_tokens_in_block} remaining tokens at step {i} as average entropy is {exit_metric.item()}")
                        tokens_to_transfer = remaining_tokens_in_block
                    else:
                        tokens_to_transfer = num_transfer_tokens[j, i]
                else:
                    tokens_to_transfer = num_transfer_tokens[j, i]

                # Select tokens to transfer based on confidence scores
                # For sink remasking, this will select sink tokens (which have lowest confidence scores)
                _, select_index = torch.topk(confidence[j], k=tokens_to_transfer)
                transfer_index[j, select_index] = True

            x[transfer_index] = x0[transfer_index]
            remaining_tokens_in_block -= tokens_to_transfer

            if remaining_tokens_in_block <= 0 and adaptive_decoding and adaptive_decoding['early_exit'] and i != steps - 1:
                print(f"Skipping to next block as remaining tokens in block is {remaining_tokens_in_block}. Current step is {i}")
                break

            if False and (i % 16 == 0 or i == steps - 1):
                tokens = tokenizer.batch_decode(x)[0].split()
                print(f"Step {i} in Block {num_block}. Start: {0}, End: {x.shape[-1]}")
                s = ""
                for idx, (token, is_masked) in enumerate(zip(tokens, mask_index[0].cpu().numpy())):
                    s += ' ' + token
                print(tokens)
                print("-" * 150)

        if STORE_ATTENTION_WEIGHTS:
            torch.save({'block_idx': num_block, 'num_steps': steps, 'attn_weights': block_attention_weights, 'input_tokens': per_step_input_tokens, 'prompt_len': prompt_len}, block_attn_weights_file)

    if STORE_ENTROPY:
        entropy_list = torch.stack(entropy_list)
        torch.save({"metric_name": adaptive_decoding['exit_metric'], "num_blocks": num_blocks, "metric_list": entropy_list, "block_length": block_length, "steps_per_block": steps, "gen_length": gen_length}, entropy_file)

    return x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument("--mode", choices=["low_confidence", "sink_tokens", "random"], default="sink_tokens",
                        help="Remasking strategy.")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--gen-length", type=int, default=64)
    parser.add_argument("--block-length", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--cfg-scale", type=float, default=0.0)

    # sink options
    parser.add_argument("--epsilon", type=float, default=3.0,
                        help="Epsilon threshold for sink detection.")
    parser.add_argument("--exclude-self", default=False, action='store_true',
                        help="Zero self-attention and renormalize before computing sinks.")
    parser.add_argument("--mask-sink-ratio", type=float, default=1.0,
                        help="Fraction of detected sinks to prioritize (0,1].")

    # dataset slice
    parser.add_argument("--n-prompts", type=int, default=5, help="How many GSM8K prompts to try.")

    args = parser.parse_args()

    device = 'cuda'
    model = LLaDAModelLM.from_pretrained(args.model, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    gsm8k = datasets.load_dataset("openai/gsm8k", "main")
    prompts = gsm8k['train']['question'][:args.n_prompts]

    sink_cfg = {
        "epsilon": args.epsilon,
        "exclude_self": bool(args.exclude_self),
        "mask_sink_ratio": float(args.mask_sink_ratio),
    }

    for prompt in prompts:
        temp_input_ids = tokenizer(prompt)['input_ids']
        prompt = tokenizer.decode(temp_input_ids, skip_special_tokens=True)

        if "Instruct" in args.model:
            m = [{"role": "user", "content": prompt}]
            prompt = tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)

        input_ids = tokenizer(prompt)['input_ids']
        if "Base" in args.model:
            input_ids = [tokenizer.bos_token_id] + input_ids
        input_ids = torch.tensor(input_ids, device=device).unsqueeze(0)

        print(f"\nPrompt: {prompt}...")
        print("=" * 80)

        out = generate(
            model, input_ids,
            steps=args.steps, gen_length=args.gen_length, block_length=args.block_length,
            temperature=args.temperature, cfg_scale=args.cfg_scale,
            remasking=args.mode,
            tokenizer=tokenizer,
            adaptive_decoding=False,
            sink_remasking_config=sink_cfg if args.mode == "sink_tokens" else None
        )

        out_text = tokenizer.batch_decode(out[:, input_ids.shape[1]:], skip_special_tokens=True)[0]
        print(f"\n[{args.mode}] output: {out_text}\n")


if __name__ == '__main__':
    main()