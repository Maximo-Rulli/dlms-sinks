import torch
import numpy as np
import torch.nn.functional as F

from misc.hd5_writer import BFloat16HDF5Writer
from transformers import AutoTokenizer
from modelling_llada_attention import LLaDAModelLM
import datasets
from transformers.configuration_utils import PretrainedConfig

from typing import Any, Optional

import time
import os

# file path to store attention weights with timestamp
attn_weights_file_template = 'runs/T{timestamp}-S{steps}-L{gen_length}-B{block_length}/attn_weights/block_{block_num}_attn_weights.pt'
qkv_file_template = 'runs/T{timestamp}-S{steps}-L{gen_length}-B{block_length}/qkv/qkv_uint16-bf16.h5'
STORE_ATTENTION_WEIGHTS = True
MASK_FUTURE_TOKENS = False

entropy_template = 'runs/{timestamp}/decoding_metrics/{metric_name}.pt'
STORE_ENTROPY = False


def remove_g(item: str):
  if isinstance(item, list):
    return [remove_g(i) for i in item]
  else:
    return item.replace("Ġ", " ")

def compute_exit_metric(exit_metric_name:str, normalized_probs:torch.Tensor, **kwargs:dict):
    if exit_metric_name == 'entropy':
        return -torch.sum(normalized_probs * torch.log(normalized_probs), dim=-1)
    elif exit_metric_name == 'softmax_response':
        # difference between top 2 highest probs
        sorted_probs, _ = torch.sort(normalized_probs, dim=-1, descending=True)
        return sorted_probs[:, :, 0] - sorted_probs[:, :, 1]
    elif exit_metric_name == "cosine_sim":
        previous_token_probs = kwargs['previous_token_probs']
        return torch.nn.functional.cosine_similarity(normalized_probs, previous_token_probs, dim=-1) # pyright: ignore[reportArgumentType]
    else:
        raise ValueError(f"Exit metric {exit_metric_name} not supported")

def reduce_exit_metric(exit_metric_per_token:torch.Tensor, reduction_type:str):
    if reduction_type == 'mean':
        return exit_metric_per_token.mean()
    elif reduction_type == 'max':
        return exit_metric_per_token.max()
    elif reduction_type == 'min':
        return exit_metric_per_token.min()
    else:
        raise ValueError(f"Reduction type {reduction_type} not supported")

def add_gumbel_noise(logits:torch.Tensor, temperature:float):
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
    


def get_num_transfer_tokens(mask_index:torch.Tensor, steps:int):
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

def map_entropy_to_tranfer_tokens(entropy:torch.Tensor, num_transfer_tokens:int, alpha:float = 1.0):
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

def reverse_map_continuous_to_discrete_alt(x:float, alpha:float, K:Any):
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
def generate(model:LLaDAModelLM, prompt:torch.Tensor, steps:int=128, gen_length:int=128, block_length:int=128, temperature:float=0.,
             cfg_scale:float=0., remasking:str='low_confidence', mask_id:int=126336, tokenizer:Any=None, 
             adaptive_decoding:Optional[dict]=None, need_qkv:bool=False, config:Optional[PretrainedConfig]=None, summed:bool=False):
    '''
    Args:
        model: Mask predictor.
        prompt: A tensor of shape (1, L).
        steps: Sampling steps, less than or equal to gen_length.
        gen_length: Generated answer length.
        block_length: Block length, less than or equal to gen_length. If less than gen_length, it means using semi_autoregressive remasking.
        temperature: Categorical distribution sampling temperature.
        cfg_scale: Unsupervised classifier-free guidance scale.
        remasking: Remasking strategy. 'low_confidence' or 'random'.
        mask_id: The toke id of [MASK] is 126336.
        need_qkv: Whether to store or not the QKV of the model during the whole sequence. Output file will be at *`runs/.../qkv/qkv_uint16-bf16.h5`*
            implying that they were stored in `np.uint16` but should be converted to `torch.bfloat16` for proper reading
        config: The model's config, needed if going to store QKV values
        summed: Whether or not to sum the dimension -2 of the attn_weights before storing them. *Used to save space*
    '''
    prompt_len = prompt.shape[1]
    x = torch.full((1, prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    prompt_index = (x != mask_id)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    # only to store attention weights
    timestamp = time.strftime("%m%d_%H%M%S", time.localtime())
    per_step_input_tokens = []

    if STORE_ENTROPY and adaptive_decoding:
            entropy_list = []
            entropy_file = entropy_template.format(timestamp=timestamp, metric_name=adaptive_decoding['exit_metric']) # pyright: ignore[reportIndexIssue]
            os.makedirs(os.path.dirname(entropy_file), exist_ok=True)
    
    if need_qkv:
        if not config:
            raise Exception('Model config must be provided if need_qkv = True')
        qkv_file = qkv_file_template \
                                        .format(
                                            timestamp=timestamp, steps=steps*num_blocks, 
                                            gen_length=gen_length, block_length=block_length
                                        )
        os.makedirs(os.path.dirname(qkv_file), exist_ok=True)

        assert config.n_heads == config.n_kv_heads
        # Helper object to save huge amounts of data
        writer = BFloat16HDF5Writer(qkv_file, 'qkv', 
                (steps*num_blocks, config.n_layers, 3, config.n_heads, len(x[0]), config.d_model//config.n_heads), True)

    
    for num_block in range(num_blocks):
        remaining_tokens_in_block = block_length
        if STORE_ATTENTION_WEIGHTS:
            block_attention_weights = []
            block_attn_weights_file = attn_weights_file_template \
                                        .format(
                                            timestamp=timestamp, block_num=num_block, steps=steps*num_blocks, 
                                            gen_length=gen_length, block_length=block_length
                                        )
            os.makedirs(os.path.dirname(block_attn_weights_file), exist_ok=True)
        
        
        attention_mask = None
        if MASK_FUTURE_TOKENS:
            print(f"Masking future tokens for block {num_block} out of {num_blocks}")
            attention_mask = torch.ones_like(x)
            if num_block < num_blocks - 1:
                attention_mask[:, prompt.shape[1] + (num_block + 1) * block_length:] = 0.0
            # attention_mask[:, -1] = 0.0
            #print(prompt.shape[1] + (num_block + 1) * block_length)
            #print(f"Attention mask: {attention_mask}")
            print(f"Attention mask {attention_mask.shape} for block {num_block} \n{attention_mask}")

        block_mask_index = (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length:] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        for i in range(steps):
            mask_index = (x == mask_id)
            # TODO WARNING I assumed the cfg_scale is 0.0 for now, both for store attention weights and attn_mask edits
            if cfg_scale > 0.:
                if attention_mask is not None: raise ValueError("CFG scale is not supported for now")
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                out = model(x_)
                logits = out.logits
                # logits = model(x_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                #print(f"Step: {i}", attention_mask)
                #print(f"Attention mask: {attention_mask.shape} {attention_mask}")
                out = model(x, attention_mask=attention_mask, need_qkv=need_qkv)
                logits = out.logits
            
            if STORE_ATTENTION_WEIGHTS or need_qkv:
                # attention_weights = model.get_attention_weights()
                # torch.save(torch.cat(attention_weights, dim=0), ATTENTION_WEIGHTS_FILE)
                block_attention_weights.append(torch.cat(out.attentions, dim=0).cpu()) if STORE_ATTENTION_WEIGHTS else None
                # block_attention_weights.append(torch.cat(out.qkv, dim=0).cpu()) if need_qkv else None
                input_tokens = remove_g(tokenizer.convert_ids_to_tokens(x[0], skip_special_tokens=False))
                per_step_input_tokens.append(input_tokens)
            if need_qkv:
                writer.write_chunk(out.qkv.unsqueeze(dim=0))

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1) # b, l

            if remasking == 'low_confidence':
                p = F.softmax(logits.to(torch.float64), dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1) # b, l
                if adaptive_decoding and STORE_ENTROPY:
                    # set the probs of tokens outside the block to 0.0 and renormalize
                    # p[:, prompt.shape[1] + (num_block + 1) * block_length:, :] = 0.0
                    block_probs = p[:, prompt.shape[1] + num_block * block_length :prompt.shape[1] + (num_block + 1) * block_length, :]
                    # print("block_probs.shape", block_probs.shape)
                    normalized_block_probs = block_probs / block_probs.sum(dim=-1, keepdim=True)
                    # renormalized_p = p / p.sum(dim=-1, keepdim=True)
                    # print("normalized_block_probs.shape", normalized_block_probs.shape)

                    # compute the conditional entropy of each token
                    # this brings us from b, l, vocab ----> b, l
                    exit_metric_per_token = compute_exit_metric(
                        adaptive_decoding['exit_metric'], 
                        normalized_block_probs, 
                        #kwargs={'previous_token_probs': p[:, prompt.shape[1] + num_block * block_length :prompt.shape[1] + (num_block + 1) * block_length, :]}
                        )
                    
                    # this brings us from b, l ----> b
                    exit_metric = reduce_exit_metric(exit_metric_per_token, adaptive_decoding['reduction_type'])
                    
                    if STORE_ENTROPY:
                        entropy_list.append(exit_metric_per_token.squeeze().cpu())
            elif remasking == 'random':
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)

            x0_p[:, prompt.shape[1] + (num_block + 1) * block_length:] = -np.inf

            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -np.inf)

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                if adaptive_decoding and adaptive_decoding['early_exit']: # pyright: ignore[reportIndexIssue]
                    #adaptive_transfer_tokens = reverse_map_continuous_to_discrete_alt(conditional_block_entropy.mean(), alpha=torch.log(torch.tensor(logits.shape[-1])).item(), K=torch.tensor(block_length)) #TODO log2
                    # tokens_to_transfer = int(adaptive_transfer_tokens.item()) if i > 2 else num_transfer_tokens[j, i]
                    #print(f"Tokens to transfer: {tokens_to_transfer}")
                    # if tokens_to_transfer > remaining_tokens_in_block:
                    #     tokens_to_transfer = remaining_tokens_in_block
                    # elif tokens_to_transfer < num_transfer_tokens[j, i]:
                    #     tokens_to_transfer = num_transfer_tokens[j, i]
                    if exit_metric > adaptive_decoding['threshold']:    
                        print(f"Flipping {remaining_tokens_in_block} remaining tokens at step {i} as average entropy is {exit_metric.item()}")
                        tokens_to_transfer = remaining_tokens_in_block
                    else:
                        tokens_to_transfer = int(num_transfer_tokens[j, i].item())
                else:
                    tokens_to_transfer:int = int(num_transfer_tokens[j, i].item())
                _, select_index = torch.topk(confidence[j], k=tokens_to_transfer)
                transfer_index[j, select_index] = True
            x[transfer_index] = x0[transfer_index]
            remaining_tokens_in_block -= tokens_to_transfer

            #print(f"Remaining tokens in block: {remaining_tokens_in_block}")
            #print(f"Tokens to transfer: {tokens_to_transfer}")
            if remaining_tokens_in_block <= 0 and adaptive_decoding and adaptive_decoding['early_exit'] and i != steps - 1:
                print(f"Skipping to next block as remaining tokens in block is {remaining_tokens_in_block}. Current step is {i}")
                break
                

            if False and (i % 16 == 0 or i == steps - 1):
                #   visualize_step(x, i, num_block, tokenizer)
                # print the current block
                tokens = tokenizer.batch_decode(x)[0].split()
                print(f"Step {i} in Block {num_block}. Start: {0}, End: {x.shape[-1]}")
                s = ""
                for idx, (token, is_masked) in enumerate(zip(tokens, mask_index[0].cpu().numpy())):
                    s += ' ' + token
                # print(s)
                print(tokens)
                print("-" * 150)
            #print(f"Tokens to transfer: {tokens_to_transfer}")
            
        if STORE_ATTENTION_WEIGHTS:
            # attention_weights = torch.cat(attention_weights, dim=0).float().cpu()
            torch.save({'block_idx': num_block, 'num_steps': steps, 'attn_weights': block_attention_weights, 'input_tokens': per_step_input_tokens, 'prompt_len': prompt_len}, block_attn_weights_file) if not summed \
                else torch.save({'block_idx': num_block, 'num_steps': steps, 'attn_weights': torch.stack(block_attention_weights).sum(-2), 'input_tokens': per_step_input_tokens, 'prompt_len': prompt_len}, block_attn_weights_file)

        

    if STORE_ENTROPY and adaptive_decoding:
        entropy_list = torch.stack(entropy_list)
        torch.save({"metric_name": adaptive_decoding['exit_metric'], "num_blocks": num_blocks, "metric_list": entropy_list, "block_length": block_length, "steps_per_block": steps, "gen_length": gen_length}, entropy_file)


    writer.close() if need_qkv else None

    return x


def main():
    device = 'cuda'
    model_name = 'GSAI-ML/LLaDA-8B-Instruct'
    model = LLaDAModelLM.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval() # pyright: ignore[reportArgumentType]
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    #prompts = [
        #"Lily can run 12 kilometers per hour for 4 hours. After that, she runs 6 kilometers per hour. How many kilometers can she run in 8 hours?",
        #"Who is the president of the United States?",
        #"What's heavier, a ton of bricks or a ton of feathers?",
        #]
    
    gsm8k = datasets.load_dataset("openai/gsm8k", "main")
    prompts = gsm8k['train']['question'][:5] #type: ignore


    for prompt in prompts:
        # Add special tokens for the Instruct model. The Base model does not require the following two lines.
        if "Instruct" in model_name:
            m = [{"role": "user", "content": prompt}, ]
            prompt = tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
        

        input_ids = tokenizer(prompt)['input_ids']

        if "Base" in model_name:
            input_ids = [tokenizer.bos_token_id ]+ input_ids
        input_ids = torch.tensor(input_ids).to(device).unsqueeze(0)
        
        # adaptive_thresholds = [0.6] 
        # adaptive_dec_results = []
        # for threshold in adaptive_thresholds:
        #     out = generate(model, input_ids, steps=64, gen_length=128, block_length=32, temperature=0., cfg_scale=0., remasking='low_confidence', tokenizer=tokenizer, adaptive_decoding=True, adaptive_threshold=threshold)
        #     adaptive_dec = tokenizer.batch_decode(out[:, input_ids.shape[1]:], skip_special_tokens=True)[0]
        #     adaptive_dec_results.append(adaptive_dec)

        
        #out = generate(model, input_ids, steps=128, gen_length=64, block_length=16, temperature=0., cfg_scale=0., remasking='low_confidence', tokenizer=tokenizer, adaptive_decoding=False)
        #non_adaptive_dec = tokenizer.batch_decode(out[:, input_ids.shape[1]:], skip_special_tokens=True)[0]
        
        #print(f"Non-adaptive decoding:")
        #print(non_adaptive_dec)
        #print(f"-" * 100)

        adaptive_decoding = {
            'exit_metric': None,
            'reduction_type': None,
            'threshold': None,
            'early_exit': False,
        }

        exit_metrics = ['softmax_response', "entropy"]
        reduction_types = ['min']
        thresholds = [0.4]
        
        for exit_metric in exit_metrics:
            for reduction_type in reduction_types:
                for threshold in thresholds:
                    adaptive_decoding['exit_metric'] = exit_metric
                    adaptive_decoding['reduction_type'] = reduction_type
                    adaptive_decoding['threshold'] = threshold
                    #if exit_metric == 'softmax_response':
                        #adaptive_decoding['threshold'] = adaptive_decoding['threshold'] * 0.2
                    out = generate(model, input_ids, steps=256, gen_length=128, block_length=32, temperature=0., cfg_scale=0., remasking='low_confidence', tokenizer=tokenizer, adaptive_decoding=None) #type: ignore
                    adaptive_dec = tokenizer.batch_decode(out[:, input_ids.shape[1]:], skip_special_tokens=True)[0] #type: ignore
                    print(f"Adaptive decoding with exit_metric {exit_metric}, reduction_type {reduction_type}, threshold {threshold}:")
                    print(adaptive_dec)
                    print(f"-" * 100)

        

if __name__ == '__main__':
    main()