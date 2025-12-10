import torch
import numpy as np
import torch.nn.functional as F

from transformers import AutoTokenizer, AutoModel
import datasets

from typing import Any

import time
import os

# File path to store attention weights with timestamp
attn_weights_file_template = 'runs/T{timestamp}-S{steps}-L{gen_length}-B{block_length}/attn_weights/block_{block_num}_attn_weights.pt'
STORE_ATTENTION_WEIGHTS = True
MASK_FUTURE_TOKENS = False

def remove_g(item):
    """Remove Ġ tokens for cleaner visualization"""
    if isinstance(item, list):
        return [remove_g(i) for i in item]
    else:
        return item.replace("Ġ", " ")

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
    gumbel_noise = (-torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise

def get_num_transfer_tokens(mask_index, steps):
    '''
    In the reverse process, the interval [0, 1] is uniformly discretized into steps intervals.
    Furthermore, because Dream employs a linear noise schedule (similar to LLaDA),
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

class DreamModelWrapper:
    """Wrapper around Dream model to collect attention weights during forward pass"""
    
    def __init__(self, model):
        self.model = model
    
    def forward(self, input_ids, attention_mask=None, output_attentions=True, **kwargs):
        """Forward pass with attention collection"""
        
        # Force output_attentions=True to get attention weights
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
            **kwargs
        )
        
        class Output:
            def __init__(self, logits, attentions):
                self.logits = logits
                self.attentions = attentions
        
        # Extract attention weights from outputs
        attentions = None
        if hasattr(outputs, 'attentions') and outputs.attentions is not None:
            attentions = outputs.attentions
        elif hasattr(outputs, 'last_hidden_state'):
            # Some models might not return attention weights directly
            pass
        
        return Output(outputs.logits, attentions)
    
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
    
    def to(self, device):
        self.model = self.model.to(device)
        return self
    
    @property
    def device(self):
        return next(self.model.parameters()).device
    
    def eval(self):
        self.model.eval()
        return self

@torch.no_grad()
def generate(model:DreamModelWrapper, prompt:torch.Tensor, steps:int=128, gen_length:int=128, block_length:int=128, temperature:float=0.,
             cfg_scale:float=0., remasking:str='low_confidence', mask_id:None=None, tokenizer:Any=None, summed:bool=False) -> torch.Tensor:
    '''
    Dream model native diffusion generation with attention collection
    
    Args:
        model: Dream model wrapper.
        prompt: A tensor of shape (1, L).
        steps: Total diffusion steps.
        gen_length: Generated answer length (max_new_tokens).
        block_length: Not used in Dream (kept for compatibility).
        temperature: Categorical distribution sampling temperature.
        cfg_scale: Not used in Dream (kept for compatibility).
        remasking: Strategy - maps to Dream's 'alg' parameter.
        mask_id: Not used in Dream (handled internally).
        tokenizer: Tokenizer for decoding.
        summed: Sum across the query dimension (i.e. sum across dimension -2)
    '''
    
    prompt_len = prompt.shape[1]
    
    # Map remasking strategy to Dream's algorithm parameter
    alg_mapping = {
        'low_confidence': 'entropy', # Use entropy-based selection
        'random': 'origin',          # Random order
        'topk': 'topk_margin',       # Top-k margin
        'maskgit': 'maskgit_plus'    # MaskGIT+ strategy
    }
    alg = alg_mapping.get(remasking, 'entropy')
    
    # Calculate number of blocks for attention weight organization
    # (Even though Dream doesn't use blocks, we organize for compatibility)
    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length
    steps_per_block = steps // num_blocks
    
    # Setup for attention weight storage
    timestamp = time.strftime("%m%d_%H%M%S", time.localtime())
    
    """print(f"Starting Dream diffusion generation:")
    print(f"  Steps: {steps}")
    print(f"  Max new tokens: {gen_length}")
    print(f"  Algorithm: {alg}")
    print(f"  Temperature: {temperature}")"""
    
    # Use Dream's native diffusion generation
    output = model.model.diffusion_generate(
        prompt,
        max_new_tokens=gen_length,
        steps=steps,
        temperature=temperature,
        alg=alg,
        alg_temp=0.0,  # No additional randomness
        top_p=0.95,    # Nucleus sampling
        output_history=True,  # Get intermediate steps for attention collection
        return_dict_in_generate=True,
        number_transfer_tokens=1,  # Dream's parameter for tokens per step
    )
    
    # Extract the final generated sequence
    generated_sequences = output.sequences
    history = output.history if hasattr(output, 'history') else None
    
    # Organize attention weights by "blocks" for compatibility with LLaDA structure
    if STORE_ATTENTION_WEIGHTS and history is not None:
        #print(f"Collecting attention weights from {len(history)} generation steps")
        
        # Organize steps into blocks for storage compatibility
        for block_idx in range(num_blocks):
            block_attention_weights = []
            block_input_tokens = []
            
            # Get steps for this block
            start_step = block_idx * steps_per_block
            end_step = min((block_idx + 1) * steps_per_block, len(history))
            
            for step_idx in range(start_step, end_step):
                if step_idx < len(history):
                    step_data = history[step_idx]
                    
                    # Extract current sequence
                    if hasattr(step_data, 'sequences'):
                        current_seq = step_data.sequences[0]
                    else:
                        current_seq = step_data
                    
                    # Get attention weights for this step by running forward pass
                    with torch.no_grad():
                        if hasattr(current_seq, 'shape') and len(current_seq.shape) > 0:
                            # Run model to get attention weights
                            attn_output = model(current_seq.unsqueeze(0) if current_seq.dim() == 1 else current_seq)
                            
                            if attn_output.attentions is not None:
                                step_attn = torch.stack(attn_output.attentions, dim=0).cpu()
                                block_attention_weights.append(step_attn)
                            
                            # Convert tokens for storage
                            input_tokens = remove_g(tokenizer.convert_ids_to_tokens(
                                current_seq if current_seq.dim() == 1 else current_seq[0], 
                                skip_special_tokens=False
                            ))
                            block_input_tokens.append(input_tokens)
            
            # Save attention weights for this block
            if block_attention_weights:
                block_attn_weights_file = attn_weights_file_template.format(
                    gen_length=gen_length, steps=steps, block_length=block_length, 
                    timestamp=timestamp, block_num=block_idx
                )
                os.makedirs(os.path.dirname(block_attn_weights_file), exist_ok=True)
                if not summed:
                    torch.save({
                        'block_idx': block_idx,
                        'num_steps': len(block_attention_weights), 
                        'attn_weights': block_attention_weights,
                        'input_tokens': block_input_tokens,
                        'prompt_len': prompt_len
                    }, block_attn_weights_file)
                else: 
                    torch.save({
                        'block_idx': block_idx,
                        'num_steps': len(block_attention_weights), 
                        'attn_weights': torch.stack(block_attention_weights).sum(-2),
                        'input_tokens': block_input_tokens,
                        'prompt_len': prompt_len
                    }, block_attn_weights_file)
                #print(f"Saved attention weights for block {block_idx} with {len(block_attention_weights)} steps")
    
    return generated_sequences

def load_dream_model(model_name="Dream-org/Dream-v0-Base-7B", device='cuda'):
    """Load Dream model and wrap it for attention collection"""
    
    print(f"Loading Dream model: {model_name}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    # Add pad token if not present
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load Dream model using AutoModel (Dream has custom model class)
    model = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto" if device == 'cuda' else None
    ).eval()
    
    if device != 'cuda':
        model = model.to(device)
    
    # Wrap model for attention collection
    wrapped_model = DreamModelWrapper(model)
    
    print(f"Model loaded successfully on {model.device}")
    print(f"Model has {sum(p.numel() for p in model.parameters())/1e9:.1f}B parameters")
    
    return wrapped_model, tokenizer

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model_name = 'Dream-org/Dream-v0-Base-7B'
    
    # Load model and tokenizer
    model, tokenizer = load_dream_model(model_name, device)
    
    #gsm8k = datasets.load_dataset("openai/gsm8k", "main")
    #prompts = gsm8k['train']['question'][300:300]
    wikipedia = datasets.load_dataset("wikipedia", "20220301.en", split="train[:1%]")
    prompts = wikipedia['text'][:300]
    for prompt in prompts:
        print(f"\n{'='*100}")
        #print(f"PROMPT: {prompt}")
        print(f"{'='*100}")
        
        temp_input_ids = tokenizer(prompt)['input_ids']
        max_prompt_tokens = 35  # You can adjust this between 30-40
        if len(temp_input_ids) > max_prompt_tokens:
            temp_input_ids = temp_input_ids[:max_prompt_tokens]
            prompt = tokenizer.decode(temp_input_ids, skip_special_tokens=True)
        print(f"Truncated PROMPT: {prompt}")

        # Apply chat template if it's an instruct model
        if "Instruct" in model_name:
            m = [{"role": "user", "content": prompt}]
            prompt = tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
        
        input_ids = tokenizer(prompt)['input_ids']
        
        if "Base" in model_name:
            input_ids = [tokenizer.bos_token_id] + input_ids
        
        input_ids = torch.tensor(input_ids).to(device).unsqueeze(0)
        
        out = generate(
            model=model,
            prompt=input_ids,
            steps=64,                    # Total diffusion steps
            gen_length=64,               # Length to generate
            block_length=64,             # Block size for organizing attention storage
            temperature=0.,              # Sampling temperature
            cfg_scale=0.,                # Not used in Dream
            remasking='low_confidence',  # Maps to Dream's 'entropy' algorithm
            tokenizer=tokenizer
        )
        
        # Decode generated text
        generated_text = tokenizer.batch_decode(out[:, input_ids.shape[1]:], skip_special_tokens=True)[0]
        full_text = tokenizer.batch_decode(out, skip_special_tokens=True)[0]
        
        print(f"\nGenerated text:")
        print(f"'{generated_text}'")
        print(f"\nFull text:")
        print(f"'{full_text}'")
        print(f"\n{'='*100}")

if __name__ == '__main__':
    main()