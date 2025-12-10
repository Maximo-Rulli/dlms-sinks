# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: dlms
#     language: python
#     name: python3
# ---

# %% [markdown]
# Helper notebook to run the generate_with_attention.py main function

# %%
import torch
import importlib
from transformers import AutoTokenizer
from modelling_llada_attention import LLaDAModelLM
from modelling_mmada_attention import MMadaModelLM
import datasets
import generate_llada_attention as gen_llada
import generate_dream_attention as gen_dream
import generate_mmada_attention as gen_mmada
importlib.reload(gen_llada)
importlib.reload(gen_dream)
importlib.reload(gen_mmada)

# %% [markdown]
# ## Load model

# %%
device = 'cuda'

# %% [markdown]
# #### Dream

# %%
model_name = 'Dream-org/Dream-v0-Instruct-7B'
model, tokenizer = gen_dream.load_dream_model(model_name, device)

# %% [markdown]
# #### LLaDA

# %%
model_name = 'GSAI-ML/LLaDA-8B-Instruct'
model = LLaDAModelLM.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval() #type: ignore
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

# %%
model.config

# %% [markdown]
# #### MMaDA

# %%
model_name = 'Gen-Verse/MMaDA-8B-MixCoT'
model = MMadaModelLM.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval() #type: ignore
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

# %% [markdown]
# ## Load dataset

# %% [markdown]
# #### GSM8K

# %%
gsm8k = datasets.load_dataset("openai/gsm8k", "main")
prompts = gsm8k['train']['question'][:5] #type: ignore

# %%
prompts, len(prompts)

# %% [markdown]
# ## Inference

# %%
hyperparams_schedule = [[2**i, 32, 128] for i in range(7,8)]
#hyperparams_schedule[0][1] = 64

for prompt in prompts:
    # Add special tokens for the Instruct model. The Base model does not require the following two lines.
    if "Instruct" in model_name or "CoT" in model_name:
        m = [{"role": "user", "content": prompt}, ]
        prompt = tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
    

    input_ids = tokenizer(prompt)['input_ids']

    if "Base" in model_name:
        input_ids = [tokenizer.bos_token_id ]+ input_ids
    input_ids = torch.tensor(input_ids).to(device).unsqueeze(0)

    
    ## Temporary patch to achieve goal of iterating over different hyperparams settings
    for steps, block_length, gen_length in hyperparams_schedule:
        print(f"### Block length: {block_length}")
        print(f"### Generation length: {gen_length}")
        print(f"### Steps: {steps}")
        # Equivalent to previous code as we are not using adaptive decoding
        if 'LLaDA' in model_name:
            out = gen_llada.generate(model, input_ids, steps=steps, gen_length=gen_length, 
                                block_length=block_length, temperature=0., cfg_scale=0., remasking='low_confidence', 
                                tokenizer=tokenizer, adaptive_decoding=None, need_qkv=True, config=model.config)

        elif 'MMaDA' in model_name:
            out = gen_mmada.generate(model, input_ids, steps=steps, gen_length=gen_length, block_length=block_length, 
                                    temperature=0., cfg_scale=0., remasking='low_confidence', 
                                    tokenizer=tokenizer, save_attentions=True)

        elif type(model) == gen_dream.DreamModelWrapper:
            out = gen_dream.generate(model, input_ids, steps=steps, gen_length=gen_length, block_length=block_length, 
                                    temperature=0., cfg_scale=0., remasking='low_confidence', tokenizer=tokenizer)

            
        dec = tokenizer.batch_decode(out[:, input_ids.shape[1]:], skip_special_tokens=True)[0]
            
        print(f"Output:")
        print(dec)
        print(f"-" * 100)



# %%
