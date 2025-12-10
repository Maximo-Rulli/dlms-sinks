import torch
import argparse
from transformers import AutoTokenizer
from modelling_llada_attention import LLaDAModelLM
from modelling_mmada_attention import MMadaModelLM
import datasets
import generate_llada_attention as gen_llada
import generate_dream_attention as gen_dream
import generate_mmada_attention as gen_mmada
from typing import Literal

device = 'cuda'

def load_and_infer(prompts:list, input_model:Literal["llada", "dream", "mmada"], steps:int, gen_length:int, block_length:int):
  """
  Main function where model is loaded and inference produced.

  Args:
        prompts (list): List of prompts in which the model is going to be inferenced
        input_model (Literal): Choice of the model to be loaded. Must either be llada, dream or mmada
        steps (int): Number of diffusion steps
        gen_length (int): Generation length
        block_length (int): Size of a diffusion block
  
  """

  if input_model == "llada":
    model_name = 'GSAI-ML/LLaDA-8B-Instruct'
    model = LLaDAModelLM.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval() #type: ignore
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

  elif input_model == "dream":
    model_name = 'Dream-org/Dream-v0-Instruct-7B'
    model, tokenizer = gen_dream.load_dream_model(model_name, device)

  elif input_model == "mmada":
    model_name = 'Gen-Verse/MMaDA-8B-MixCoT'
    model = MMadaModelLM.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval() #type: ignore
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
  
  else:
    raise ValueError("The input model's name is not valid, please check again. Supported models are: LLaDA, Dream and MMaDA.")

  for prompt in prompts:
    # Add special tokens for the Instruct model. The Base model does not require the following two lines.
    if "Instruct" in model_name or "CoT" in model_name:
        m = [{"role": "user", "content": prompt}, ]
        prompt = tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
    

    input_ids = tokenizer(prompt)['input_ids']

    if "Base" in model_name:
        input_ids = [tokenizer.bos_token_id ]+ input_ids
    input_ids = torch.tensor(input_ids).to(device).unsqueeze(0)

    
    print(f"### Block length: {block_length}")
    print(f"### Generation length: {gen_length}")
    print(f"### Steps: {steps}")


    if 'LLaDA' in model_name:
        out = gen_llada.generate(model, input_ids, steps=steps, gen_length=gen_length, #type: ignore
                            block_length=block_length, temperature=0., cfg_scale=0., remasking='low_confidence', 
                            tokenizer=tokenizer, adaptive_decoding=None, need_qkv=False, config=model.config) #type: ignore

    elif 'MMaDA' in model_name:
        out = gen_mmada.generate(model, input_ids, steps=steps, gen_length=gen_length, block_length=block_length,  #type: ignore
                                temperature=0., cfg_scale=0., remasking='low_confidence', 
                                tokenizer=tokenizer, save_attentions=True)

    elif type(model) == gen_dream.DreamModelWrapper:
        out = gen_dream.generate(model, input_ids, steps=steps, gen_length=gen_length, block_length=block_length, 
                                temperature=0., cfg_scale=0., remasking='low_confidence', tokenizer=tokenizer)

    
    dec = tokenizer.batch_decode(out[:, input_ids.shape[1]:], skip_special_tokens=True)[0]
        
    print(f"Output:")
    print(dec)
    print(f"-" * 100)


def main() -> None:
    parser = argparse.ArgumentParser(description="Infer LLaDA, MMaDA or Dream on GSM8K.")
    parser.add_argument('input_model', type=str, help="Name of the model to load: LLaDA, Dream or MMaDA")
    parser.add_argument('--num_samples', type=int, default=5, help="Number of samples to load of GSM8K. Note that the samples are always loaded sequentially, not random, so putting the same number yields the same results.")
    parser.add_argument('--gen_len', type=int, default=128, help="Generation length, defaults to 128")
    parser.add_argument('--steps', type=int, default=128, help="Number of diffusion steps, defaults to 128")
    parser.add_argument('--block_len', type=int, default=32, help="Length of a diffusion block, defaults to 32")

    args = parser.parse_args()

    gsm8k = datasets.load_dataset("openai/gsm8k", "main")
    prompts = gsm8k['train']['question'][:args.num_samples] #type: ignore

    load_and_infer(prompts, (args.input_model).lower(), args.gen_len, 
      args.steps, args.block_len)

if __name__ == "__main__":
    main()
