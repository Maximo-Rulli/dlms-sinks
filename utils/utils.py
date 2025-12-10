import torch
from pathlib import Path

def load_block_file(path, batch_reduce="mean"):
    """
    Load one block file and standardize attention to shape: (T, L, H, S, S)
    batch_reduce: "mean" (default) | "first"
    """
    d = torch.load(path, map_location="cpu")
    steps = d["num_steps"]
    raw = d["attn_weights"]              # list[ step_tensor ]
    toks = d["input_tokens"]
    if len(toks) != steps:               # mm version is already per-block; keep as guard
        toks = toks[-steps:]

    std_steps = []
    for step_attn in raw:
        # step_attn shapes we handle:
        # (L, H, S, S)                   -> use as-is
        # (L, B, H, S, S) or (L, H, B, S, S) -> reduce over B
        if step_attn.dim() == 4:
            std = step_attn.float()
        elif step_attn.dim() == 5:
            L, a, b, S1, S2 = step_attn.shape
            assert S1 == S2, f"Expected square attn, got {S1}x{S2}"
            # Heuristic: heads is usually >= 8; batch is usually small.
            # If a >= b -> assume (L, H, B, S, S); else (L, B, H, S, S).
            if a >= b:
                # (L, H, B, S, S)
                if batch_reduce == "mean":
                    std = step_attn.mean(dim=2)
                else:
                    std = step_attn[:, :, 0]
            else:
                # (L, B, H, S, S)
                if batch_reduce == "mean":
                    std = step_attn.mean(dim=1)
                else:
                    std = step_attn[:, 0]
            std = std.float()  # (L, H, S, S)
        else:
            raise ValueError(f"Unexpected step_attn ndim={step_attn.dim()} for {path}")

        std_steps.append(std)

    # Stack steps -> (T, L, H, S, S)
    W = torch.stack(std_steps, dim=0).contiguous()

    return W, toks, int(d.get("prompt_len", 0)), int(d.get("block_idx", -1))


def load_all_blocks(dir_path):
    """Load all block files and organize data for visualization."""
    paths = sorted(Path(dir_path).glob("block_*_attn_weights.pt"))
    assert paths, f"No block_*.pt files found in {dir_path}"
    
    blocks_data = {}
    global_tokens = []
    prompt_len = None
    
    for p in paths:
        W, toks, p_len, block_idx = load_block_file(p)
        blocks_data[block_idx] = {
            'attention': W, 
            'tokens': toks,  
            'path': p
        }
        
        if prompt_len is None:
            prompt_len = p_len
            
        # Collect all unique token positions
        for step_tokens in toks:
            if len(step_tokens) > len(global_tokens):
                global_tokens = step_tokens.copy()
    
    return blocks_data, global_tokens, prompt_len