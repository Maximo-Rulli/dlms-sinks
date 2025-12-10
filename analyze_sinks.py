import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import defaultdict
import argparse
import re

from utils.utils import load_block_file, load_all_blocks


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

def sink_metric_epsilon(W, tokens_per_step, epsilon=0.0, exclude_self=False):
    """
    Paper's sink rule with epsilon sensitivity.

    W: (T, L, H, S, S) attention tensor
    tokens_per_step: list[T] of list[str] (labels; we use the last step for display)
    epsilon: additive threshold
    exclude_self: if True, zero the diagonal and renormalize per row
    """
    T, L, H, S, _ = W.shape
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
    bar_A = incoming.mean(dim=0)    # (S,)

    # Mean of "other tokens" for each j
    total = bar_A.sum()
    S_eff = bar_A.numel()
    denom = max(S_eff - 1, 1)
    others_mean = (total - bar_A) / denom

    delta = bar_A - others_mean
    is_sink = delta > epsilon

    labels = tokens_per_step[-1]  # for readable printing
    return {
        "bar_A": bar_A, "others_mean": others_mean, "delta": delta,
        "is_sink": is_sink, "labels": labels
    }


def print_epsilon_sinks(res, topk=10):
    bar_A, others, delta, is_sink, labels = (
        res["bar_A"], res["others_mean"], res["delta"], res["is_sink"], res["labels"]
    )
    order = torch.argsort(delta, descending=True).tolist()
    print("\nSinks by epsilon rule (sorted by Δ = bar_A - others_mean):")
    shown = 0
    for j in order:
        mark = "★" if bool(is_sink[j]) else " "
        tok = labels[j] if j < len(labels) else f"pos_{j}"
        print(f"{mark} pos {j:3d}  Δ={float(delta[j]):8.4f}  "
              f"bar_A={float(bar_A[j]):8.4f}  others={float(others[j]):8.4f}  token='{tok}'")
        shown += 1
        if shown >= topk:
            break

def compute_attention_evolution(blocks_data, global_tokens, prompt_len, exclude_self=False):
    """
    Compute how attention to each token position evolves over time.
    Returns: dict with token position -> attention trajectory across all steps/blocks
    """
    evolution_data = defaultdict(list)
    step_info = []  # Track which block/step each point belongs to
    
    for block_idx in sorted(blocks_data.keys()):
        W = blocks_data[block_idx]['attention']  # (T, L, H, S, S)
        tokens_per_step = blocks_data[block_idx]['tokens']
        
        T, L, H, S, _ = W.shape
        # Average over layers and heads
        A = W.mean(dim=(1,2))  # (T, S, S)
        
        if exclude_self:
            A = A * (1.0 - torch.eye(S).unsqueeze(0))
        
        # Compute incoming attention for each position
        incoming = A.sum(dim=-2) 
        
        # Save data
        for t in range(T):
            step_tokens = tokens_per_step[t]
            for pos in range(len(step_tokens)):      
                token_str = step_tokens[pos]
                attention_received = float(incoming[t, pos])
                evolution_data[pos].append(attention_received)
                if pos == len(evolution_data) - 1: 
                    step_info.append({
                        'block': block_idx,
                        'step': t,
                        'global_step': len(step_info)
                    })
    
    return evolution_data, step_info

def plot_attention_evolution(evolution_data, step_info, global_tokens, prompt_len, top_k=20):
    """Plot attention evolution for top-k most attended tokens."""
    
    # Calculate total attention for each position to find top-k
    total_attention = {}
    for pos, trajectory in evolution_data.items():
        total_attention[pos] = sum(trajectory)
    
    # Get top-k positions
    top_positions = sorted(total_attention.keys(), 
                          key=lambda x: total_attention[x], 
                          reverse=True)[:top_k]
    
    # Create the plot
    plt.figure(figsize=(15, 10))
    
    # Create color map - different colors for prompt vs generated tokens
    colors = plt.cm.tab20(np.linspace(0, 1, top_k))
    
    for i, pos in enumerate(top_positions):
        trajectory = evolution_data[pos]
        token_str = global_tokens[pos] if pos < len(global_tokens) else f"pos_{pos}"
        
        # Mark if it's a prompt token
        is_prompt = pos < prompt_len
        linestyle = '-' if is_prompt else '--'
        alpha = 1.0 if is_prompt else 0.7
        
        plt.plot(trajectory, color=colors[i], linestyle=linestyle, 
                alpha=alpha, linewidth=2, label=f"{pos}: '{token_str}'" + (" [P]" if is_prompt else " [G]"))
    
    # Add block boundaries
    current_block = -1
    for i, info in enumerate(step_info):
        if info['block'] != current_block:
            plt.axvline(x=i, color='red', linestyle=':', alpha=0.5)
            plt.text(i, plt.ylim()[1]*0.9, f"Block {info['block']}", 
                    rotation=90, fontsize=8, alpha=0.7)
            current_block = info['block']
    
    plt.xlabel('Generation Step')
    plt.ylabel('Incoming Attention Mass')
    plt.title(f'Attention Evolution: Top {top_k} Tokens\n(Solid=Prompt, Dashed=Generated)')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return plt.gcf()

#def plot_block_heatmaps_separate(blocks_data, global_tokens, prompt_len, max_tokens=50, epsilon=0.0):
#    """Create separate heatmaps for each block showing attention patterns with sink metrics on x-axis."""
#    
#    figures = []
#    
#    for block_idx in sorted(blocks_data.keys()):
#        W = blocks_data[block_idx]['attention']  # (T, L, H, S, S)
#        tokens_per_step = blocks_data[block_idx]['tokens']
#        
#        # Compute sink metrics for this block
#        sink_res = sink_metric_epsilon(W, tokens_per_step, epsilon=epsilon, exclude_self=True)
#        delta_values = sink_res['delta']
#        
#        # Average over time, layers, and heads to get overall attention pattern
#        A = W.mean(dim=(0, 1, 2))  # (S, S)
#        
#        # Limit to max_tokens for readability
#        display_size = min(max_tokens, A.shape[0])
#        A_display = A[:display_size, :display_size]
#        delta_display = delta_values[:display_size]
#        
#        # Get token labels for y-axis (queries)
#        step_tokens = tokens_per_step[-1]  # Use final step tokens
#        token_labels = [f"{i}:{tok[:8]}" for i, tok in enumerate(step_tokens[:display_size])]
#        
#        # Create x-axis labels with sink metric values (delta)
#        sink_labels = [f"{i}:Δ={float(delta_display[i]):.3f}" for i in range(display_size)]
#        
#        # Create separate figure for this block
#        fig, ax = plt.subplots(1, 1, figsize=(12, 10))
#        
#        # Create heatmap
#        sns.heatmap(A_display.numpy(), 
#                   xticklabels=sink_labels, 
#                   yticklabels=token_labels,
#                   cmap='Blues', 
#                   ax=ax,
#                   cbar_kws={'label': 'Attention Weight'})
#        
#        # Mark prompt boundary
#        if prompt_len < display_size:
#            ax.axhline(y=prompt_len, color='red', linestyle='--', alpha=0.7)
#            ax.axvline(x=prompt_len, color='red', linestyle='--', alpha=0.7)
#        
#        ax.set_title(f'Block {block_idx}\nAverage Attention Pattern\n(X-axis shows Sink Metric Δ values)')
#        ax.set_xlabel('Key Tokens (Position:Δ=Sink_Metric)')
#        ax.set_ylabel('Query Tokens (Position:Token)')
#        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)
#        plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8)
#        
#        plt.tight_layout()
#        figures.append(fig)
#    
#    return figures

def plot_block_heatmaps_separate(blocks_data, global_tokens, prompt_len, max_tokens=50, epsilon=0.0):
    """Create separate heatmaps for each block showing attention patterns with sink metrics on x-axis."""
    
    figures = []
    
    for block_idx in sorted(blocks_data.keys()):
        W = blocks_data[block_idx]['attention']  # (T, L, H, S, S)
        tokens_per_step = blocks_data[block_idx]['tokens']
        
        # Compute sink metrics for this block
        sink_res = sink_metric_epsilon(W, tokens_per_step, epsilon=epsilon, exclude_self=True)
        delta_values = sink_res['delta']
        
        # Average over time, layers, and heads to get overall attention pattern
        A = W.mean(dim=(0, 1, 2))  # (S, S)
        
        # Limit to max_tokens for readability
        display_size = min(max_tokens, A.shape[0])
        A_display = A[:display_size, :display_size]
        delta_display = delta_values[:display_size]
        
        # Get token labels for y-axis (queries)
        step_tokens = tokens_per_step[-1]  # Use final step tokens
        
        # Dynamic sizing based on number of tokens
        width = max(12, display_size * 0.15)  # Scale width with tokens
        height = max(10, display_size * 0.12)  # Scale height with tokens
        
        # Create separate figure for this block
        fig, ax = plt.subplots(1, 1, figsize=(width, height))
        
        # Determine label spacing based on display_size for readability
        if display_size <= 50:
            x_step = 1  # Show every label
            y_step = 1
            x_fontsize = 8
            y_fontsize = 8
        elif display_size <= 100:
            x_step = 2  # Show every 2nd label
            y_step = 2
            x_fontsize = 7
            y_fontsize = 7
        else:
            x_step = 2  # Show every 4th label
            y_step = 2
            x_fontsize = 5
            y_fontsize = 5
        
        # Create subsampled labels for better readability
        x_labels = []
        y_labels = []
        
        for i in range(display_size):
            if i % x_step == 0:
                x_labels.append(f"{i}:Δ={float(delta_display[i]):.3f}")
            else:
                x_labels.append("")
                
            if i % y_step == 0:
                tok = step_tokens[i] if i < len(step_tokens) else f"pos_{i}"
                y_labels.append(f"{i}:{tok[:6]}")  # Shorter token display
            else:
                y_labels.append("")
        
        # Create heatmap
        sns.heatmap(A_display.numpy(), 
                   xticklabels=x_labels, 
                   yticklabels=y_labels,
                   cmap='viridis', 
                   ax=ax,
                   cbar_kws={'label': 'Attention Weight'})
        
        # Mark prompt boundary
        if prompt_len < display_size:
            ax.axhline(y=prompt_len, color='red', linestyle='--', alpha=0.7, linewidth=2)
            ax.axvline(x=prompt_len, color='red', linestyle='--', alpha=0.7, linewidth=2)
            # Add text annotation for prompt boundary
            ax.text(prompt_len + 1, prompt_len/2, 'Prompt\nBoundary', 
                   color='red', fontsize=10, weight='bold')
        
        ax.set_title(f'Block {block_idx} - Average Attention Pattern\n(X-axis: Sink Metric Δ values)', 
                    fontsize=14, weight='bold')
        ax.set_xlabel('Key Tokens (Position:Δ=Sink_Metric)', fontsize=12)
        ax.set_ylabel('Query Tokens (Position:Token)', fontsize=12)
        
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=x_fontsize)
        plt.setp(ax.get_yticklabels(), rotation=0, fontsize=y_fontsize)
        
        plt.tight_layout()
        figures.append(fig)
    
    return figures


def save_separate_heatmaps(blocks_data, global_tokens, prompt_len, args, output_dir):
    """Save separate heatmap files for each block."""
    
    print("Creating separate block heatmaps with sink metrics...")
    figures = plot_block_heatmaps_separate(
        blocks_data, global_tokens, prompt_len, 
        args.max_tokens, args.epsilon
    )
    
    # Save each figure separately
    for i, fig in enumerate(figures):
        filename = f"{output_dir}/block_{i}_heatmap_with_sink_metrics.png"
        fig.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Saved block {i} heatmap to {filename}")
        plt.close(fig)  # Close figure to free memory


def plot_attention_distribution(evolution_data, global_tokens, prompt_len):
    """Plot distribution of attention across prompt vs generated tokens."""
    
    prompt_attention = []
    generated_attention = []
    
    for pos, trajectory in evolution_data.items():
        total_attn = sum(trajectory)
        if pos < prompt_len:
            prompt_attention.append(total_attn)
        else:
            generated_attention.append(total_attn)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Box plot comparison
    data_to_plot = [prompt_attention, generated_attention]
    labels = [f'Prompt Tokens\n(n={len(prompt_attention)})', 
              f'Generated Tokens\n(n={len(generated_attention)})']
    
    bp = ax1.boxplot(data_to_plot, labels=labels, patch_artist=True)
    bp['boxes'][0].set_facecolor('lightblue')
    bp['boxes'][1].set_facecolor('lightcoral')
    ax1.set_ylabel('Total Attention Received')
    ax1.set_title('Attention Distribution: Prompt vs Generated')
    ax1.grid(True, alpha=0.3)
    
    # Histogram comparison
    ax2.hist(prompt_attention, alpha=0.7, bins=20, label='Prompt', color='lightblue', density=True)
    ax2.hist(generated_attention, alpha=0.7, bins=20, label='Generated', color='lightcoral', density=True)
    ax2.set_xlabel('Total Attention Received')
    ax2.set_ylabel('Density')
    ax2.set_title('Attention Distribution Histograms')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def identify_attention_patterns(evolution_data, step_info, global_tokens, prompt_len):
    """Identify and report interesting attention patterns."""
    
    patterns = {
        'persistent_sinks': [],  # Tokens with consistently high attention
        'revelation_spikes': [],  # Tokens with attention spikes
        'decay_patterns': [],    # Tokens with declining attention
        'prompt_anchors': [],    # Prompt tokens with sustained high attention
    }
    
    for pos, trajectory in evolution_data.items():
        if len(trajectory) < 3:  # Need minimum data
            continue
            
        trajectory = np.array(trajectory)
        token_str = global_tokens[pos] if pos < len(global_tokens) else f"pos_{pos}"
        is_prompt = pos < prompt_len
        
        # Persistent sinks: high mean attention with low variance
        mean_attn = np.mean(trajectory)
        std_attn = np.std(trajectory)
        cv = std_attn / (mean_attn + 1e-8)  # coefficient of variation
        
        if mean_attn > np.percentile(list(np.concatenate(list(evolution_data.values()))), 90):
            if cv < 0.5:  # Low variability
                patterns['persistent_sinks'].append({
                    'position': pos,
                    'token': token_str,
                    'mean_attention': mean_attn,
                    'cv': cv,
                    'is_prompt': is_prompt
                })
        
        # Revelation spikes: sudden increases in attention
        if len(trajectory) > 1:
            diff = np.diff(trajectory)
            max_spike = np.max(diff) if len(diff) > 0 else 0
            if max_spike > np.percentile(np.concatenate([np.diff(t) for t in evolution_data.values()]), 95):
                spike_step = np.argmax(diff)
                patterns['revelation_spikes'].append({
                    'position': pos,
                    'token': token_str,
                    'spike_magnitude': max_spike,
                    'spike_step': spike_step,
                    'is_prompt': is_prompt
                })
        
        # Prompt anchors: prompt tokens with sustained attention
        if is_prompt and mean_attn > np.percentile(list(np.concatenate(list(evolution_data.values()))), 75):
            patterns['prompt_anchors'].append({
                'position': pos,
                'token': token_str,
                'mean_attention': mean_attn,
                'is_prompt': is_prompt
            })
    
    return patterns

def print_pattern_analysis(patterns):
    """Print analysis of identified attention patterns."""
    
    print("\n" + "="*80)
    print("ATTENTION PATTERN ANALYSIS")
    print("="*80)
    
    print(f"\n1. PERSISTENT SINKS ({len(patterns['persistent_sinks'])} found):")
    print("   Tokens with consistently high attention (low variability)")
    for item in sorted(patterns['persistent_sinks'], key=lambda x: x['mean_attention'], reverse=True)[:10]:
        print(f"   {item['position']:3d}: '{item['token']:<15}' "
              f"mean={item['mean_attention']:.3f} cv={item['cv']:.3f} "
              f"{'[PROMPT]' if item['is_prompt'] else '[GENERATED]'}")
    
    print(f"\n2. REVELATION SPIKES ({len(patterns['revelation_spikes'])} found):")
    print("   Tokens with sudden attention increases")
    for item in sorted(patterns['revelation_spikes'], key=lambda x: x['spike_magnitude'], reverse=True)[:10]:
        print(f"   {item['position']:3d}: '{item['token']:<15}' "
              f"spike={item['spike_magnitude']:.3f} at_step={item['spike_step']} "
              f"{'[PROMPT]' if item['is_prompt'] else '[GENERATED]'}")
    
    print(f"\n3. PROMPT ANCHORS ({len(patterns['prompt_anchors'])} found):")
    print("   Prompt tokens maintaining high attention throughout generation")
    for item in sorted(patterns['prompt_anchors'], key=lambda x: x['mean_attention'], reverse=True)[:10]:
        print(f"   {item['position']:3d}: '{item['token']:<15}' "
              f"mean={item['mean_attention']:.3f}")

def main():
    parser = argparse.ArgumentParser(description="Visualize LLaDA attention patterns")
    parser.add_argument("attn_dir", type=str, help="Directory with block_*_attn_weights.pt files")
    parser.add_argument("--top_k", type=int, default=10,
                       help="Number of top tokens to show in evolution plot")
    parser.add_argument("--max_tokens", type=int, default=128,
                       help="Maximum tokens to show in heatmaps")
    parser.add_argument("--save-plots", action="store_true", default = True,
                       help="Save plots to files instead of displaying")
    parser.add_argument("--epsilon", type=float, default=0.2,
                help="Additive epsilon threshold for sink detection (paper's rule).")
    parser.add_argument("--mode", choices=["excess_rank", "epsilon_rule"], default="epsilon_rule",
                help="Use legacy ranking or the paper's epsilon-based rule.")
    args = parser.parse_args()
    
    print(f"Loading attention data from {args.attn_dir}")
    blocks_data, global_tokens, prompt_len = load_all_blocks(args.attn_dir)
    print(f"Loaded {len(blocks_data)} blocks, {len(global_tokens)} total tokens, prompt_len={prompt_len}")
    
    print("Computing attention evolution...")
    evolution_data, step_info = compute_attention_evolution(
        blocks_data, global_tokens, prompt_len)
    
    print("Analyzing attention patterns...")
    patterns = identify_attention_patterns(evolution_data, step_info, global_tokens, prompt_len)
    print_pattern_analysis(patterns)
    
    print("Creating visualizations...")

    # Attention Evolution Plot
    fig1 = plot_attention_evolution(evolution_data, step_info, global_tokens, prompt_len, args.top_k)
    if args.save_plots:
        fig1.savefig(f"{args.attn_dir}/attention_evolution.png", dpi=150, bbox_inches='tight')
        print(f"Saved attention evolution plot to {args.attn_dir}/attention_evolution.png")
    
    # Attention Distribution plot
    fig3 = plot_attention_distribution(evolution_data, global_tokens, prompt_len)
    if args.save_plots:
        fig3.savefig(f"{args.attn_dir}/attention_distribution.png", dpi=150, bbox_inches='tight')
        print(f"Saved attention distribution plot to {args.attn_dir}/attention_distribution.png")

    save_separate_heatmaps(blocks_data, global_tokens, prompt_len, args, args.attn_dir)
    
    print("\nEpsilon-based sink analysis:")
    for block_idx in sorted(blocks_data.keys()):
        W = blocks_data[block_idx]['attention']
        toks = blocks_data[block_idx]['tokens']
        res = sink_metric_epsilon(W, toks, epsilon=args.epsilon, exclude_self=False)
        print(f"\n=== Block {block_idx} :: epsilon = {args.epsilon} ===")
        print_epsilon_sinks(res, topk=args.top_k)

        
    print("\nVisualization complete!")

if __name__ == "__main__":
    main()
