import argparse
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import colors
from typing import Optional, Literal
from PIL import Image, ImageDraw, ImageFont
import cv2
import numpy as np
import torch
import os
plt.ioff()

def plot_model_vid(attn: torch.Tensor, subdir:str, save_dir:str, original_input_tokens:Optional[list[list[str]]]=None, \
  model:Optional[Literal["LLaDA", "Dream", "MMaDA"]]=None) -> None:
    """
    Plot a video of the model's attention map over time. It's == plot_attention_vid, but aggregated across all layers and heads.
    
    Args:
        attn: Attention tensor with shape [n_steps, seq_len, seq_len]
        subdir: Directory where weights are. Must be provided
        save_dir: Directory to save the plot
        original_input_tokens: List of token strings for axis labels
        model: The model used to generate the videos (really important if it was Dream)
    """
    cmap = mpl.colormaps['viridis']

    FPS = {2: 1, 4: 1, 8: 1, 16:4, 32: 4, 64: 8, 128: 16} # {steps: FPS}

    folder_name = os.path.dirname(subdir).split('/')[-1] # Name of the folder where the weights are, used as UID

    IMG_SIZE = 1024
    X_OFFSET = 100
    Y_OFFSET = 100
    ERASE_IT = 6 # Number of iterations to overwrite a text with white to erase it (manually tuned)
    font:ImageFont.FreeTypeFont = ImageFont.load_default(8) #type: ignore

    steps = attn.size(0)

    blocks = None # Variable only used if original_input_tokens not provided
    
    num_tokens = attn.shape[-1]
    
    blocks = len(list(filter(lambda x: x.endswith("attn_weights.pt"), os.listdir(subdir))))

    if not original_input_tokens:
        original_input_tokens:list[list[str]] = []

        # Dream has a different way of storing token ids compared to LLaDA. In Dream each block has its corresponding steps token ids.
        # In LLaDA, every block has its own token ids, alongside previous ones
        if model == "Dream":
            for block_idx in range(blocks):
                filepath = f"{subdir}/block_{block_idx}_attn_weights.pt"
                original_input_tokens += torch.load(filepath, weights_only=True, map_location='cpu')['input_tokens']
        else:
            original_input_tokens = torch.load(f"{subdir}/block_{blocks-1}_attn_weights.pt", weights_only=False)['input_tokens']

    cell_size = IMG_SIZE // num_tokens

    # Make a dir for frames
    frames_folder = os.path.join(save_dir, "model_imgs")
    os.makedirs(frames_folder, exist_ok=True)

    # Precompute the text drawing and space (scales much better)
    _, descent = font.getmetrics()
    tok_measures = {tok: (font.getbbox(tok)[2], font.getbbox(tok)[3] - descent) for tok in original_input_tokens[-1]}

    if model == "Dream":
        tok_measures["<|mask|>"] = (font.getbbox("<|mask|>")[2], font.getbbox("<|mask|>")[3] - descent)

    TOK_IMG_WIDTH = 95 # Visually tuned
    vertical_text_img = Image.new("RGB", (TOK_IMG_WIDTH, IMG_SIZE+Y_OFFSET), "white")
    horizontal_text_img = Image.new("RGB", (TOK_IMG_WIDTH, IMG_SIZE+Y_OFFSET), "white")
    
    draw_vertical_text = ImageDraw.Draw(vertical_text_img)
    draw_horizontal_text = ImageDraw.Draw(horizontal_text_img)

    for i, token in enumerate(original_input_tokens[0]):
        x = TOK_IMG_WIDTH - tok_measures[token][0]  # Align text to the right
        yv = i * cell_size + Y_OFFSET + (cell_size - tok_measures[token][1]) // 2
        yh = i * cell_size + X_OFFSET + (cell_size - tok_measures[token][1]) // 2
        draw_vertical_text.text((x, yv), token, fill="black", font=font)
        draw_horizontal_text.text((0, yh), token, fill="black", font=font)

    def draw_step(attention:np.ndarray, step:int, block_num:Optional[int]=None, block_size:Optional[int]=None) -> None:
        glob_step = block_num * block_size + step if type(block_num) == int and type(block_size) == int else step

        img = Image.new("RGB", (IMG_SIZE+50, IMG_SIZE+50), color="white")

        norm = colors.Normalize()
        colours = (cmap(norm(attention[step]))[:,:,:-1]*255).astype(np.uint8)
        
        heatmap_grid = np.repeat(np.repeat(colours, cell_size, axis=1), cell_size, 0)

        # Create the heatmap (vectorized = efficient)
        heatmap_img = Image.fromarray(heatmap_grid, 'RGB')

        # Paste heatmap to final image
        img.paste(heatmap_img, (X_OFFSET, Y_OFFSET))
        
        if original_input_tokens:
            if glob_step > 0:
                for i, (prev_tok, curr_tok) in enumerate(zip(original_input_tokens[glob_step-1], original_input_tokens[glob_step])):
                    if prev_tok != curr_tok:
                        prev_tok_width, prev_tok_height = tok_measures[prev_tok]
                        x = TOK_IMG_WIDTH - prev_tok_width  # Align text to the right
                        yv = i * cell_size + Y_OFFSET + (cell_size - prev_tok_height) // 2
                        yh = i * cell_size + X_OFFSET + (cell_size - prev_tok_height) // 2

                        for _ in range(ERASE_IT):
                            draw_vertical_text.text((x, yv), prev_tok, fill="white", font=font)
                            draw_horizontal_text.text((0, yh), prev_tok, fill="white", font=font)

                        curr_tok_width, curr_tok_height = tok_measures[curr_tok]
                        x = TOK_IMG_WIDTH - curr_tok_width  # Align text to the right
                        yv = i * cell_size + Y_OFFSET + (cell_size - curr_tok_height) // 2
                        yh = i * cell_size + X_OFFSET + (cell_size - curr_tok_height) // 2
                        draw_vertical_text.text((x, yv), curr_tok, fill="black", font=font)
                        draw_horizontal_text.text((0, yh), curr_tok, fill="black", font=font)


            img.paste(vertical_text_img, (0,0))
            img.paste(horizontal_text_img.rotate(90, expand=True), (0,25))

        img.save(f"{frames_folder}/frame_{glob_step:03d}.png")


    for step in range(steps):
        max_attn = attn[step].float().quantile(0.9995).item() # Used to get much better and cleaner visualizations as 
                                                         # there are really dense points sometimes
        draw_step(attn.clamp(0, max_attn).float().cpu().detach().numpy(), step) #type: ignore

    
    # Assemble video with OpenCV
    frame = cv2.imread(f"{frames_folder}/frame_000.png")
    
    fps = FPS[steps]

    out = cv2.VideoWriter(os.path.join(save_dir, f"model-attention-{folder_name}.mp4"), cv2.VideoWriter_fourcc(*'mp4v'), fps, (IMG_SIZE+50, IMG_SIZE+50)) #type: ignore
    
    for t in range(steps):
        frame = cv2.imread(f"{frames_folder}/frame_{t:03d}.png")
        out.write(frame) #type: ignore

    out.release()
    print(f"🎞️ Saved model's video!")


def plot_attention_vid(attn: torch.Tensor|bool, layers:list[int], heads:list[list[int]], original_input_tokens:Optional[list[list[str]]]=None, \
     save_dir:Optional[str]=None, model:Optional[Literal["LLaDA", "Dream", "MMaDA"]]=None, \
     subdir:Optional[str]=None) -> None:
    """
    Plot a video of attention maps for multiple layers and heads.
    
    Args:
        attn: Attention tensor with shape [n_steps, n_layers, n_heads, seq_len, seq_len] or False, if False the attn_weights are loaded here. True returns an error
        layers: List of layer indices to plot
        heads: 2D list of head indices to plot, where heads[i] corresponds to layers[i]
        original_input_tokens: List of token strings for axis labels
        save_dir: Directory to save the plot
        model: The model used to generate the videos (really important if it was Dream)
        subdir: Directory where weights are. Must be provided if attn == False
    """
    cmap = mpl.colormaps['viridis']

    FPS = {2: 1, 4: 1, 8: 1, 16:4, 32: 4, 64: 8, 128: 16} # {steps: FPS}

    IMG_SIZE = 1024
    X_OFFSET = 100
    Y_OFFSET = 100
    ERASE_IT = 6 # Number of iterations to overwrite a text with white to erase it (manually tuned)
    font:ImageFont.FreeTypeFont = ImageFont.load_default(8) #type: ignore

    blocks = None # Variable only used if attn == False
    if type(attn) == torch.Tensor:
        num_tokens = attn.shape[-1]
    else:
        if attn:
            raise ValueError(f"The attention parameter cannot be equal to True.")
        if not subdir:
            raise ValueError(f"The subdir directory must be provided if attn == False.")
        blocks = len(list(filter(lambda x: x.endswith("attn_weights.pt"), os.listdir(subdir))))

        original_input_tokens:list[list[str]] = []

        # Dream has a different way of storing token ids compared to LLaDA. In Dream each block has its corresponding steps token ids
        # in LLaDA, every block has its own token ids, alongside previous ones
        if model == "Dream":
            for block_idx in range(blocks):
                filepath = f"{subdir}/block_{block_idx}_attn_weights.pt"
                original_input_tokens += torch.load(filepath, weights_only=True, map_location='cpu')['input_tokens']
        else:
            original_input_tokens = torch.load(f"{subdir}/block_{blocks-1}_attn_weights.pt", weights_only=False)['input_tokens']
        num_tokens = len(original_input_tokens[0])

    cell_size = IMG_SIZE // num_tokens

    # Make base dir for head attentions
    if save_dir is None:
        raise ValueError("save_dir must be provided")
    os.makedirs(os.path.join(save_dir, "head_attentions"), exist_ok=True)

    for layer, layer_heads in zip(layers, heads):
        for head in layer_heads:
            # Create folder for this specific head
            head_folder = os.path.join(save_dir, f"head_attentions/L_{layer:02d}-H_{head:02d}")
            os.makedirs(head_folder, exist_ok=True)
            
            # Precompute the text drawing and space (scales much better)
            if original_input_tokens:
                _, descent = font.getmetrics()
                tok_measures = {tok: (font.getbbox(tok)[2], font.getbbox(tok)[3] - descent) for tok in original_input_tokens[-1]}

                if model == "Dream":
                    tok_measures["<|mask|>"] = (font.getbbox("<|mask|>")[2], font.getbbox("<|mask|>")[3] - descent)

                TOK_IMG_WIDTH = 95 # Visually tuned
                vertical_text_img = Image.new("RGB", (TOK_IMG_WIDTH, IMG_SIZE+Y_OFFSET), "white")
                horizontal_text_img = Image.new("RGB", (TOK_IMG_WIDTH, IMG_SIZE+Y_OFFSET), "white")
                
                draw_vertical_text = ImageDraw.Draw(vertical_text_img)
                draw_horizontal_text = ImageDraw.Draw(horizontal_text_img)

                for i, token in enumerate(original_input_tokens[0]):
                    x = TOK_IMG_WIDTH - tok_measures[token][0]  # Align text to the right
                    yv = i * cell_size + Y_OFFSET + (cell_size - tok_measures[token][1]) // 2
                    yh = i * cell_size + X_OFFSET + (cell_size - tok_measures[token][1]) // 2
                    draw_vertical_text.text((x, yv), token, fill="black", font=font)
                    draw_horizontal_text.text((0, yh), token, fill="black", font=font)

            def draw_step(attention:np.ndarray, step:int, block_num:Optional[int]=None, block_size:Optional[int]=None) -> None:
                glob_step = block_num * block_size + step if type(block_num) == int and type(block_size) == int else step

                img = Image.new("RGB", (IMG_SIZE+50, IMG_SIZE+50), color="white")

                norm = colors.Normalize()
                colours = (cmap(norm(attention[step]))[:,:,:-1]*255).astype(np.uint8)
                
                heatmap_grid = np.repeat(np.repeat(colours, cell_size, axis=1), cell_size, 0)

                # Create the heatmap (vectorized = efficient)
                heatmap_img = Image.fromarray(heatmap_grid, 'RGB')

                # Paste heatmap to final image
                img.paste(heatmap_img, (X_OFFSET, Y_OFFSET))
                
                if original_input_tokens:
                    if glob_step > 0:
                        for i, (prev_tok, curr_tok) in enumerate(zip(original_input_tokens[glob_step-1], original_input_tokens[glob_step])):
                            if prev_tok != curr_tok:
                                prev_tok_width, prev_tok_height = tok_measures[prev_tok]
                                x = TOK_IMG_WIDTH - prev_tok_width  # Align text to the right
                                yv = i * cell_size + Y_OFFSET + (cell_size - prev_tok_height) // 2
                                yh = i * cell_size + X_OFFSET + (cell_size - prev_tok_height) // 2

                                for _ in range(ERASE_IT):
                                    draw_vertical_text.text((x, yv), prev_tok, fill="white", font=font)
                                    draw_horizontal_text.text((0, yh), prev_tok, fill="white", font=font)

                                curr_tok_width, curr_tok_height = tok_measures[curr_tok]
                                x = TOK_IMG_WIDTH - curr_tok_width  # Align text to the right
                                yv = i * cell_size + Y_OFFSET + (cell_size - curr_tok_height) // 2
                                yh = i * cell_size + X_OFFSET + (cell_size - curr_tok_height) // 2
                                draw_vertical_text.text((x, yv), curr_tok, fill="black", font=font)
                                draw_horizontal_text.text((0, yh), curr_tok, fill="black", font=font)


                    img.paste(vertical_text_img, (0,0))
                    img.paste(horizontal_text_img.rotate(90, expand=True), (0,25))

                img.save(os.path.join(head_folder, f"frame_{glob_step:03d}.png"))


            if blocks:
                for block_num in range(blocks):
                    # Long but memory efficient line
                    if model == "Dream":
                        # Remember to slice in Dream as we need dimensions [step, layer, head, seq_len, seq_len], 
                        # and Dream actually has [step, layer, batch_size, head, seq_len, seq_len]
                        attention = torch.stack(tuple(map(lambda x: x[:,0], torch.load(f"{subdir}/block_{block_num}_attn_weights.pt", weights_only=False)['attn_weights'])))[:,layer,head].float().cpu().detach().numpy()
                    else:
                        attention = torch.stack(torch.load(f"{subdir}/block_{block_num}_attn_weights.pt", weights_only=False)['attn_weights'])[:,layer,head].float().cpu().detach().numpy()
                    block_size = attention.shape[0]
                    for step in range(block_size): 
                        draw_step(attention, step, block_num, block_size)

                    # This gets recomputed to the same value every time to avoid loading unnecesary tensors
                    steps = blocks * block_size
            else:
                attention = attn[:,layer,head].float().cpu().detach().numpy() #type: ignore
                steps = attention.shape[0]
                for step in range(steps):
                    draw_step(attention, step)

            

            # Assemble video with OpenCV
            frame = cv2.imread(os.path.join(head_folder, "frame_000.png"))
            
            fps = FPS[steps]

            out = cv2.VideoWriter(os.path.join(head_folder, f"attention-L{layer:02d}-H{head:02d}.mp4"), cv2.VideoWriter_fourcc(*'mp4v'), fps, (IMG_SIZE+50, IMG_SIZE+50)) #type: ignore

            for t in range(steps):
                frame = cv2.imread(os.path.join(head_folder, f"frame_{t:03d}.png"))
                out.write(frame) #type: ignore

            out.release()
            print(f"🎞️ Saved video of layer {layer:02d} and head {head:02d}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create heatmaps and videos for a single model at the time")
    parser.add_argument('model', type=str, help="Name of the model to load: LLaDA, Dream or MMaDA")
    parser.add_argument('root_dir', type=str, help="Directory where the runs of the model are, and only of the selected model, sharing directory with others model may incur in issues. e.g. ./runs, not ./runs/T1104_154227-S128-L128-B32")

    args = parser.parse_args()

    model = (args.model).lower()
    root_dir = args.root_dir

    subdirs = [os.path.join(root_dir, f, "attn_weights") for f in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, f)) if os.path.isdir(os.path.join(os.path.join(root_dir, f), "attn_weights"))]
    layers = [0, 2, 4, 8, 12, 18, 26, 28, 29, 30, 31]
    heads = [[10, 14, 11, 13, 3],
    [15, 20, 31, 26, 28],
    [6, 9, 19, 27, 29],
    [19, 6, 29, 8, 10],
    [25, 14, 9, 26, 13],
    [2, 9, 28, 30, 15],
    [19, 22, 28, 10, 24],
    [22, 11, 26, 8, 7],
    [23, 8, 0, 17, 19],
    [9, 12, 13, 8, 19],
    [21, 28, 5, 23, 10]]


    # For Dream we use these values, as the model reaches up until layer and head 28
    if model == "dream":
        layers = [0, 2, 4, 8, 12, 16, 18, 22, 25, 26]
        heads = [[10, 14, 11, 13, 3],
        [15, 20, 4, 26, 21],
        [6, 9, 19, 27, 12],
        [19, 6, 1, 8, 10],
        [25, 14, 9, 26, 13],
        [2, 9, 16, 18, 15],
        [19, 22, 17, 10, 24],
        [22, 11, 26, 8, 7],
        [23, 8, 0, 17, 19],
        [9, 12, 13, 8, 19],
        [21, 23, 5, 3, 10]]


    for subdir in subdirs:
        save_dir = f"./heatmaps_db/{model}/{subdir.split('/')[-2]}"
        os.makedirs(save_dir, exist_ok=True)

        tot_attn = []
        tokens = []
        for i in range(4):
            if model == "dream":
                block_info = torch.load(os.path.join(subdir, f"block_{i}_attn_weights.pt"))
                tokens += block_info["input_tokens"]
                tot_attn.append(torch.stack(block_info["attn_weights"], dim=0)[:,:,0])
                del block_info
            else:
                block_attn = torch.stack(torch.load(os.path.join(subdir, f"block_{i}_attn_weights.pt"))["attn_weights"], dim=0)
                tot_attn.append(block_attn)
                del block_attn
                tokens = torch.load(os.path.join(subdir, f"block_3_attn_weights.pt"))["input_tokens"] if model != "dream" else None
        tot_attn = torch.cat(tot_attn, dim=0)

        plot_model_vid(tot_attn.sum(1).sum(1)/(tot_attn.size(1)*tot_attn.size(2)), subdir, save_dir, tokens, model.capitalize()) # type: ignore
        # Generate attention videos for specific layers and heads
        plot_attention_vid(tot_attn, layers, heads, original_input_tokens=tokens, save_dir=save_dir, model=model.capitalize()) # type: ignore
    
        del tot_attn

if __name__ == "__main__":
    main()