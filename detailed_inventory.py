import json
import re

def parse_notebook_plots(nb_path):
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    
    plots = []
    for cell_idx, cell in enumerate(nb.get('cells', [])):
        if cell.get('cell_type') != 'code':
            continue
        src = ''.join(cell.get('source', []))
        # Look for plot creations
        # Break down by plt.show() or fig.show() or plt.figure/plt.subplots blocks
        lines = src.split('\n')
        current_block = []
        block_idx = 0
        
        has_plots = any(k in src for k in ['plt.subplots', 'plt.figure', 'sns.heatmap', 'sns.barplot', 'px.', 'go.Figure'])
        if not has_plots:
            continue
            
        plots.append({
            'cell_idx': cell_idx,
            'source': src,
            'lines': lines
        })
    return plots

def summarize():
    falgu = parse_notebook_plots('falgu_ml.ipynb')
    paired = parse_notebook_plots('paired_model.ipynb')
    
    with open('plot_inventory.txt', 'w', encoding='utf-8') as out:
        out.write(f"=== FALGU_ML.IPYNB PLOT CELLS ({len(falgu)}) ===\n")
        for p in falgu:
            cidx = p['cell_idx']
            out.write(f"\n--- Cell {cidx} ---\n")
            # find titles, subplots, savefig, show
            for l in p['lines']:
                ls = l.strip()
                if any(k in ls for k in ['plt.subplots', 'plt.figure', 'set_title', 'plt.title', 'suptitle', 'plt.savefig', 'fig.write_html', 'px.', 'go.Figure']):
                    out.write(f"  {ls}\n")
                    
        out.write(f"\n\n=== PAIRED_MODEL.IPYNB PLOT CELLS ({len(paired)}) ===\n")
        for p in paired:
            cidx = p['cell_idx']
            out.write(f"\n--- Cell {cidx} ---\n")
            for l in p['lines']:
                ls = l.strip()
                if any(k in ls for k in ['plt.subplots', 'plt.figure', 'set_title', 'plt.title', 'suptitle', 'plt.savefig', 'fig.write_html', 'px.', 'go.Figure']):
                    out.write(f"  {ls}\n")

if __name__ == '__main__':
    summarize()
    print("Saved plot_inventory.txt")
