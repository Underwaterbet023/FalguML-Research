import json

def extract_falgu_plots():
    with open('falgu_ml.ipynb', 'r', encoding='utf-8') as f:
        nb = json.load(f)
    with open('falgu_plot_details.txt', 'w', encoding='utf-8') as out_f:
        out_f.write("=== falgu_ml.ipynb ===\n")
        
        for idx, cell in enumerate(nb.get('cells', [])):
            if cell.get('cell_type') != 'code':
                continue
            src = ''.join(cell.get('source', []))
            if any(w in src for w in ['plt.figure', 'plt.subplots', 'sns.heatmap', 'px.', 'go.Figure']):
                first_lines = [l.strip() for l in src.split('\n')[:4] if l.strip().startswith('#')]
                out_f.write(f"\nCell {idx}: {' '.join(first_lines)}\n")
                lines = src.split('\n')
                for l_i, l in enumerate(lines):
                    ls = l.strip()
                    if any(ls.startswith(k) or 'savefig' in ls or 'px.' in ls or 'go.Figure' in ls or 'plt.subplots' in ls or 'plt.figure' in ls or 'plt.show' in ls for k in ['plt.', 'sns.', 'fig.']):
                        out_f.write(f"  L{l_i+1}: {ls}\n")

extract_falgu_plots()
print("Saved falgu_plot_details.txt")

