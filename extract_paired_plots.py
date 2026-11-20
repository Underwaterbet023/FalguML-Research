import json

def extract_plot_details(nb_path):
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    print(f"=== {nb_path} ===")
    
    for idx, cell in enumerate(nb.get('cells', [])):
        if cell.get('cell_type') != 'code':
            continue
        src = ''.join(cell.get('source', []))
        if any(w in src for w in ['plt.figure', 'plt.subplots', 'sns.heatmap', 'px.', 'go.Figure']):
            # Print cell header & lines where figure is created and where plt.show() / plt.savefig() occurs
            first_lines = [l.strip() for l in src.split('\n')[:4] if l.strip().startswith('#')]
            print(f"\nCell {idx}: {' '.join(first_lines)}")
            lines = src.split('\n')
            for l_i, l in enumerate(lines):
                ls = l.strip()
                if any(ls.startswith(k) or 'savefig' in ls or 'px.' in ls or 'go.Figure' in ls or 'plt.subplots' in ls or 'plt.figure' in ls or 'plt.show' in ls for k in ['plt.', 'sns.', 'fig.']):
                    print(f"  L{l_i+1}: {ls}")

extract_plot_details('paired_model.ipynb')
