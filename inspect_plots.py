import json

def inspect_notebook(path, out_txt):
    with open(path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    lines = []
    lines.append(f"NOTEBOOK: {path}")
    lines.append(f"Total cells: {len(nb.get('cells', []))}")
    for idx, cell in enumerate(nb.get('cells', [])):
        cell_type = cell.get('cell_type')
        source = ''.join(cell.get('source', []))
        if cell_type == 'code':
            has_plot = any(k in source for k in ['plt.', 'sns.', 'plotly', 'px.', 'go.', 'savefig'])
            if has_plot:
                header = ''
                for l in source.split('\n')[:5]:
                    if l.strip().startswith('#'):
                        header += l.strip() + ' | '
                lines.append(f"\n--- Cell {idx} (Code) ---")
                lines.append(f"Header: {header}")
                for l in source.split('\n'):
                    l_str = l.strip()
                    if any(l_str.startswith(k) or 'savefig' in l_str or 'title(' in l_str or 'show(' in l_str for k in ['plt.', 'sns.', 'fig.', 'axes[', 'fig =']):
                        lines.append('   ' + l_str)
        elif cell_type == 'markdown':
            first_line = source.split('\n')[0].strip() if source else ''
            if first_line.startswith('#'):
                lines.append(f"[MD {idx}]: {first_line}")
    with open(out_txt, 'w', encoding='utf-8') as out:
        out.write('\n'.join(lines))
    print(f"Done {path} -> {out_txt}")

inspect_notebook('falgu_ml.ipynb', 'falgu_ml_plots_summary.txt')
inspect_notebook('paired_model.ipynb', 'paired_model_plots_summary.txt')
