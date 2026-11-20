import json

def parse_full_plots():
    for nb_name in ['falgu_ml.ipynb', 'paired_model.ipynb']:
        with open(nb_name, 'r', encoding='utf-8') as f:
            nb = json.load(f)
        
        print(f"\n==========================================")
        print(f"NOTEBOOK: {nb_name}")
        print(f"==========================================")
        
        for c_idx, cell in enumerate(nb.get('cells', [])):
            if cell.get('cell_type') != 'code':
                continue
            src = ''.join(cell.get('source', []))
            
            # Count plt.show() or fig.show() or plt.subplots/plt.figure occurrences
            if any(k in src for k in ['plt.subplots', 'plt.figure', 'sns.heatmap', 'sns.barplot', 'px.', 'go.Figure']):
                # Find cell title/comment
                comment = ""
                for line in src.split('\n')[:5]:
                    if line.strip().startswith('#'):
                        comment += line.strip() + " "
                
                # Split cell into plot blocks
                lines = src.split('\n')
                fig_creations = []
                for i, l in enumerate(lines):
                    ls = l.strip()
                    if ls.startswith('fig,') or ls.startswith('fig =') or ls.startswith('plt.figure') or 'sns.heatmap' in ls:
                        fig_creations.append((i+1, ls))
                
                shows = [i+1 for i, l in enumerate(lines) if 'plt.show()' in l]
                savefigs = [l.strip() for l in lines if 'savefig' in l]
                
                print(f"Cell {c_idx} | {comment[:60]}")
                print(f"   Figures initiated: {len(fig_creations)} -> {fig_creations}")
                print(f"   plt.show() count: {len(shows)} at lines {shows}")
                if savefigs:
                    print(f"   Existing savefigs: {savefigs}")

parse_full_plots()
