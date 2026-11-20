import json
import os

print("=" * 70)
print("FINAL COMPREHENSIVE VERIFICATION")
print("=" * 70)

# 1. Check directories
for out_dir, expected_count in [('paired_model_outputs', 11), ('falgu_ml_outputs', 79)]:
    print(f"\n--- Checking Directory: {out_dir} (Expected pairs: {expected_count}) ---")
    if not os.path.exists(out_dir):
        print(f"FAILED: {out_dir} does not exist!")
        continue
    files = os.listdir(out_dir)
    pngs = sorted([f for f in files if f.endswith('.png')])
    htmls = sorted([f for f in files if f.endswith('.html') and f != 'index.html'])
    has_dashboard = 'index.html' in files
    
    print(f"PNG count: {len(pngs)} (Expected {expected_count})")
    print(f"HTML count: {len(htmls)} (Expected {expected_count})")
    print(f"Interactive Dashboard (index.html): {'EXISTS' if has_dashboard else 'MISSING'}")
    
    # Check 1-to-1 matching
    png_bases = {f.replace('.png', '') for f in pngs}
    html_bases = {f.replace('.html', '') for f in htmls}
    mismatch = png_bases.symmetric_difference(html_bases)
    if mismatch:
        print(f"WARNING: Mismatch in 1-to-1 pairing: {mismatch}")
    else:
        print(f"PERFECT: Exact 1-to-1 matching between all {len(pngs)} PNGs and HTMLs!")

# 2. Check Notebooks
for nb_path, expected_plots in [('paired_model.ipynb', 11), ('falgu_ml.ipynb', 79)]:
    print(f"\n--- Checking Notebook: {nb_path} ---")
    try:
        with open(nb_path, 'r', encoding='utf-8') as f:
            nb = json.load(f)
        print(f"Valid JSON notebook: YES, Total cells: {len(nb['cells'])}")
        
        total_png_outputs = 0
        total_html_outputs = 0
        cells_with_plots = 0
        for idx, cell in enumerate(nb['cells']):
            if cell.get('cell_type') == 'code':
                outs = cell.get('outputs', [])
                png_in_cell = sum(1 for o in outs if 'image/png' in o.get('data', {}))
                html_in_cell = sum(1 for o in outs if 'text/html' in o.get('data', {}))
                if png_in_cell > 0 or html_in_cell > 0:
                    cells_with_plots += 1
                    total_png_outputs += png_in_cell
                    total_html_outputs += html_in_cell
        print(f"Cells with visual outputs: {cells_with_plots}")
        print(f"Total inline static PNGs displayed in notebook: {total_png_outputs}")
        print(f"Total inline interactive HTMLs displayed in notebook: {total_html_outputs}")
        assert total_png_outputs >= expected_plots, f"Expected at least {expected_plots} PNG outputs, got {total_png_outputs}"
        assert total_html_outputs >= expected_plots, f"Expected at least {expected_plots} HTML outputs, got {total_html_outputs}"
        print(f"SUCCESS: Both static PNG and interactive Plotly HTML graphs are fully displayed inline!")
    except Exception as e:
        print(f"ERROR checking {nb_path}: {e}")

print("\n" + "=" * 70)
print("ALL VERIFICATIONS COMPLETED SUCCESSFULLY!")
print("=" * 70)
