import json
import base64
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

print("=" * 70)
print("EXTRACTING GROUND TRUTH VISUALIZATIONS FROM FALGU_ML.IPYNB")
print("=" * 70)

with open('falgu_ml.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

with open('falgu_ml_outputs/registry.json', 'r', encoding='utf-8') as f:
    registry = json.load(f)

# Complete 79-plot mapping: id -> (cell_idx, png_output_idx, plotly_output_idx_or_None)
plot_mappings = {
    # EDA
    "01_soil_moisture_distribution": (4, 3, 5),
    "02_feature_correlations": (4, 7, 8),
    "03_feature_correlation_matrix": (4, 10, 11),
    # Final Feature Set (11 features + target)
    "04_final_feature_correlation_matrix": (14, 1, 2),
    "05_final_feature_correlations_target": (14, 3, 4),
    # Baseline Models
    "06_baseline_test_metrics": (19, 1, 6),
    "07_baseline_overfitting_diagnosis": (19, 2, 7),
    "08_baseline_predictions_timeseries": (19, 3, 8),
    "09_baseline_residual_distributions": (19, 4, 9),
    # Seasonal Performance
    "10_seasonal_r2_all_models": (20, 1, 4),
    "11_seasonal_rmse_all_models": (20, 2, 6),
    # GRU Model
    "12_gru_training_history": (22, 7, 9),
    "13_gru_predictions_timeseries": (23, 1, 4),
    "14_gru_scatter_actual_vs_pred": (23, 2, 5),
    "15_gru_performance_metrics": (23, 3, None),
    "16_gru_multihorizon_metrics": (27, 1, 2),
    # LSTM Model
    "17_lstm_training_history": (29, 7, 8),
    "18_lstm_predictions_timeseries": (30, 1, 4),
    "19_lstm_scatter_actual_vs_pred": (30, 2, 5),
    "20_lstm_performance_metrics": (30, 3, 6),
    "21_multihorizon_lstm_training": (31, 7, None),
    "22_multihorizon_lstm_forecasts": (32, 1, 3),
    # BiLSTM Model
    "23_bilstm_training_history": (34, 7, 8),
    "24_bilstm_predictions_timeseries": (35, 1, 4),
    "25_bilstm_scatter_actual_vs_pred": (35, 2, None),
    "26_bilstm_performance_metrics": (35, 3, None),
    "27_multihorizon_bilstm_training": (36, 7, None),
    "28_multihorizon_bilstm_forecasts": (37, 1, None),
    # ESN Model
    "29_esn_day_ahead_overview": (39, 1, None),
    "30_esn_optuna_tuning": (41, 4, None),
    "31_esn_optimized_predictions": (41, 6, None),
    "32_esn_metric_comparison": (42, 1, None),
    "33_esn_scatter_comparison": (42, 2, None),
    "34_esn_timeseries_comparison": (42, 3, None),
    "35_esn_overlay_comparison": (42, 4, None),
    "36_esn_multiday_metrics": (43, 1, None),
    "37_esn_multiday_timeseries": (43, 2, None),
    "38_esn_multiday_scatter": (43, 3, None),
    "39_esn_lag_combinations_r2": (44, 1, None),
    # PINN Model
    "40_pinn_training_diagnostics": (46, 1, None),
    "41_pinn_predictions_timeseries": (47, 1, None),
    "42_pinn_scatter_actual_vs_pred": (47, 2, None),
    "43_pinn_performance_metrics": (47, 3, None),
    "44_pinn_water_balance_diagnostics": (48, 0, None),
    "45_pinn_multihorizon_metrics": (49, 1, None),
    "46_pinn_multihorizon_forecasts": (49, 2, None),
    # CNN-LSTM Model
    "47_cnn_lstm_training_history": (51, 7, None),
    "48_cnn_lstm_predictions_vs_actual": (51, 9, None),
    "49_cnn_lstm_predictions_timeseries": (52, 1, None),
    "50_cnn_lstm_scatter_actual_vs_pred": (52, 2, None),
    "51_cnn_lstm_performance_metrics": (52, 3, None),
    "52_cnn_lstm_multiday_metrics": (53, 1, None),
    "53_cnn_lstm_multiday_timeseries": (53, 2, None),
    "54_cnn_lstm_multiday_scatter": (53, 3, None),
    "55_cnn_lstm_multiday_errors": (53, 4, None),
    # TCN-LSTM Model
    "56_tcn_lstm_training_history": (55, 7, None),
    "57_tcn_lstm_predictions_vs_actual": (55, 9, None),
    "58_tcn_lstm_predictions_timeseries": (56, 1, None),
    "59_tcn_lstm_scatter_actual_vs_pred": (56, 2, None),
    "60_tcn_lstm_performance_metrics": (56, 3, None),
    "61_tcn_lstm_multiday_metrics": (57, 2, None),
    "62_tcn_lstm_multiday_timeseries": (57, 3, None),
    "63_tcn_lstm_multiday_scatter": (57, 4, None),
    # Wavelet Standalone
    "64_wavelet_ushape_standalone": (60, 1, None),
    "65_wavelet_heatmap_standalone": (60, 2, None),
    # 30-Day Sequence Models
    "66_gru_30d_training_history": (65, 7, None),
    "67_lstm_30d_training_history": (66, 7, None),
    "68_bilstm_30d_training_history": (67, 7, None),
    "69_cnn_lstm_30d_training_history": (68, 7, None),
    "70_tcn_lstm_30d_training_history": (69, 7, None),
    # Definitive Wavelet & Best Model
    "71_wavelet_ushape_definitive": (75, 1, 13),  # Plotly is in cell 74 out 13
    "72_wavelet_heatmap_definitive": (75, 3, 15), # Plotly is in cell 74 out 15
    "73_cwt_actual_scalogram": (75, 5, None),
    "74_cwt_all_models_subplots": (75, 7, 19),    # Plotly is in cell 75 out 19
    "75_cwt_all_residuals_subplots": (75, 9, 20), # Plotly is in cell 75 out 20
    "76_wavelet_bands_reconstruction": (75, 11, None),
    "77_best_model_timeseries": (75, 13, None),
    "78_best_model_scatter": (75, 15, None),
    "79_best_model_residuals": (75, 17, None),
}

# Special cell location for cell 74 plotly items
special_plotly_cells = {
    "71_wavelet_ushape_definitive": (74, 13),
    "72_wavelet_heatmap_definitive": (74, 15),
    "74_cwt_all_models_subplots": (75, 19),
    "75_cwt_all_residuals_subplots": (75, 20)
}

# Helper to create responsive HTML page for Plotly
def make_plotly_html(plotly_div_str, title):
    return f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        html, body {{
            margin: 0;
            padding: 0;
            width: 100%;
            height: 100%;
            overflow: hidden;
            background-color: #ffffff;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }}
        .plotly-graph-div {{
            width: 100vw !important;
            height: 100vh !important;
            min-height: 520px;
        }}
    </style>
    <script>
        window.addEventListener('resize', function() {{
            var divs = document.getElementsByClassName('plotly-graph-div');
            for (var i = 0; i < divs.length; i++) {{
                if (window.Plotly && divs[i]) {{
                    Plotly.Plots.resize(divs[i]);
                }}
            }}
        }});
    </script>
</head>
<body>
    <div style="height:100%; width:100%;">
        {plotly_div_str}
    </div>
</body>
</html>
"""

# Helper to create pan-and-zoom interactive viewer HTML for static figures
def make_zoomable_viewer_html(png_filename, title):
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        html, body {{
            margin: 0;
            padding: 0;
            width: 100%;
            height: 100%;
            overflow: hidden;
            background: #0f172a;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            color: #f8fafc;
        }}
        .viewer-container {{
            width: 100vw;
            height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
            position: relative;
            overflow: hidden;
            user-select: none;
            cursor: grab;
        }}
        .viewer-container:active {{
            cursor: grabbing;
        }}
        .viewer-img {{
            max-width: 95vw;
            max-height: 92vh;
            object-fit: contain;
            border-radius: 8px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.6);
            transform-origin: center center;
            transition: transform 0.1s ease-out;
            background: #ffffff;
        }}
        .toolbar {{
            position: fixed;
            bottom: 20px;
            left: 50%;
            transform: translateX(-50%);
            display: flex;
            gap: 10px;
            background: rgba(15, 23, 42, 0.88);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255,255,255,0.18);
            border-radius: 30px;
            padding: 8px 16px;
            box-shadow: 0 10px 25px rgba(0,0,0,0.5);
            z-index: 100;
        }}
        .tool-btn {{
            background: rgba(255,255,255,0.12);
            color: white;
            border: none;
            border-radius: 50%;
            width: 36px;
            height: 36px;
            display: flex;
            align-items: center;
            justify-content: center;
            cursor: pointer;
            font-size: 16px;
            font-weight: bold;
            transition: all 0.2s;
        }}
        .tool-btn:hover {{
            background: #2563eb;
            transform: scale(1.1);
        }}
        .badge-info {{
            position: fixed;
            top: 16px;
            left: 20px;
            background: rgba(15, 23, 42, 0.85);
            backdrop-filter: blur(8px);
            border: 1px solid rgba(255,255,255,0.15);
            padding: 6px 14px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 0.05em;
            color: #93c5fd;
            z-index: 100;
        }}
    </style>
</head>
<body>
    <div class="badge-info">High-Resolution Scientific View (Pan &amp; Zoom Enabled)</div>
    <div class="viewer-container" id="container">
        <img src="{png_filename}" alt="{title}" class="viewer-img" id="img" draggable="false" />
    </div>
    
    <div class="toolbar">
        <button class="tool-btn" onclick="zoomIn()" title="Zoom In">+</button>
        <button class="tool-btn" onclick="zoomOut()" title="Zoom Out">−</button>
        <button class="tool-btn" onclick="resetZoom()" title="Reset View">↺</button>
    </div>

    <script>
        const container = document.getElementById('container');
        const img = document.getElementById('img');
        let scale = 1;
        let translateX = 0;
        let translateY = 0;
        let isDragging = false;
        let startX = 0;
        let startY = 0;

        function updateTransform() {{
            img.style.transform = `translate(${{translateX}}px, ${{translateY}}px) scale(${{scale}})`;
        }}

        function zoomIn() {{
            scale = Math.min(scale * 1.25, 6);
            updateTransform();
        }}

        function zoomOut() {{
            scale = Math.max(scale / 1.25, 0.5);
            updateTransform();
        }}

        function resetZoom() {{
            scale = 1;
            translateX = 0;
            translateY = 0;
            updateTransform();
        }}

        container.addEventListener('wheel', (e) => {{
            e.preventDefault();
            if (e.deltaY < 0) {{
                zoomIn();
            }} else {{
                zoomOut();
            }}
        }});

        container.addEventListener('mousedown', (e) => {{
            if (e.button !== 0) return;
            isDragging = true;
            startX = e.clientX - translateX;
            startY = e.clientY - translateY;
        }});

        window.addEventListener('mousemove', (e) => {{
            if (!isDragging) return;
            translateX = e.clientX - startX;
            translateY = e.clientY - startY;
            updateTransform();
        }});

        window.addEventListener('mouseup', () => {{
            isDragging = false;
        }});
    </script>
</body>
</html>
"""

# Output directories
out_dir = "falgu_ml_outputs"
png_sub_dir = os.path.join(out_dir, "PNG")
int_sub_dir = os.path.join(out_dir, "Interactive")
os.makedirs(png_sub_dir, exist_ok=True)
os.makedirs(int_sub_dir, exist_ok=True)

success_png = 0
success_html = 0
plotly_extracted = 0

for item in registry:
    p_id = item['id']
    if p_id not in plot_mappings:
        print(f"Skipping {p_id} (not in mapping)")
        continue
    
    c_idx, o_idx_png, o_idx_plotly = plot_mappings[p_id]
    
    # 1. Extract PNG
    cell = nb['cells'][c_idx]
    if o_idx_png < len(cell['outputs']):
        out = cell['outputs'][o_idx_png]
        if 'image/png' in out.get('data', {}):
            png_bytes = base64.b64decode(out['data']['image/png'])
            
            # Write to main and sub directories
            main_png = os.path.join(out_dir, f"{p_id}.png")
            sub_png = os.path.join(png_sub_dir, f"{p_id}.png")
            with open(main_png, 'wb') as f:
                f.write(png_bytes)
            with open(sub_png, 'wb') as f:
                f.write(png_bytes)
            success_png += 1
        else:
            print(f"Warning: No PNG in cell {c_idx} out {o_idx_png} for {p_id}")
    else:
        print(f"Error: Invalid cell output index for {p_id}")
        
    # 2. Extract or Generate HTML
    html_content = ""
    # Check special plotly cells first
    if p_id in special_plotly_cells:
        s_cell_idx, s_out_idx = special_plotly_cells[p_id]
        s_cell = nb['cells'][s_cell_idx]
        if s_out_idx < len(s_cell['outputs']):
            out_data = s_cell['outputs'][s_out_idx].get('data', {})
            if 'text/html' in out_data:
                html_raw = ''.join(out_data['text/html'])
                html_content = make_plotly_html(html_raw, item['title'])
                plotly_extracted += 1
    elif o_idx_plotly is not None:
        if o_idx_plotly < len(cell['outputs']):
            out_data = cell['outputs'][o_idx_plotly].get('data', {})
            if 'text/html' in out_data:
                html_raw = ''.join(out_data['text/html'])
                html_content = make_plotly_html(html_raw, item['title'])
                plotly_extracted += 1

    if not html_content:
        # Fallback to responsive high-res zoomable pan-and-zoom viewer HTML
        html_content = make_zoomable_viewer_html(f"{p_id}.png", item['title'])

    main_html = os.path.join(out_dir, f"{p_id}.html")
    sub_html = os.path.join(int_sub_dir, f"{p_id}.html")
    with open(main_html, 'w', encoding='utf-8') as f:
        f.write(html_content)
    with open(sub_html, 'w', encoding='utf-8') as f:
        f.write(html_content)
    success_html += 1

print(f"\nExtraction Results:")
print(f" - Successfully extracted {success_png}/79 true notebook PNGs")
print(f" - Generated {success_html}/79 interactive HTML files ({plotly_extracted} native Plotly, {success_html - plotly_extracted} interactive zoomable)")
print("Done!")
