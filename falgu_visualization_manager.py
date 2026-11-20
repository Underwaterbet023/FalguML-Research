import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

class FalguVisualizationManager:
    def __init__(self, output_dir="falgu_ml_outputs", project_name="Falgu ML Soil Moisture Pipeline"):
        self.output_dir = output_dir
        self.project_name = project_name
        self.png_dir = os.path.join(output_dir, "PNG")
        self.interactive_dir = os.path.join(output_dir, "Interactive")
        self.registry_file = os.path.join(output_dir, "registry.json")
        
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.png_dir, exist_ok=True)
        os.makedirs(self.interactive_dir, exist_ok=True)
        
        self.registry = []
        if os.path.exists(self.registry_file):
            try:
                with open(self.registry_file, 'r', encoding='utf-8') as f:
                    self.registry = json.load(f)
            except Exception:
                self.registry = []

    def save_dual_visualization(self, fig_mpl, fig_plotly, plot_id, title="", category="General", description="", original_path=None, show_inline=True):
        """
        Saves both the static PNG and interactive HTML version with matching filenames.
        Optionally displays inline in Jupyter notebook.
        """
        png_main = os.path.join(self.output_dir, f"{plot_id}.png")
        png_sub = os.path.join(self.png_dir, f"{plot_id}.png")
        html_main = os.path.join(self.output_dir, f"{plot_id}.html")
        html_sub = os.path.join(self.interactive_dir, f"{plot_id}.html")
        
        # Save Matplotlib figure
        if fig_mpl is not None:
            fig_mpl.savefig(png_main, dpi=300, bbox_inches='tight')
            fig_mpl.savefig(png_sub, dpi=300, bbox_inches='tight')
            if original_path:
                fig_mpl.savefig(original_path, dpi=300, bbox_inches='tight')
        
        # Save Plotly figure
        if fig_plotly is not None:
            # Update layout for publication aesthetics & responsiveness
            fig_plotly.update_layout(
                autosize=True,
                margin=dict(l=50, r=40, t=60, b=50),
                font=dict(family="Arial, sans-serif", size=12),
                template="plotly_white",
                hovermode="closest"
            )
            fig_plotly.write_html(html_main, include_plotlyjs="cdn", full_html=True)
            fig_plotly.write_html(html_sub, include_plotlyjs="cdn", full_html=True)
            
            # Show inline in Jupyter
            if show_inline:
                try:
                    fig_plotly.show()
                except Exception:
                    pass

        # Update registry
        entry = {
            "id": plot_id,
            "title": title or plot_id,
            "category": category,
            "description": description,
            "png_file": f"{plot_id}.png",
            "html_file": f"{plot_id}.html",
            "png_path": png_main,
            "html_path": html_main
        }
        # Avoid duplicate ids
        self.registry = [r for r in self.registry if r.get("id") != plot_id]
        self.registry.append(entry)
        
        with open(self.registry_file, 'w', encoding='utf-8') as f:
            json.dump(self.registry, f, indent=2)
            
        return png_main, html_main

    # ---------------- Plotly Builder Helpers ---------------- #
    @staticmethod
    def create_hist_box_subplot(data_series, name="Soil Moisture", unit="kg/m²", bins=50):
        fig = make_subplots(rows=1, cols=2, subplot_titles=(f'{name} Distribution', f'{name} Boxplot'))
        fig.add_trace(
            go.Histogram(x=data_series, nbinsx=bins, marker_color='skyblue', marker_line=dict(color='black', width=1), opacity=0.75, name="Distribution", hovertemplate=f"{name}: %{{x:.3f}}<br>Count: %{{y}}<extra></extra>"),
            row=1, col=1
        )
        fig.add_trace(
            go.Box(y=data_series, marker_color='#1f77b4', boxmean=True, name="Boxplot", hovertemplate=f"{name}: %{{y:.3f}}<extra></extra>"),
            row=1, col=2
        )
        fig.update_xaxes(title_text=f"{name} ({unit})", row=1, col=1)
        fig.update_yaxes(title_text="Frequency", row=1, col=1)
        fig.update_yaxes(title_text=f"{name} ({unit})", row=1, col=2)
        fig.update_layout(title_text=f"{name} Exploratory Distribution Analysis", showlegend=False)
        return fig

    @staticmethod
    def create_horizontal_bar(labels, values, title, xlabel="Value", color_positive='#2ca02c', color_negative='#d62728'):
        colors = [color_positive if v >= 0 else color_negative for v in values]
        fig = go.Figure(go.Bar(
            y=labels,
            x=values,
            orientation='h',
            marker_color=colors,
            text=[f"{v:.3f}" for v in values],
            textposition='auto',
            hovertemplate="Feature: %{y}<br>Value: %{x:.4f}<extra></extra>"
        ))
        fig.update_layout(
            title=title,
            xaxis_title=xlabel,
            yaxis_title="",
            yaxis=dict(autorange="reversed"),
            shapes=[dict(type="line", x0=0, x1=0, y0=-0.5, y1=len(labels)-0.5, line=dict(color="black", width=1))]
        )
        return fig

    @staticmethod
    def create_heatmap(matrix_df, title="Correlation Matrix", colorscale="RdBu_r", zmin=-1.0, zmax=1.0, fmt=".2f"):
        z_vals = matrix_df.values
        x_cols = list(matrix_df.columns)
        y_cols = list(matrix_df.index)
        text_vals = np.vectorize(lambda v: f"{v:{fmt}}" if not np.isnan(v) else "")(z_vals)
        
        fig = go.Figure(data=go.Heatmap(
            z=z_vals,
            x=x_cols,
            y=y_cols,
            text=text_vals,
            texttemplate="%{text}",
            colorscale=colorscale,
            zmin=zmin,
            zmax=zmax,
            colorbar=dict(title="Correlation"),
            hoverongaps=False
        ))
        fig.update_layout(
            title=title,
            xaxis=dict(tickangle=-45),
            yaxis=dict(autorange="reversed")
        )
        return fig

    @staticmethod
    def create_multi_metric_bars(model_names, metric_dict, title="Model Evaluation Metrics"):
        """
        metric_dict: {'RMSE': vals, 'MAE': vals, 'R2': vals}
        """
        n_metrics = len(metric_dict)
        titles = list(metric_dict.keys())
        fig = make_subplots(rows=1, cols=n_metrics, subplot_titles=titles)
        
        palette = ['#1f77b4', '#aec7e8', '#ff7f0e', '#ffbb78', '#2ca02c', '#98df8a', '#d62728', '#ff9896']
        for i, (m_name, m_vals) in enumerate(metric_dict.items(), start=1):
            fig.add_trace(
                go.Bar(
                    x=model_names,
                    y=m_vals,
                    text=[f"{v:.4f}" for v in m_vals],
                    textposition='auto',
                    marker_color=palette[:len(model_names)],
                    name=m_name,
                    showlegend=False,
                    hovertemplate=f"Model: %{{x}}<br>{m_name}: %{{y:.4f}}<extra></extra>"
                ),
                row=1, col=i
            )
            fig.update_xaxes(tickangle=-30, row=1, col=i)
            fig.update_yaxes(title_text=m_name, row=1, col=i)
            
        fig.update_layout(title_text=title)
        return fig

    @staticmethod
    def create_grouped_bars(categories, series_dict, title="Comparison Across Splits", y_title="Metric Value"):
        """
        series_dict: {'Train': [val1, val2], 'Val': [...], 'Test': [...]}
        """
        fig = go.Figure()
        for s_name, s_vals in series_dict.items():
            fig.add_trace(go.Bar(
                x=categories,
                y=s_vals,
                name=s_name,
                text=[f"{v:.4f}" for v in s_vals],
                textposition='auto',
                hovertemplate=f"Category: %{{x}}<br>{s_name}: %{{y:.4f}}<extra></extra>"
            ))
        fig.update_layout(
            barmode='group',
            title=title,
            yaxis_title=y_title,
            xaxis=dict(tickangle=-20)
        )
        return fig

    @staticmethod
    def create_timeseries_comparison(actual, predictions_dict, title="Time Series Comparison", xlabel="Timestep", ylabel="Soil Moisture (kg/m²)", n_points=None):
        """
        predictions_dict: {'Model 1': pred1, 'Model 2': pred2}
        """
        fig = go.Figure()
        idx_range = list(range(len(actual) if n_points is None else min(n_points, len(actual))))
        y_act = actual[:len(idx_range)]
        
        fig.add_trace(go.Scatter(
            x=idx_range,
            y=y_act,
            mode='lines',
            name='Actual',
            line=dict(color='black', width=2.5),
            hovertemplate="Timestep: %{x}<br>Actual: %{y:.4f}<extra></extra>"
        ))
        
        palette = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
        for i, (m_name, m_pred) in enumerate(predictions_dict.items()):
            y_pred = m_pred[:len(idx_range)]
            fig.add_trace(go.Scatter(
                x=idx_range,
                y=y_pred,
                mode='lines',
                name=m_name,
                line=dict(color=palette[i % len(palette)], width=1.5),
                opacity=0.85,
                hovertemplate=f"Timestep: %{{x}}<br>{m_name}: %{{y:.4f}}<extra></extra>"
            ))
            
        fig.update_layout(
            title=title,
            xaxis_title=xlabel,
            yaxis_title=ylabel,
            xaxis=dict(rangeslider=dict(visible=True))
        )
        return fig

    @staticmethod
    def create_scatter_grid(splits_data, title="Predictions vs Actual across Splits"):
        """
        splits_data: [{'split': 'Train', 'y_true': ..., 'y_pred': ..., 'r2': ..., 'rmse': ...}, ...]
        """
        n_splits = len(splits_data)
        subplot_titles = [f"{d['split']} Set (R²={d['r2']:.4f}, RMSE={d['rmse']:.4f})" for d in splits_data]
        fig = make_subplots(rows=1, cols=n_splits, subplot_titles=subplot_titles)
        
        colors = ['#1f77b4', '#2ca02c', '#ff7f0e']
        for i, d in enumerate(splits_data, start=1):
            yt = np.array(d['y_true'])
            yp = np.array(d['y_pred'])
            fig.add_trace(
                go.Scatter(
                    x=yt,
                    y=yp,
                    mode='markers',
                    marker=dict(color=colors[(i-1)%len(colors)], size=5, opacity=0.4),
                    name=d['split'],
                    showlegend=False,
                    hovertemplate="Actual: %{x:.4f}<br>Predicted: %{y:.4f}<extra></extra>"
                ),
                row=1, col=i
            )
            # 1:1 diagonal line
            min_v = min(yt.min(), yp.min())
            max_v = max(yt.max(), yp.max())
            fig.add_trace(
                go.Scatter(
                    x=[min_v, max_v],
                    y=[min_v, max_v],
                    mode='lines',
                    line=dict(color='red', dash='dash', width=1.5),
                    name='1:1 Line',
                    showlegend=(i == 1)
                ),
                row=1, col=i
            )
            fig.update_xaxes(title_text="Actual Soil Moisture (kg/m²)", row=1, col=i)
            fig.update_yaxes(title_text="Predicted Soil Moisture (kg/m²)", row=1, col=i)
            
        fig.update_layout(title_text=title)
        return fig

    @staticmethod
    def create_multihorizon_line_plots(horizons, metrics_dict, title="Multi-Horizon Forecast Degradation"):
        """
        metrics_dict: {'RMSE': vals, 'MAE': vals, 'R2': vals}
        """
        titles = [f"{k} vs Forecast Horizon" for k in metrics_dict.keys()]
        fig = make_subplots(rows=1, cols=len(metrics_dict), subplot_titles=titles)
        colors = ['#d62728', '#1f77b4', '#2ca02c']
        
        for i, (m_name, vals) in enumerate(metrics_dict.items(), start=1):
            fig.add_trace(
                go.Scatter(
                    x=horizons,
                    y=vals,
                    mode='lines+markers',
                    marker=dict(size=8),
                    line=dict(color=colors[(i-1)%len(colors)], width=2),
                    name=m_name,
                    text=[f"{v:.4f}" for v in vals],
                    hovertemplate=f"Horizon: %{{x}} days<br>{m_name}: %{{y:.4f}}<extra></extra>"
                ),
                row=1, col=i
            )
            fig.update_xaxes(title_text="Forecast Horizon (days)", row=1, col=i)
            fig.update_yaxes(title_text=m_name, row=1, col=i)
            
        fig.update_layout(title_text=title, showlegend=False)
        return fig

    @staticmethod
    def create_forecast_grid(horizons_data, title="Multi-Horizon Forecasts: Actual vs Predicted", n_show=200):
        """
        horizons_data: [{'horizon': 1, 'actual': ..., 'pred': ..., 'r2': ..., 'rmse': ...}, ...]
        """
        n = len(horizons_data)
        rows = 2 if n > 3 else 1
        cols = int(np.ceil(n / rows))
        titles = [f"{d['horizon']}-Day Ahead (R²={d.get('r2', 0):.4f}, RMSE={d.get('rmse', 0):.4f})" for d in horizons_data]
        fig = make_subplots(rows=rows, cols=cols, subplot_titles=titles)
        
        for idx, d in enumerate(horizons_data):
            r = (idx // cols) + 1
            c = (idx % cols) + 1
            act = d['actual'][:n_show]
            pred = d['pred'][:n_show]
            fig.add_trace(
                go.Scatter(
                    y=act,
                    mode='lines',
                    line=dict(color='black', width=1.5),
                    name='Actual',
                    showlegend=(idx == 0),
                    hovertemplate="Index: %{x}<br>Actual: %{y:.4f}<extra></extra>"
                ),
                row=r, col=c
            )
            fig.add_trace(
                go.Scatter(
                    y=pred,
                    mode='lines',
                    line=dict(color='#ff7f0e', width=1.3),
                    opacity=0.85,
                    name='Predicted',
                    showlegend=(idx == 0),
                    hovertemplate=f"{d['horizon']}-Day Pred: %{{y:.4f}}<extra></extra>"
                ),
                row=r, col=c
            )
            fig.update_xaxes(title_text="Test Timestep", row=r, col=c)
            fig.update_yaxes(title_text="Soil Moisture (kg/m²)", row=r, col=c)
            
        fig.update_layout(title_text=title)
        return fig

    def generate_gallery_dashboard(self):
        """
        Creates an index.html scientific dashboard in the output directory
        allowing side-by-side PNG and Interactive preview for every registered figure.
        """
        index_path = os.path.join(self.output_dir, "index.html")
        
        cards_html = []
        for r in sorted(self.registry, key=lambda x: x.get('id', '')):
            pid = r.get('id')
            title = r.get('title')
            cat = r.get('category', 'General')
            png_file = r.get('png_file')
            html_file = r.get('html_file')
            
            card = f"""
            <div class="figure-card" data-category="{cat}">
                <div class="card-header">
                    <span class="badge">{cat}</span>
                    <span class="plot-id">{pid}</span>
                </div>
                <h3 class="card-title">{title}</h3>
                <div class="card-media">
                    <img src="{png_file}" alt="{title}" loading="lazy" class="thumbnail" onclick="openModal('{pid}', '{title}', '{png_file}', '{html_file}')">
                </div>
                <div class="card-actions">
                    <a href="{png_file}" target="_blank" class="btn btn-png">Download PNG</a>
                    <a href="{html_file}" target="_blank" class="btn btn-interactive">Open Interactive</a>
                </div>
            </div>
            """
            cards_html.append(card)
            
        categories = sorted(list(set(r.get('category', 'General') for r in self.registry)))
        cat_buttons = [f'<button class="tab-btn active" onclick="filterCat(\'all\')">All Figures ({len(self.registry)})</button>']
        for c in categories:
            cnt = sum(1 for r in self.registry if r.get('category') == c)
            cat_buttons.append(f'<button class="tab-btn" onclick="filterCat(\'{c}\')">{c} ({cnt})</button>')
            
        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{self.project_name} - Visualizations Gallery</title>
    <style>
        :root {{
            --bg: #0f172a;
            --surface: #1e293b;
            --surface-hover: #334155;
            --primary: #3b82f6;
            --primary-hover: #2563eb;
            --accent: #10b981;
            --text: #f8fafc;
            --text-muted: #94a3b8;
            --border: #334155;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background: var(--bg);
            color: var(--text);
            line-height: 1.5;
            padding: 2rem;
        }}
        header {{
            max-width: 1400px;
            margin: 0 auto 2rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid var(--border);
            padding-bottom: 1.5rem;
        }}
        h1 {{ font-size: 1.8rem; font-weight: 700; color: #fff; }}
        .subtitle {{ color: var(--text-muted); font-size: 0.95rem; margin-top: 0.3rem; }}
        .search-bar {{
            display: flex;
            gap: 1rem;
            align-items: center;
        }}
        input[type="text"] {{
            background: var(--surface);
            border: 1px solid var(--border);
            color: #fff;
            padding: 0.6rem 1.2rem;
            border-radius: 8px;
            font-size: 0.9rem;
            outline: none;
            width: 280px;
        }}
        input[type="text"]:focus {{ border-color: var(--primary); }}
        .tabs {{
            max-width: 1400px;
            margin: 0 auto 2rem;
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }}
        .tab-btn {{
            background: var(--surface);
            border: 1px solid var(--border);
            color: var(--text-muted);
            padding: 0.5rem 1rem;
            border-radius: 6px;
            cursor: pointer;
            font-size: 0.85rem;
            transition: all 0.2s;
        }}
        .tab-btn:hover, .tab-btn.active {{
            background: var(--primary);
            color: #fff;
            border-color: var(--primary);
        }}
        .gallery-grid {{
            max-width: 1400px;
            margin: 0 auto;
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(360px, 1fr));
            gap: 1.5rem;
        }}
        .figure-card {{
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 10px;
            overflow: hidden;
            display: flex;
            flex-direction: column;
            transition: transform 0.2s, border-color 0.2s;
        }}
        .figure-card:hover {{
            transform: translateY(-3px);
            border-color: var(--primary);
        }}
        .card-header {{
            padding: 0.8rem 1rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid var(--border);
        }}
        .badge {{
            background: rgba(59, 130, 246, 0.15);
            color: var(--primary);
            padding: 0.2rem 0.6rem;
            border-radius: 4px;
            font-size: 0.75rem;
            font-weight: 600;
        }}
        .plot-id {{
            font-family: monospace;
            font-size: 0.8rem;
            color: var(--text-muted);
        }}
        .card-title {{
            padding: 0.8rem 1rem;
            font-size: 1rem;
            font-weight: 600;
            color: #fff;
            flex-grow: 1;
        }}
        .card-media {{
            background: #000;
            position: relative;
            padding-top: 56.25%;
            overflow: hidden;
            cursor: pointer;
        }}
        .thumbnail {{
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            object-fit: contain;
            transition: opacity 0.2s;
        }}
        .thumbnail:hover {{ opacity: 0.9; }}
        .card-actions {{
            padding: 0.8rem 1rem;
            display: flex;
            gap: 0.6rem;
            border-top: 1px solid var(--border);
            background: rgba(15, 23, 42, 0.5);
        }}
        .btn {{
            flex: 1;
            text-align: center;
            padding: 0.5rem 0;
            border-radius: 6px;
            text-decoration: none;
            font-size: 0.85rem;
            font-weight: 500;
            transition: background 0.2s;
        }}
        .btn-png {{
            background: var(--surface-hover);
            color: var(--text);
            border: 1px solid var(--border);
        }}
        .btn-png:hover {{ background: #475569; }}
        .btn-interactive {{
            background: var(--primary);
            color: #fff;
        }}
        .btn-interactive:hover {{ background: var(--primary-hover); }}
        
        /* Modal for side-by-side or large view */
        .modal {{
            display: none;
            position: fixed;
            top: 0; left: 0; width: 100%; height: 100%;
            background: rgba(0, 0, 0, 0.85);
            z-index: 1000;
            backdrop-filter: blur(4px);
        }}
        .modal-content {{
            position: absolute;
            top: 50%; left: 50%;
            transform: translate(-50%, -50%);
            width: 90vw; height: 90vh;
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 12px;
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }}
        .modal-header {{
            padding: 1rem 1.5rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid var(--border);
        }}
        .modal-body {{
            flex: 1;
            display: flex;
            gap: 1rem;
            padding: 1rem;
            overflow: hidden;
        }}
        .modal-half {{
            flex: 1;
            display: flex;
            flex-direction: column;
            background: #000;
            border-radius: 8px;
            overflow: hidden;
        }}
        .half-title {{
            padding: 0.5rem 1rem;
            background: var(--surface);
            font-size: 0.85rem;
            font-weight: 600;
            color: var(--text-muted);
            border-bottom: 1px solid var(--border);
        }}
        iframe {{ width: 100%; height: 100%; border: none; }}
        .modal-img {{ width: 100%; height: 100%; object-fit: contain; }}
        .close-btn {{
            background: none; border: none; color: #fff; font-size: 1.5rem; cursor: pointer;
        }}
    </style>
</head>
<body>
    <header>
        <div>
            <h1>{self.project_name}</h1>
            <div class="subtitle">Complete Visualizations Inventory &bull; Matplotlib PNG (300 DPI) &amp; Interactive Plotly HTML Pairs</div>
        </div>
        <div class="search-bar">
            <input type="text" id="searchInput" placeholder="Search figures..." onkeyup="filterCards()">
        </div>
    </header>

    <div class="tabs">
        {''.join(cat_buttons)}
    </div>

    <div class="gallery-grid" id="galleryGrid">
        {''.join(cards_html)}
    </div>

    <div id="plotModal" class="modal">
        <div class="modal-content">
            <div class="modal-header">
                <h2 id="modalTitle">Figure Preview</h2>
                <button class="close-btn" onclick="closeModal()">&times;</button>
            </div>
            <div class="modal-body">
                <div class="modal-half">
                    <div class="half-title">Static PNG (300 DPI Publication Quality)</div>
                    <img id="modalImg" class="modal-img" src="" alt="PNG View">
                </div>
                <div class="modal-half">
                    <div class="half-title">Interactive Plotly (Zoom, Pan, Tooltips, Legend Toggles)</div>
                    <iframe id="modalIframe" src=""></iframe>
                </div>
            </div>
        </div>
    </div>

    <script>
        function filterCards() {{
            const query = document.getElementById('searchInput').value.toLowerCase();
            document.querySelectorAll('.figure-card').forEach(card => {{
                const text = card.innerText.toLowerCase();
                card.style.display = text.includes(query) ? 'flex' : 'none';
            }});
        }}
        function filterCat(cat) {{
            document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
            event.target.classList.add('active');
            document.querySelectorAll('.figure-card').forEach(card => {{
                if (cat === 'all' || card.getAttribute('data-category') === cat) {{
                    card.style.display = 'flex';
                }} else {{
                    card.style.display = 'none';
                }}
            }});
        }}
        function openModal(id, title, png, html) {{
            document.getElementById('modalTitle').innerText = id + ": " + title;
            document.getElementById('modalImg').src = png;
            document.getElementById('modalIframe').src = html;
            document.getElementById('plotModal').style.display = 'block';
        }}
        function closeModal() {{
            document.getElementById('plotModal').style.display = 'none';
            document.getElementById('modalIframe').src = '';
        }}
        window.onclick = function(e) {{
            if (e.target == document.getElementById('plotModal')) closeModal();
        }}
    </script>
</body>
</html>
        """
        with open(index_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        return index_path
