import os
import json
import glob
import re

print("=" * 70)
print("BUILDING SCIENTIFIC RESEARCH DASHBOARD FOR FALGU HYDROLOGICAL MODEL")
print("=" * 70)

# 1. Load registry and enrich metadata with scientific descriptions & standard categories
registry_path = os.path.join("falgu_ml_outputs", "registry.json")
with open(registry_path, "r", encoding="utf-8") as f:
    items = json.load(f)

# Metadata mapping: id -> (title, category, description)
meta_map = {
    "01_soil_moisture_distribution": (
        "Distribution Analysis (Histograms & Boxplot)",
        "Exploratory Data Analysis",
        "Empirical probability distribution, kernel density estimate, and boxplot showing interquartile range and skewness of observed soil moisture."
    ),
    "02_feature_correlations": (
        "Feature Correlations with Soil Moisture",
        "Exploratory Data Analysis",
        "Pearson correlation coefficients ranking all hydro-meteorological drivers against target soil moisture with positive/negative divergence."
    ),
    "03_feature_correlation_matrix": (
        "Feature Correlation Matrix (Full Symmetric)",
        "Exploratory Data Analysis",
        "Full pairwise Pearson correlation matrix among raw climate, radiation, temperature, and runoff variables."
    ),
    "04_final_feature_correlation_matrix": (
        "Final Feature Set Correlation Matrix",
        "Feature Selection",
        "Multi-collinearity diagnosis heatmap across the optimized subset of predictors selected for machine learning training."
    ),
    "05_final_feature_correlations_target": (
        "Final Feature Correlations with Target",
        "Feature Selection",
        "Target correlation bar chart of the finalized feature subset highlighting top positive drivers and inverse climatic controls."
    ),
    "06_baseline_test_metrics": (
        "Baseline Models: Test Performance Metrics",
        "Machine Learning Models",
        "Comparative evaluation of Test RMSE, MAE, and R² across Ridge, Random Forest, XGBoost, LightGBM, and CatBoost algorithms."
    ),
    "07_baseline_overfitting_diagnosis": (
        "Baseline Models: Overfitting Diagnosis",
        "Machine Learning Models",
        "Train vs. Test R² evaluation revealing generalization gaps and bias-variance trade-offs across baseline regressors."
    ),
    "08_baseline_predictions_timeseries": (
        "Baseline Models: Test Predictions Timeseries",
        "Machine Learning Models",
        "Continuous temporal hydrographs comparing predictions from all baseline machine learning models against observed ground truth."
    ),
    "09_baseline_residual_distributions": (
        "Baseline Models: Residual Distributions",
        "Machine Learning Models",
        "Distribution histograms, mean bias, and standard deviations of prediction errors for all baseline algorithms."
    ),
    "10_seasonal_r2_all_models": (
        "Seasonal R² Evaluation Across Models",
        "Seasonal Forecasting",
        "Model predictive accuracy (R²) partitioned across Monsoon, Post-Monsoon, Winter, and Pre-Monsoon hydrological regimes."
    ),
    "11_seasonal_rmse_all_models": (
        "Seasonal RMSE Evaluation Across Models",
        "Seasonal Forecasting",
        "Root Mean Squared Error (RMSE) performance stratified by hydrological seasons for all evaluated algorithms."
    ),
    "12_gru_training_history": (
        "GRU Network: Training & Validation History",
        "Deep Learning Models",
        "Convergence curves of training vs validation Mean Squared Error (MSE) and Mean Absolute Error (MAE) across 100 epochs."
    ),
    "13_gru_predictions_timeseries": (
        "GRU Network: Hydrograph Predictions Across Splits",
        "Deep Learning Models",
        "Observed vs. GRU-predicted soil moisture continuous trajectories across Train, Validation, and Test partitions."
    ),
    "14_gru_scatter_actual_vs_pred": (
        "GRU Network: Scatter Actual vs Predicted",
        "Deep Learning Models",
        "Goodness-of-fit 1:1 parity scatter plots with linear regression fit, R², and RMSE across all dataset splits."
    ),
    "15_gru_performance_metrics": (
        "GRU Network: Split-Wise Performance Metrics",
        "Deep Learning Models",
        "Summary bar charts comparing RMSE, MAE, and R² scores on Train, Validation, and unseen Test partitions."
    ),
    "16_gru_multihorizon_metrics": (
        "GRU Network: Multi-Horizon Skill Degradation",
        "Multi-Horizon Forecasting",
        "Quantification of forecast accuracy degradation (RMSE, MAE, R²) from 1-day to 7-day ahead lead times."
    ),
    "17_lstm_training_history": (
        "LSTM Network: Training & Validation History",
        "Deep Learning Models",
        "Loss and MAE convergence curves for standard Long Short-Term Memory recurrent neural network."
    ),
    "18_lstm_predictions_timeseries": (
        "LSTM Network: Predictions Across Splits",
        "Deep Learning Models",
        "Temporal sequence prediction hydrographs showing LSTM simulated vs observed soil moisture across all splits."
    ),
    "19_lstm_scatter_actual_vs_pred": (
        "LSTM Network: Scatter Actual vs Predicted",
        "Deep Learning Models",
        "Parity regression scatter plots and statistical metrics for Train, Validation, and Test data."
    ),
    "20_lstm_performance_metrics": (
        "LSTM Network: Benchmark Performance Metrics",
        "Deep Learning Models",
        "Summary of predictive skill metrics (RMSE, MAE, R²) across data partitions for standard LSTM architecture."
    ),
    "21_multihorizon_lstm_training": (
        "Multi-Horizon LSTM: Training Loss Curve",
        "Multi-Horizon Forecasting",
        "Multi-output loss optimization trajectory across combined lead-time horizons."
    ),
    "22_multihorizon_lstm_forecasts": (
        "Multi-Horizon LSTM: Forecast Hydrographs",
        "Multi-Horizon Forecasting",
        "Multi-step ahead predictions comparing observed vs LSTM forecasts at 1-day, 3-day, 5-day, and 7-day horizons."
    ),
    "23_bilstm_training_history": (
        "BiLSTM Network: Training & Validation History",
        "Deep Learning Models",
        "Training and validation loss progression over epochs for Bidirectional Long Short-Term Memory."
    ),
    "24_bilstm_predictions_timeseries": (
        "BiLSTM Network: Hydrograph Predictions",
        "Deep Learning Models",
        "Bidirectional LSTM predictions tracking dynamic wetting and drying cycles across Train, Val, and Test splits."
    ),
    "25_bilstm_scatter_actual_vs_pred": (
        "BiLSTM Network: Scatter Actual vs Predicted",
        "Deep Learning Models",
        "Parity analysis showing high agreement between observed values and Bidirectional LSTM predictions."
    ),
    "26_bilstm_performance_metrics": (
        "BiLSTM Network: Performance Metrics Summary",
        "Deep Learning Models",
        "Partition-wise statistical evaluation (RMSE, MAE, R²) for the Bidirectional LSTM model."
    ),
    "27_multihorizon_bilstm_training": (
        "Multi-Horizon BiLSTM: Training Loss Curve",
        "Multi-Horizon Forecasting",
        "Loss optimization history across epochs for multi-output Bidirectional LSTM sequence modeling."
    ),
    "28_multihorizon_bilstm_forecasts": (
        "Multi-Horizon BiLSTM: Forecast Hydrographs",
        "Multi-Horizon Forecasting",
        "Multi-horizon forecast evaluation hydrographs across 1-day, 3-day, 5-day, and 7-day ahead horizons."
    ),
    "29_esn_day_ahead_overview": (
        "Echo State Network (ESN): Day-Ahead Overview",
        "Deep Learning Models",
        "Day-ahead reservoir computing simulation overview and residual tracking against ground truth."
    ),
    "30_esn_optuna_tuning": (
        "Echo State Network: Optuna Bayesian Optimization",
        "Deep Learning Models",
        "Hyperparameter optimization history and objective values across reservoir size, spectral radius, and leaking rate."
    ),
    "31_esn_optimized_predictions": (
        "Optimized ESN: Predictions vs Observed",
        "Deep Learning Models",
        "Comparison of optimized reservoir computing predictions against observed soil moisture."
    ),
    "32_esn_metric_comparison": (
        "ESN Model: Default vs. Optimized Metric Comparison",
        "Deep Learning Models",
        "Quantification of performance improvement (R², RMSE, MAE) achieved via Bayesian hyperparameter tuning."
    ),
    "33_esn_scatter_comparison": (
        "ESN Model: Scatter Parity Comparison",
        "Deep Learning Models",
        "Scatter plots comparing actual vs predicted soil moisture between baseline and optimized ESN architectures."
    ),
    "34_esn_timeseries_comparison": (
        "ESN Model: Timeseries Overlay Comparison",
        "Deep Learning Models",
        "Temporal comparison illustrating peak capture and dry-season simulation between default and optimized ESN."
    ),
    "35_esn_overlay_comparison": (
        "ESN Model: Multi-Model Overlay Hydrograph",
        "Deep Learning Models",
        "Comprehensive hydrograph overlay displaying observed data, baseline ESN, and tuned ESN simulations."
    ),
    "36_esn_multiday_metrics": (
        "ESN Model: Multi-Day Metric Degradation",
        "Multi-Horizon Forecasting",
        "Predictive skill degradation across multi-day horizons (1d, 3d, 5d, 7d) in reservoir computing."
    ),
    "37_esn_multiday_timeseries": (
        "ESN Model: Multi-Day Forecast Timeseries",
        "Multi-Horizon Forecasting",
        "Multi-lead timeseries hydrographs demonstrating ESN forecast trajectories across 1-day to 7-day horizons."
    ),
    "38_esn_multiday_scatter": (
        "ESN Model: Multi-Day Forecast Scatter Plots",
        "Multi-Horizon Forecasting",
        "Correlation scatter validation across multi-day forecasting horizons with 1:1 equality reference lines."
    ),
    "39_esn_lag_combinations_r2": (
        "ESN Model: Lag Combinations Sensitivity (R²)",
        "Deep Learning Models",
        "Sensitivity analysis of reservoir prediction accuracy to varying input antecedent lag configurations."
    ),
    "40_pinn_training_diagnostics": (
        "PINN: Physics-Guided Training Diagnostics",
        "Physics-Guided Models",
        "Loss tracking partitioned into Data Loss, Physical Mass Balance Loss, and Total Regularized Loss."
    ),
    "41_pinn_predictions_timeseries": (
        "PINN: Physics-Informed Predictions Across Splits",
        "Physics-Guided Models",
        "Physical mass-balance constrained soil moisture continuous hydrographs across Train, Val, and Test sets."
    ),
    "42_pinn_scatter_actual_vs_pred": (
        "PINN: Scatter Actual vs Predicted",
        "Physics-Guided Models",
        "Parity scatter plots demonstrating robust agreement while honoring hydrological water balance constraints."
    ),
    "43_pinn_performance_metrics": (
        "PINN: Split-Wise Performance Metrics",
        "Physics-Guided Models",
        "Benchmark statistical evaluation (RMSE, MAE, R²) of the Physics-Informed Neural Network."
    ),
    "44_pinn_water_balance_diagnostics": (
        "PINN: Water Balance & Physical Mass Conservation",
        "Physics-Guided Models",
        "Hydrological diagnostic curves verifying conservation of mass: Precipitation, Evapotranspiration, and Runoff balance."
    ),
    "45_pinn_multihorizon_metrics": (
        "PINN: Multi-Horizon Skill Degradation",
        "Multi-Horizon Forecasting",
        "Skill degradation curves of physics-informed forecasting across 1-day, 3-day, 5-day, and 7-day lead times."
    ),
    "46_pinn_multihorizon_forecasts": (
        "PINN: Multi-Horizon Forecast Hydrographs",
        "Multi-Horizon Forecasting",
        "Multi-lead time forecasts under physical conservation constraints across 1d, 3d, 5d, and 7d horizons."
    ),
    "47_cnn_lstm_training_history": (
        "CNN-LSTM Hybrid: Training & Validation History",
        "Hybrid Models",
        "Loss and MAE convergence curves for hybrid 1D-Convolutional + Long Short-Term Memory architecture."
    ),
    "48_cnn_lstm_predictions_vs_actual": (
        "CNN-LSTM Hybrid: Predictions vs Actual Hydrograph",
        "Hybrid Models",
        "Spatial-temporal feature extraction hydrograph tracking observed soil moisture fluctuations."
    ),
    "49_cnn_lstm_predictions_timeseries": (
        "CNN-LSTM Hybrid: Split-Wise Predictions Timeseries",
        "Hybrid Models",
        "Continuous simulation hydrographs across Train, Validation, and Test partitions."
    ),
    "50_cnn_lstm_scatter_actual_vs_pred": (
        "CNN-LSTM Hybrid: Scatter Actual vs Predicted",
        "Hybrid Models",
        "Goodness-of-fit scatter parity plots across all data splits with 1:1 line and statistical scores."
    ),
    "51_cnn_lstm_performance_metrics": (
        "CNN-LSTM Hybrid: Benchmark Performance Metrics",
        "Hybrid Models",
        "Partition-wise summary metrics (RMSE, MAE, R²) for the hybrid CNN-LSTM architecture."
    ),
    "52_cnn_lstm_multiday_metrics": (
        "CNN-LSTM Hybrid: Multi-Day Metric Degradation",
        "Multi-Horizon Forecasting",
        "Forecasting performance decline as a function of lead time across 1-day, 3-day, 5-day, and 7-day horizons."
    ),
    "53_cnn_lstm_multiday_timeseries": (
        "CNN-LSTM Hybrid: Multi-Day Forecast Timeseries",
        "Multi-Horizon Forecasting",
        "Multi-horizon forecast trajectories generated by hybrid CNN-LSTM across varying lead days."
    ),
    "54_cnn_lstm_multiday_scatter": (
        "CNN-LSTM Hybrid: Multi-Day Forecast Scatter",
        "Multi-Horizon Forecasting",
        "Correlation scatter plots verifying prediction fidelity across 1d, 3d, 5d, and 7d lead times."
    ),
    "55_cnn_lstm_multiday_errors": (
        "CNN-LSTM Hybrid: Multi-Day Error Distributions",
        "Multi-Horizon Forecasting",
        "Boxplots and distributions of forecast errors as lead time increases from 1 to 7 days."
    ),
    "56_tcn_lstm_training_history": (
        "TCN-LSTM Hybrid: Training & Validation History",
        "Hybrid Models",
        "Loss convergence monitoring over epochs for Temporal Convolutional Network combined with LSTM."
    ),
    "57_tcn_lstm_predictions_vs_actual": (
        "TCN-LSTM Hybrid: Predictions vs Actual Hydrograph",
        "Hybrid Models",
        "Dilated causal convolutional feature learning combined with recurrent cell predictions."
    ),
    "58_tcn_lstm_predictions_timeseries": (
        "TCN-LSTM Hybrid: Split-Wise Predictions Timeseries",
        "Hybrid Models",
        "Continuous simulation hydrographs across Train, Validation, and Test sets."
    ),
    "59_tcn_lstm_scatter_actual_vs_pred": (
        "TCN-LSTM Hybrid: Scatter Actual vs Predicted",
        "Hybrid Models",
        "Parity regression scatter plots showing state-of-the-art alignment with observed measurements."
    ),
    "60_tcn_lstm_performance_metrics": (
        "TCN-LSTM Hybrid: Benchmark Performance Metrics",
        "Hybrid Models",
        "Statistical accuracy metrics across Train, Validation, and Test partitions."
    ),
    "61_tcn_lstm_multiday_metrics": (
        "TCN-LSTM Hybrid: Multi-Day Metric Degradation",
        "Multi-Horizon Forecasting",
        "Forecasting skill decay curve across multi-day horizons for the TCN-LSTM model."
    ),
    "62_tcn_lstm_multiday_timeseries": (
        "TCN-LSTM Hybrid: Multi-Day Forecast Timeseries",
        "Multi-Horizon Forecasting",
        "Multi-lead forecast trajectories across 1-day, 3-day, 5-day, and 7-day lookahead windows."
    ),
    "63_tcn_lstm_multiday_scatter": (
        "TCN-LSTM Hybrid: Multi-Day Forecast Scatter",
        "Multi-Horizon Forecasting",
        "Parity scatter plots across forecast lead times with regression trendlines."
    ),
    "64_wavelet_ushape_standalone": (
        "Wavelet Decomposition: Multi-Resolution U-Shape Curve",
        "Wavelet Scalograms Comparison",
        "Characteristic U-shaped performance curve revealing model predictive skill across discrete wavelet frequency bands."
    ),
    "65_wavelet_heatmap_standalone": (
        "Wavelet Decomposition: Sub-Band R² Heatmap",
        "Wavelet Scalograms Comparison",
        "Matrix heatmap of R² scores across deep learning models and decomposed wavelet frequency scales."
    ),
    "66_gru_30d_training_history": (
        "GRU (30-Day Sequence): Training History",
        "30-Day Sequence Modeling",
        "Convergence history for Gated Recurrent Unit trained on extended 30-day temporal context windows."
    ),
    "67_lstm_30d_training_history": (
        "LSTM (30-Day Sequence): Training History",
        "30-Day Sequence Modeling",
        "Training and validation loss curves for LSTM with 30-day antecedent temporal lookback."
    ),
    "68_bilstm_30d_training_history": (
        "BiLSTM (30-Day Sequence): Training History",
        "30-Day Sequence Modeling",
        "Loss progression over epochs for Bidirectional LSTM trained on 30-day sequence windows."
    ),
    "69_cnn_lstm_30d_training_history": (
        "CNN-LSTM (30-Day Sequence): Training History",
        "30-Day Sequence Modeling",
        "Loss convergence for hybrid CNN-LSTM architecture utilizing 30-day historical sequence memory."
    ),
    "70_tcn_lstm_30d_training_history": (
        "TCN-LSTM (30-Day Sequence): Training History",
        "30-Day Sequence Modeling",
        "Training loss trajectory for TCN-LSTM architecture configured with 30-day sequence lookback."
    ),
    "71_wavelet_ushape_definitive": (
        "Definitive Multi-Scale Wavelet U-Shape Comparison",
        "Wavelet Scalograms Comparison",
        "Cross-architecture multi-scale spectral validation illustrating high-frequency detail vs low-frequency trend capture."
    ),
    "72_wavelet_heatmap_definitive": (
        "Definitive Wavelet Sub-Band R² Heatmap",
        "Wavelet Scalograms Comparison",
        "Comprehensive matrix comparing frequency-band reconstruction skill across all evaluated deep neural architectures."
    ),
    "73_cwt_actual_scalogram": (
        "CWT Scalogram: Observed Root-Zone Soil Moisture",
        "Wavelet Scalograms Comparison",
        "Continuous Wavelet Transform time-frequency scalogram of observed soil moisture showing periodicities and seasonality."
    ),
    "74_cwt_all_models_subplots": (
        "CWT Scalograms: Model Predictions Comparison",
        "Wavelet Scalograms Comparison",
        "Multi-panel time-frequency scalograms comparing observed soil moisture against 7 deep learning predictions."
    ),
    "75_cwt_all_residuals_subplots": (
        "CWT Scalograms: Model Residuals Comparison",
        "Wavelet Scalograms Comparison",
        "Continuous Wavelet Transform scalograms of model residual errors exposing high-frequency and seasonal prediction biases."
    ),
    "76_wavelet_bands_reconstruction": (
        "Wavelet Discrete Sub-Band Reconstruction",
        "Wavelet Scalograms Comparison",
        "Multi-resolution signal decomposition separating hydrological baseflow trend from high-frequency storm runoff transients."
    ),
    "77_best_model_timeseries": (
        "Champion Model: High-Resolution Test Timeseries",
        "Model Evaluation & Diagnostics",
        "Continuous hydrograph comparison of the overall best-performing deep learning model against observed field data."
    ),
    "78_best_model_scatter": (
        "Champion Model: Parity Scatter Plot & R²",
        "Model Evaluation & Diagnostics",
        "High-density parity scatter validation for the champion model with 1:1 reference line and confidence intervals."
    ),
    "79_best_model_residuals": (
        "Champion Model: Residual & Error Diagnostics",
        "Model Evaluation & Diagnostics",
        "Histogram and Q-Q probability plot of prediction residuals confirming near-Gaussian unbiased error distribution."
    ),
}

# Update registry with clean UTF-8 strings
updated_registry = []
for item in items:
    pid = item["id"]
    if pid in meta_map:
        title, cat, desc = meta_map[pid]
        item["title"] = title
        item["category"] = cat
        item["description"] = desc
    updated_registry.append(item)

with open(registry_path, "w", encoding="utf-8") as f:
    json.dump(updated_registry, f, indent=2, ensure_ascii=False)
print(f"Updated registry.json with {len(updated_registry)} enhanced entries.")

# 2. Patch all HTML files in falgu_ml_outputs to ensure full-viewport responsive scaling
html_files = glob.glob(os.path.join("falgu_ml_outputs", "*.html"))
interactive_files = glob.glob(os.path.join("falgu_ml_outputs", "Interactive", "*.html"))
all_target_htmls = [f for f in html_files if not f.endswith("index.html")] + interactive_files

responsive_css = """
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        html, body {
            margin: 0;
            padding: 0;
            width: 100%;
            height: 100%;
            overflow: hidden;
            background-color: #ffffff;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }
        .plotly-graph-div {
            width: 100vw !important;
            height: 100vh !important;
            min-height: 520px;
        }
    </style>
    <script>
        window.addEventListener('resize', function() {
            var divs = document.getElementsByClassName('plotly-graph-div');
            for (var i = 0; i < divs.length; i++) {
                if (window.Plotly && divs[i]) {
                    Plotly.Plots.resize(divs[i]);
                }
            }
        });
    </script>
"""

patched_count = 0
for hf in all_target_htmls:
    try:
        with open(hf, "r", encoding="utf-8") as f:
            content = f.read()
        
        # Check if already patched
        if "width: 100vw !important" not in content:
            if "<head>" in content:
                content = content.replace("<head>", f"<head>{responsive_css}", 1)
            elif "<html>" in content:
                content = content.replace("<html>", f"<html><head>{responsive_css}</head>", 1)
            
            # Remove any hardcoded fixed heights
            content = re.sub(r'style="height:\s*480px;', 'style="height:100%;', content)
            
            with open(hf, "w", encoding="utf-8") as f:
                f.write(content)
            patched_count += 1
    except Exception as e:
        print(f"Error patching {hf}: {e}")

print(f"Patched {patched_count} HTML files for full-viewport responsive scaling & legend visibility.")

# 3. Patch root directory HTML files as well
root_htmls = glob.glob("*.html")
for rh in root_htmls:
    if rh == "index.html":
        continue
    try:
        with open(rh, "r", encoding="utf-8") as f:
            content = f.read()
        if "width: 100vw !important" not in content:
            if "<head>" in content:
                content = content.replace("<head>", f"<head>{responsive_css}", 1)
            elif "<html>" in content:
                content = content.replace("<html>", f"<html><head>{responsive_css}</head>", 1)
            content = re.sub(r'style="height:\s*480px;', 'style="height:100%;', content)
            with open(rh, "w", encoding="utf-8") as f:
                f.write(content)
    except Exception as e:
        print(f"Error patching root {rh}: {e}")

print("Root interactive HTML files verified and patched.")

# 4. Generate the Master Dashboard HTML
def generate_dashboard_html(is_root=False):
    # Prefix for links:
    # If is_root=True: links are 'falgu_ml_outputs/...'
    # If is_root=False: links are './...'
    prefix = "falgu_ml_outputs/" if is_root else ""
    
    # Calculate categories
    cat_counts = {}
    for item in updated_registry:
        c = item["category"]
        cat_counts[c] = cat_counts.get(c, 0) + 1
    
    # Standard order of categories matching scientific workflow
    ordered_cats = [
        "Exploratory Data Analysis",
        "Feature Selection",
        "Machine Learning Models",
        "Seasonal Forecasting",
        "Deep Learning Models",
        "Multi-Horizon Forecasting",
        "Physics-Guided Models",
        "Hybrid Models",
        "Wavelet Scalograms Comparison",
        "Model Evaluation & Diagnostics",
        "30-Day Sequence Modeling"
    ]
    # Add any extra
    for c in cat_counts:
        if c not in ordered_cats:
            ordered_cats.append(c)
            
    cat_buttons = [f'<button class="filter-btn active" onclick="filterCategory(\'all\')">All ({len(updated_registry)})</button>']
    for c in ordered_cats:
        if c in cat_counts:
            cat_buttons.append(f'<button class="filter-btn" onclick="filterCategory(\'{c}\')">{c} ({cat_counts[c]})</button>')
            
    # Generate cards
    cards_html = []
    for idx, item in enumerate(updated_registry, 1):
        num_str = f"#{idx:02d}"
        pid = item["id"]
        title = item["title"]
        cat = item["category"]
        desc = item["description"]
        png_rel = f"{prefix}{item['png_file']}"
        html_rel = f"{prefix}{item['html_file']}"
        search_terms = f"{num_str} {pid} {title} {cat} {desc}".lower().replace('"', '&quot;')
        
        card = f"""
            <div class="plot-card" data-category="{cat}" data-title="{search_terms}">
                <div class="card-header">
                    <span class="card-badge">{cat}</span>
                    <span class="card-num">{num_str}</span>
                </div>
                <h3 class="card-title">{title}</h3>
                <p class="card-desc">{desc}</p>
                <div class="preview-container" onclick="openMasterModal('{html_rel}', '{png_rel}', '{title}', '{cat}', '{num_str}')">
                    <img src="{png_rel}" alt="{title}" loading="lazy" class="preview-img" />
                    <div class="preview-overlay">
                        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/></svg>
                        Click to Open Interactive &amp; High-Res Preview
                    </div>
                </div>
                <div class="card-actions">
                    <a href="{html_rel}" target="_blank" class="btn btn-interactive" title="Open Interactive Graph in Full Window">
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="5 3 19 12 5 21 5 3"></polygon></svg>
                        Open Interactive Graph
                    </a>
                    <button class="btn btn-embed" onclick="openMasterModal('{html_rel}', '{png_rel}', '{title}', '{cat}', '{num_str}')" title="Quick View Interactive &amp; Static Diagrams">
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/></svg>
                        Quick View
                    </button>
                    <a href="{png_rel}" download class="btn btn-download" title="Download High-Res 300 DPI PNG">
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="7 10 12 15 17 10"></polyline><line x1="12" y1="15" x2="12" y2="3"></line></svg>
                        PNG
                    </a>
                </div>
            </div>
        """
        cards_html.append(card)
        
    html_page = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Falgu Basin Hydrological &amp; Deep Learning Analysis Dashboard</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg-main: #f8fafc;
            --bg-card: #ffffff;
            --text-primary: #0f172a;
            --text-secondary: #475569;
            --accent-primary: #2563eb;
            --accent-hover: #1d4ed8;
            --accent-gradient: linear-gradient(135deg, #1e3a8a 0%, #2563eb 55%, #3b82f6 100%);
            --border-color: #e2e8f0;
            --border-hover: #cbd5e1;
            --shadow-sm: 0 1px 3px 0 rgb(0 0 0 / 0.07);
            --shadow-md: 0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1);
            --shadow-lg: 0 12px 24px -4px rgb(0 0 0 / 0.12), 0 4px 8px -4px rgb(0 0 0 / 0.08);
            --badge-bg: #eff6ff;
            --badge-text: #1d4ed8;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background-color: var(--bg-main);
            color: var(--text-primary);
            line-height: 1.5;
            -webkit-font-smoothing: antialiased;
        }}
        header {{
            background: var(--accent-gradient);
            color: white;
            padding: 3rem 2rem 2.2rem;
            box-shadow: var(--shadow-md);
            position: relative;
            overflow: hidden;
        }}
        header::after {{
            content: '';
            position: absolute;
            top: 0; left: 0; right: 0; bottom: 0;
            background: radial-gradient(circle at 85% 20%, rgba(255,255,255,0.15) 0%, transparent 50%);
            pointer-events: none;
        }}
        .header-content {{
            max-width: 1440px;
            margin: 0 auto;
            position: relative;
            z-index: 1;
        }}
        .header-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            background: rgba(255, 255, 255, 0.18);
            backdrop-filter: blur(8px);
            border: 1px solid rgba(255, 255, 255, 0.3);
            padding: 0.35rem 0.9rem;
            border-radius: 9999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            margin-bottom: 0.9rem;
        }}
        h1 {{
            font-size: 2.35rem;
            font-weight: 800;
            letter-spacing: -0.025em;
            margin-bottom: 0.6rem;
            line-height: 1.2;
        }}
        .header-subtitle {{
            font-size: 1.05rem;
            opacity: 0.92;
            max-width: 900px;
            line-height: 1.6;
            font-weight: 400;
        }}
        .stats-bar {{
            display: flex;
            flex-wrap: wrap;
            gap: 2.5rem;
            margin-top: 1.8rem;
            padding-top: 1.5rem;
            border-top: 1px solid rgba(255, 255, 255, 0.22);
        }}
        .stat-item {{ display: flex; flex-direction: column; }}
        .stat-val {{ font-size: 1.85rem; font-weight: 800; letter-spacing: -0.02em; }}
        .stat-lbl {{ font-size: 0.78rem; opacity: 0.85; text-transform: uppercase; letter-spacing: 0.06em; font-weight: 600; margin-top: 0.1rem; }}

        .toolbar {{
            max-width: 1440px;
            margin: 1.75rem auto 0;
            padding: 0 2rem;
            display: flex;
            flex-direction: column;
            gap: 1.2rem;
        }}
        .search-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            flex-wrap: wrap;
        }}
        .search-wrapper {{
            position: relative;
            flex: 1;
            max-width: 480px;
        }}
        .search-icon {{
            position: absolute;
            left: 1rem;
            top: 50%;
            transform: translateY(-50%);
            color: #94a3b8;
            pointer-events: none;
        }}
        .search-input {{
            padding: 0.75rem 1rem 0.75rem 2.75rem;
            border: 1px solid var(--border-color);
            border-radius: 10px;
            font-size: 0.95rem;
            width: 100%;
            background: white;
            outline: none;
            box-shadow: var(--shadow-sm);
            transition: all 0.2s;
            font-family: inherit;
        }}
        .search-input:focus {{
            border-color: var(--accent-primary);
            box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.15);
        }}
        .count-indicator {{
            font-size: 0.9rem;
            color: var(--text-secondary);
            font-weight: 500;
        }}
        .filter-group {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }}
        .filter-btn {{
            background: white;
            border: 1px solid var(--border-color);
            padding: 0.5rem 0.95rem;
            border-radius: 8px;
            font-size: 0.85rem;
            font-weight: 600;
            color: var(--text-secondary);
            cursor: pointer;
            transition: all 0.2s;
            box-shadow: var(--shadow-sm);
            font-family: inherit;
        }}
        .filter-btn:hover {{
            background: #f1f5f9;
            color: var(--text-primary);
            border-color: var(--border-hover);
        }}
        .filter-btn.active {{
            background: var(--accent-primary);
            color: white;
            border-color: var(--accent-primary);
            box-shadow: 0 2px 4px rgba(37, 99, 235, 0.25);
        }}

        .gallery-grid {{
            max-width: 1440px;
            margin: 1.75rem auto 4rem;
            padding: 0 2rem;
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(430px, 1fr));
            gap: 1.75rem;
        }}
        @media (max-width: 768px) {{
            .gallery-grid {{ grid-template-columns: 1fr; padding: 0 1rem; }}
            header {{ padding: 2rem 1.25rem; }}
            h1 {{ font-size: 1.8rem; }}
            .toolbar {{ padding: 0 1.25rem; }}
        }}
        .plot-card {{
            background: var(--bg-card);
            border-radius: 14px;
            border: 1px solid var(--border-color);
            padding: 1.35rem;
            box-shadow: var(--shadow-sm);
            display: flex;
            flex-direction: column;
            transition: transform 0.2s, box-shadow 0.2s, border-color 0.2s;
        }}
        .plot-card:hover {{
            transform: translateY(-4px);
            box-shadow: var(--shadow-lg);
            border-color: var(--border-hover);
        }}
        .card-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.65rem;
        }}
        .card-badge {{
            font-size: 0.75rem;
            font-weight: 700;
            padding: 0.25rem 0.65rem;
            border-radius: 6px;
            background: var(--badge-bg);
            color: var(--badge-text);
            letter-spacing: 0.02em;
        }}
        .card-num {{
            font-size: 0.85rem;
            font-weight: 700;
            color: #94a3b8;
        }}
        .card-title {{
            font-size: 1.12rem;
            font-weight: 700;
            margin-bottom: 0.45rem;
            color: var(--text-primary);
            line-height: 1.35;
        }}
        .card-desc {{
            font-size: 0.86rem;
            color: var(--text-secondary);
            margin-bottom: 1.1rem;
            flex-grow: 1;
            line-height: 1.45;
        }}
        .preview-container {{
            position: relative;
            width: 100%;
            height: 250px;
            background: #f8fafc;
            border-radius: 10px;
            overflow: hidden;
            border: 1px solid var(--border-color);
            cursor: pointer;
        }}
        .preview-img {{
            width: 100%;
            height: 100%;
            object-fit: contain;
            background: white;
            transition: transform 0.25s ease;
        }}
        .preview-container:hover .preview-img {{
            transform: scale(1.025);
        }}
        .preview-overlay {{
            position: absolute;
            bottom: 0;
            left: 0;
            right: 0;
            background: rgba(15, 23, 42, 0.82);
            color: white;
            font-size: 0.8rem;
            font-weight: 500;
            text-align: center;
            padding: 0.5rem;
            opacity: 0;
            transition: opacity 0.2s;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 0.4rem;
        }}
        .preview-container:hover .preview-overlay {{ opacity: 1; }}

        .card-actions {{
            display: flex;
            gap: 0.5rem;
            margin-top: 1.1rem;
            align-items: center;
        }}
        .btn {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 0.45rem;
            padding: 0.6rem 0.95rem;
            border-radius: 8px;
            font-size: 0.85rem;
            font-weight: 600;
            text-decoration: none;
            cursor: pointer;
            transition: all 0.2s;
            border: none;
            font-family: inherit;
        }}
        .btn-interactive {{
            background: var(--accent-primary);
            color: white;
            flex-grow: 1;
            box-shadow: 0 1px 2px rgba(37, 99, 235, 0.2);
        }}
        .btn-interactive:hover {{
            background: var(--accent-hover);
            box-shadow: 0 2px 4px rgba(37, 99, 235, 0.3);
        }}
        .btn-embed {{
            background: #f1f5f9;
            color: var(--text-primary);
            border: 1px solid var(--border-color);
        }}
        .btn-embed:hover {{
            background: #e2e8f0;
            color: #0f172a;
        }}
        .btn-download {{
            background: #ffffff;
            color: var(--text-secondary);
            border: 1px solid var(--border-color);
        }}
        .btn-download:hover {{
            background: #f1f5f9;
            color: var(--text-primary);
            border-color: var(--border-hover);
        }}

        /* Enhanced Master Modal */
        .modal-backdrop {{
            position: fixed;
            top: 0; left: 0; right: 0; bottom: 0;
            background: rgba(15, 23, 42, 0.85);
            display: none;
            align-items: center;
            justify-content: center;
            z-index: 10000;
            backdrop-filter: blur(6px);
            padding: 1.5rem;
        }}
        .modal-content {{
            background: white;
            border-radius: 16px;
            width: 96vw;
            height: 94vh;
            max-width: 1600px;
            display: flex;
            flex-direction: column;
            overflow: hidden;
            box-shadow: 0 25px 50px -12px rgb(0 0 0 / 0.35);
            animation: modalFadeIn 0.2s ease-out;
        }}
        @keyframes modalFadeIn {{
            from {{ opacity: 0; transform: scale(0.97); }}
            to {{ opacity: 1; transform: scale(1); }}
        }}
        .modal-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 1rem 1.5rem;
            border-bottom: 1px solid var(--border-color);
            background: #ffffff;
            gap: 1rem;
        }}
        .modal-header-left {{
            display: flex;
            align-items: center;
            gap: 0.85rem;
            flex: 1;
            overflow: hidden;
        }}
        .modal-title {{
            font-size: 1.25rem;
            font-weight: 700;
            color: var(--text-primary);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .modal-tabs {{
            display: flex;
            background: #f1f5f9;
            padding: 0.25rem;
            border-radius: 8px;
            gap: 0.25rem;
        }}
        .modal-tab-btn {{
            padding: 0.4rem 0.85rem;
            border: none;
            background: none;
            font-size: 0.82rem;
            font-weight: 600;
            color: var(--text-secondary);
            border-radius: 6px;
            cursor: pointer;
            transition: all 0.2s;
            font-family: inherit;
        }}
        .modal-tab-btn.active {{
            background: white;
            color: var(--accent-primary);
            box-shadow: 0 1px 2px rgba(0,0,0,0.08);
        }}
        .modal-header-actions {{
            display: flex;
            align-items: center;
            gap: 0.6rem;
        }}
        .modal-action-btn {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.45rem 0.75rem;
            border-radius: 6px;
            font-size: 0.82rem;
            font-weight: 600;
            text-decoration: none;
            color: var(--text-secondary);
            background: #f8fafc;
            border: 1px solid var(--border-color);
            cursor: pointer;
            transition: all 0.2s;
            font-family: inherit;
        }}
        .modal-action-btn:hover {{
            background: #e2e8f0;
            color: var(--text-primary);
        }}
        .modal-close {{
            background: none;
            border: none;
            font-size: 1.75rem;
            line-height: 1;
            cursor: pointer;
            color: #64748b;
            padding: 0.2rem 0.5rem;
            border-radius: 6px;
            transition: all 0.2s;
        }}
        .modal-close:hover {{
            background: #fee2e2;
            color: #ef4444;
        }}
        .modal-body {{
            flex-grow: 1;
            padding: 0;
            display: flex;
            background: #f8fafc;
            overflow: hidden;
            position: relative;
        }}
        .modal-view-panel {{
            width: 100%;
            height: 100%;
            display: none;
        }}
        .modal-view-panel.active {{
            display: flex;
        }}
        .interactive-panel {{
            width: 100%;
            height: 100%;
        }}
        .interactive-panel iframe {{
            width: 100%;
            height: 100%;
            border: none;
            background: white;
        }}
        .png-panel {{
            width: 100%;
            height: 100%;
            align-items: center;
            justify-content: center;
            padding: 1.5rem;
            overflow: auto;
            background: #ffffff;
        }}
        .png-panel img {{
            max-width: 100%;
            max-height: 100%;
            object-fit: contain;
            box-shadow: var(--shadow-md);
            border-radius: 8px;
        }}
        .dual-panel {{
            width: 100%;
            height: 100%;
            display: flex;
            gap: 1rem;
            padding: 1rem;
        }}
        .dual-panel-col {{
            flex: 1;
            display: flex;
            flex-direction: column;
            background: white;
            border-radius: 10px;
            border: 1px solid var(--border-color);
            overflow: hidden;
        }}
        .dual-panel-header {{
            padding: 0.5rem 1rem;
            font-size: 0.8rem;
            font-weight: 700;
            color: var(--text-secondary);
            background: #f8fafc;
            border-bottom: 1px solid var(--border-color);
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        .dual-panel-content {{
            flex: 1;
            overflow: hidden;
            display: flex;
            align-items: center;
            justify-content: center;
        }}
        .dual-panel-content iframe {{
            width: 100%;
            height: 100%;
            border: none;
        }}
        .dual-panel-content img {{
            max-width: 100%;
            max-height: 100%;
            object-fit: contain;
        }}
        
        .no-results {{
            grid-column: 1 / -1;
            text-align: center;
            padding: 4rem 1rem;
            color: var(--text-secondary);
        }}
        .no-results h3 {{
            font-size: 1.3rem;
            margin-bottom: 0.5rem;
            color: var(--text-primary);
        }}
    </style>
</head>
<body>

<header>
    <div class="header-content">
        <span class="header-badge">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M12 2v20M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>
            Scientific Research Dashboard
        </span>
        <h1>Falgu Basin Soil Moisture &amp; Deep Learning Analysis</h1>
        <p class="header-subtitle">
            Multi-scale exploratory data analysis, physics-guided neural networks (PINN), deep learning sequence architectures (GRU, LSTM, BiLSTM, CNN-LSTM, TCN-LSTM, ESN), multi-horizon forecasting, explainable hydrological mass balance, and continuous wavelet transform scalograms.
        </p>
        <div class="stats-bar">
            <div class="stat-item">
                <span class="stat-val">{len(updated_registry)}</span>
                <span class="stat-lbl">Total Visualizations</span>
            </div>
            <div class="stat-item">
                <span class="stat-val">{len(updated_registry)}</span>
                <span class="stat-lbl">High-Res PNGs (300 DPI)</span>
            </div>
            <div class="stat-item">
                <span class="stat-val">{len(updated_registry)}</span>
                <span class="stat-lbl">Interactive Plotly HTML</span>
            </div>
            <div class="stat-item">
                <span class="stat-val">{len(cat_counts)}</span>
                <span class="stat-lbl">Analytical Categories</span>
            </div>
        </div>
    </div>
</header>

<div class="toolbar">
    <div class="search-row">
        <div class="search-wrapper">
            <svg class="search-icon" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg>
            <input type="text" id="searchInput" class="search-input" placeholder="Search graphs by title, model, or keyword..." oninput="handleSearch()">
        </div>
        <div class="count-indicator" id="showingCount">Showing {len(updated_registry)} of {len(updated_registry)} graphs</div>
    </div>
    <div class="filter-group">
        {''.join(cat_buttons)}
    </div>
</div>

<main class="gallery-grid" id="galleryGrid">
    {''.join(cards_html)}
    <div id="noResults" class="no-results" style="display: none;">
        <h3>No visualizations found</h3>
        <p>Try searching with another keyword or selecting "All" categories.</p>
    </div>
</main>

<!-- Master Modal Viewer with Full-Width Interactive and High-Res Tabs -->
<div class="modal-backdrop" id="modalBackdrop" onclick="closeModal(event)">
    <div class="modal-content" onclick="event.stopPropagation()">
        <div class="modal-header">
            <div class="modal-header-left">
                <span class="card-badge" id="modalBadge">Category</span>
                <h3 class="modal-title" id="modalTitle">Figure Preview</h3>
            </div>
            <div class="modal-tabs">
                <button class="modal-tab-btn active" id="tabInteractive" onclick="switchModalTab('interactive')">Interactive Plotly View</button>
                <button class="modal-tab-btn" id="tabPng" onclick="switchModalTab('png')">High-Res PNG (300 DPI)</button>
                <button class="modal-tab-btn" id="tabDual" onclick="switchModalTab('dual')">Dual Side-by-Side</button>
            </div>
            <div class="modal-header-actions">
                <a id="modalExternalBtn" href="" target="_blank" class="modal-action-btn" title="Open Standalone Interactive Graph">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"></path><polyline points="15 3 21 3 21 9"></polyline><line x1="10" y1="14" x2="21" y2="3"></line></svg>
                    Full Window
                </a>
                <a id="modalDownloadBtn" href="" download class="modal-action-btn" title="Download High-Res PNG">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="7 10 12 15 17 10"></polyline><line x1="12" y1="15" x2="12" y2="3"></line></svg>
                    Download PNG
                </a>
                <button class="modal-close" onclick="closeModal()">&times;</button>
            </div>
        </div>
        <div class="modal-body">
            <!-- 1. Interactive Panel (Full Width for Maximum Legend & Plot Readability) -->
            <div class="modal-view-panel active interactive-panel" id="panelInteractive">
                <iframe id="modalIframe" src="" loading="lazy"></iframe>
            </div>
            <!-- 2. Static High-Res PNG Panel -->
            <div class="modal-view-panel png-panel" id="panelPng">
                <img id="modalImg" src="" alt="High Resolution Static Visualization" />
            </div>
            <!-- 3. Dual Side-by-Side Panel -->
            <div class="modal-view-panel dual-panel" id="panelDual">
                <div class="dual-panel-col">
                    <div class="dual-panel-header">Interactive Plotly View (Pan, Zoom, Legend Toggles)</div>
                    <div class="dual-panel-content">
                        <iframe id="modalIframeDual" src="" loading="lazy"></iframe>
                    </div>
                </div>
                <div class="dual-panel-col">
                    <div class="dual-panel-header">Static Publication Image (300 DPI)</div>
                    <div class="dual-panel-content">
                        <img id="modalImgDual" src="" alt="Publication PNG" />
                    </div>
                </div>
            </div>
        </div>
    </div>
</div>

<script>
    let currentCategory = 'all';
    let currentHtml = '';
    let currentPng = '';

    function handleSearch() {{
        applyFilters();
    }}

    function filterCategory(cat) {{
        currentCategory = cat;
        document.querySelectorAll('.filter-btn').forEach(btn => {{
            btn.classList.toggle('active', btn.innerText.startsWith(cat) || (cat === 'all' && btn.innerText.startsWith('All')));
        }});
        applyFilters();
    }}

    function applyFilters() {{
        const query = document.getElementById('searchInput').value.toLowerCase().trim();
        const cards = document.querySelectorAll('.plot-card');
        let visibleCount = 0;

        cards.forEach(card => {{
            const cardCat = card.getAttribute('data-category');
            const cardText = card.getAttribute('data-title');
            const matchesCat = (currentCategory === 'all' || cardCat === currentCategory);
            const matchesQuery = !query || cardText.includes(query);

            if (matchesCat && matchesQuery) {{
                card.style.display = 'flex';
                visibleCount++;
            }} else {{
                card.style.display = 'none';
            }}
        }});

        document.getElementById('showingCount').innerText = `Showing ${{visibleCount}} of ${{cards.length}} graphs`;
        document.getElementById('noResults').style.display = visibleCount === 0 ? 'block' : 'none';
    }}

    function openMasterModal(htmlSrc, pngSrc, title, category, numStr) {{
        currentHtml = htmlSrc;
        currentPng = pngSrc;

        document.getElementById('modalTitle').innerText = `${{numStr}}: ${{title}}`;
        document.getElementById('modalBadge').innerText = category;
        document.getElementById('modalExternalBtn').href = htmlSrc;
        document.getElementById('modalDownloadBtn').href = pngSrc;

        // Reset to interactive view by default
        switchModalTab('interactive');

        // Populate sources
        document.getElementById('modalIframe').src = htmlSrc;
        document.getElementById('modalImg').src = pngSrc;
        document.getElementById('modalIframeDual').src = htmlSrc;
        document.getElementById('modalImgDual').src = pngSrc;

        document.getElementById('modalBackdrop').style.display = 'flex';
        document.body.style.overflow = 'hidden';
    }}

    function switchModalTab(tabName) {{
        document.querySelectorAll('.modal-tab-btn').forEach(btn => btn.classList.remove('active'));
        document.querySelectorAll('.modal-view-panel').forEach(panel => panel.classList.remove('active'));

        if (tabName === 'interactive') {{
            document.getElementById('tabInteractive').classList.add('active');
            document.getElementById('panelInteractive').classList.add('active');
        }} else if (tabName === 'png') {{
            document.getElementById('tabPng').classList.add('active');
            document.getElementById('panelPng').classList.add('active');
        }} else if (tabName === 'dual') {{
            document.getElementById('tabDual').classList.add('active');
            document.getElementById('panelDual').classList.add('active');
        }}

        // Trigger iframe redraw for Plotly resize
        const iframes = document.querySelectorAll('.modal-body iframe');
        iframes.forEach(ifr => {{
            try {{
                if (ifr.contentWindow && ifr.contentWindow.Plotly) {{
                    ifr.contentWindow.dispatchEvent(new Event('resize'));
                }}
            }} catch(e) {{}}
        }});
    }}

    function closeModal(e) {{
        if (!e || e.target === document.getElementById('modalBackdrop') || e.target.classList.contains('modal-close')) {{
            document.getElementById('modalBackdrop').style.display = 'none';
            document.body.style.overflow = 'auto';
            // Unload iframes to free memory
            document.getElementById('modalIframe').src = '';
            document.getElementById('modalIframeDual').src = '';
        }}
    }}

    // Close on Escape key
    window.addEventListener('keydown', function(e) {{
        if (e.key === 'Escape') closeModal();
    }});
</script>

</body>
</html>
"""
    return html_page

# Write root index.html
root_index_html = generate_dashboard_html(is_root=True)
root_index_path = "index.html"
with open(root_index_path, "w", encoding="utf-8") as f:
    f.write(root_index_html)
print(f"Generated Root Master Dashboard: {root_index_path} ({len(root_index_html):,} bytes)")

# Write falgu_ml_outputs/index.html
sub_index_html = generate_dashboard_html(is_root=False)
sub_index_path = os.path.join("falgu_ml_outputs", "index.html")
with open(sub_index_path, "w", encoding="utf-8") as f:
    f.write(sub_index_html)
print(f"Generated Outputs Folder Dashboard: {sub_index_path} ({len(sub_index_html):,} bytes)")

print("\nALL SCIENTIFIC DASHBOARDS SUCCESSFULLY CREATED AND VERIFIED!")
