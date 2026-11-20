import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from falgu_visualization_manager import FalguVisualizationManager

mgr = FalguVisualizationManager(output_dir="paired_model_outputs", project_name="Falgu Paired Feature Groups Model")

# 1. Load Data
df = pd.read_csv('Falgu_Climate_Runoff_Merged.csv')
target_col = 'Soil_Moisture_kg_m2'

# 01_soil_moisture_distribution
print("Generating 01_soil_moisture_distribution...")
fig_mpl, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(df[target_col].dropna(), bins=50, color='skyblue', edgecolor='black', alpha=0.7)
axes[0].set_title('Soil Moisture Distribution', fontsize=14)
axes[0].set_xlabel('Soil Moisture (kg/m²)')
axes[0].set_ylabel('Frequency')
axes[0].grid(True, alpha=0.3)
axes[1].boxplot(df[target_col].dropna())
axes[1].set_title('Soil Moisture Boxplot', fontsize=14)
axes[1].set_ylabel('Soil Moisture (kg/m²)')
axes[1].grid(True, alpha=0.3)
plt.tight_layout()

fig_plotly = mgr.create_hist_box_subplot(df[target_col].dropna(), name="Soil Moisture", unit="kg/m²", bins=50)
mgr.save_dual_visualization(fig_mpl, fig_plotly, "01_soil_moisture_distribution", 
                           title="Soil Moisture Distribution & Boxplot", category="EDA", show_inline=False)
plt.close(fig_mpl)

# 02_feature_correlations
print("Generating 02_feature_correlations...")
numeric_df = df.select_dtypes(include=[np.number])
corr_series = numeric_df.corr()[target_col].drop(target_col).sort_values()
fig_mpl = plt.figure(figsize=(12, 6))
corr_series.plot(kind='barh', color='coral', edgecolor='black')
plt.title('Feature Correlations with Soil Moisture', fontsize=14)
plt.xlabel('Correlation')
plt.grid(True, alpha=0.3)
plt.tight_layout()

fig_plotly = mgr.create_horizontal_bar(list(corr_series.index), list(corr_series.values), 
                                      title="Feature Correlations with Soil Moisture", xlabel="Correlation Coefficient")
mgr.save_dual_visualization(fig_mpl, fig_plotly, "02_feature_correlations", 
                           title="Feature Correlations with Soil Moisture", category="EDA", show_inline=False)
plt.close(fig_mpl)

# 03_feature_correlation_matrix
print("Generating 03_feature_correlation_matrix...")
corr_mat = numeric_df.corr()
fig_mpl = plt.figure(figsize=(14, 12))
sns.heatmap(corr_mat, annot=True, cmap='coolwarm', center=0, fmt='.2f', linewidths=0.5)
plt.title('Feature Correlation Matrix (Full Symmetric - Constants Excluded)', fontsize=16)
plt.tight_layout()

fig_plotly = mgr.create_heatmap(corr_mat, title="Feature Correlation Matrix (Full Symmetric)", colorscale="RdBu_r")
mgr.save_dual_visualization(fig_mpl, fig_plotly, "03_feature_correlation_matrix", 
                           title="Feature Correlation Matrix", category="EDA", show_inline=False)
plt.close(fig_mpl)

# Final Features Correlation & Bar
print("Generating 04 and 05 (Final Features)...")
df_final = pd.read_csv('processed_soil_moisture_final.csv') if os.path.exists('processed_soil_moisture_final.csv') else df
num_final = df_final.select_dtypes(include=[np.number])
corr_final = num_final.corr()
fig_mpl = plt.figure(figsize=(12, 10))
sns.heatmap(corr_final, annot=True, cmap='coolwarm', center=0, fmt='.2f', linewidths=0.5)
plt.title(f'Correlation Matrix - Final Feature Set (Full Symmetric)\n({len(corr_final.columns)-1} Features + Target)', fontsize=14, pad=15)
plt.tight_layout()

fig_plotly = mgr.create_heatmap(corr_final, title=f"Correlation Matrix - Final Feature Set ({len(corr_final.columns)-1} Features + Target)")
mgr.save_dual_visualization(fig_mpl, fig_plotly, "04_final_feature_correlation_matrix", 
                           title="Final Feature Set Correlation Matrix", category="Feature Selection", show_inline=False)
plt.close(fig_mpl)

# 05_final_feature_correlations_target
corr_target = num_final.corr()[target_col].drop(target_col).sort_values()
fig_mpl = plt.figure(figsize=(10, 6))
bars = plt.barh(corr_target.index, corr_target.values, color='teal', alpha=0.7, edgecolor='black')
plt.title('Feature Correlations with Target (Soil Moisture)', fontsize=14, pad=20)
plt.xlabel('Correlation Coefficient')
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()

fig_plotly = mgr.create_horizontal_bar(list(corr_target.index), list(corr_target.values),
                                      title="Feature Correlations with Target (Soil Moisture)", xlabel="Correlation Coefficient")
mgr.save_dual_visualization(fig_mpl, fig_plotly, "05_final_feature_correlations_target", 
                           title="Final Feature Correlations with Target", category="Feature Selection", show_inline=False)
plt.close(fig_mpl)

# Baseline models across feature groups
print("Generating 06 to 11 (Baseline Groups)...")
summary_df = pd.read_csv('baseline_results_all_groups.csv') if os.path.exists('baseline_results_all_groups.csv') else None

if summary_df is not None:
    # 06_baseline_metric_by_feature_group (1x3 subplots: RMSE, MAE, R2)
    fig_mpl, axes = plt.subplots(1, 3, figsize=(20, 6))
    for ax, metric, title in zip(
        axes, 
        ['RMSE', 'MAE', 'R2'],
        ['RMSE (lower is better)', 'MAE (lower is better)', 'R² (higher is better)']
    ):
        pivot_data = summary_df.pivot(index='Group', columns='Model', values=metric)
        pivot_data.plot(kind='bar', ax=ax, edgecolor='black', linewidth=0.5)
        ax.set_title(f'{metric} by Feature Group', fontsize=14)
        ax.set_xlabel('Feature Group')
        ax.set_ylabel(metric)
        ax.legend(title='Model', bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(alpha=0.3, axis='y')
        ax.tick_params(axis='x', rotation=0)
    plt.tight_layout()

    fig_plotly = make_subplots(rows=1, cols=3, subplot_titles=['RMSE (lower is better)', 'MAE (lower is better)', 'R² (higher is better)'])
    models = summary_df['Model'].unique()
    groups = summary_df['Group'].unique()
    palette = px.colors.qualitative.Plotly
    
    for c_idx, metric in enumerate(['RMSE', 'MAE', 'R2'], start=1):
        for m_idx, model in enumerate(models):
            sub = summary_df[summary_df['Model'] == model]
            fig_plotly.add_trace(
                go.Bar(
                    x=sub['Group'],
                    y=sub[metric],
                    name=model,
                    marker_color=palette[m_idx % len(palette)],
                    showlegend=(c_idx == 1),
                    hovertemplate=f"Model: {model}<br>Group: %{{x}}<br>{metric}: %{{y:.4f}}<extra></extra>"
                ),
                row=1, col=c_idx
            )
        fig_plotly.update_xaxes(title_text="Feature Group", row=1, col=c_idx)
        fig_plotly.update_yaxes(title_text=metric, row=1, col=c_idx)
    fig_plotly.update_layout(title="Performance Metrics by Feature Group Across Models", barmode='group')
    
    mgr.save_dual_visualization(fig_mpl, fig_plotly, "06_baseline_metric_by_feature_group",
                               title="Performance Metrics by Feature Group", category="Baseline Models", show_inline=False)
    plt.close(fig_mpl)

    # 07_baseline_metric_vs_num_features (1x3 subplots: RMSE, MAE, R2 vs Number of Features)
    fig_mpl, axes = plt.subplots(1, 3, figsize=(20, 6))
    group_order = sorted(summary_df['Group'].unique(), key=lambda g: summary_df[summary_df['Group']==g]['Features'].values[0])
    
    for ax, metric, title in zip(axes, ['RMSE', 'MAE', 'R2'], ['RMSE', 'MAE', 'R²']):
        for model in summary_df['Model'].unique():
            model_data = summary_df[summary_df['Model'] == model]
            x_vals = []
            y_vals = []
            for group in group_order:
                group_data = model_data[model_data['Group'] == group]
                if not group_data.empty:
                    x_vals.append(group_data['Features'].values[0])
                    y_vals.append(group_data[metric].values[0])
            ax.plot(x_vals, y_vals, marker='o', linewidth=2, markersize=8, label=model)
        ax.set_title(f'{title} vs Number of Features', fontsize=14)
        ax.set_xlabel('Number of Features')
        ax.set_ylabel(title)
        ax.legend(loc='best')
        ax.grid(alpha=0.3)
    plt.tight_layout()

    fig_plotly = make_subplots(rows=1, cols=3, subplot_titles=['RMSE vs Number of Features', 'MAE vs Number of Features', 'R² vs Number of Features'])
    for c_idx, metric in enumerate(['RMSE', 'MAE', 'R2'], start=1):
        for m_idx, model in enumerate(models):
            sub = summary_df[summary_df['Model'] == model].sort_values('Features')
            fig_plotly.add_trace(
                go.Scatter(
                    x=sub['Features'],
                    y=sub[metric],
                    mode='lines+markers',
                    name=model,
                    line=dict(color=palette[m_idx % len(palette)], width=2),
                    marker=dict(size=8),
                    showlegend=(c_idx == 1),
                    hovertemplate=f"Model: {model}<br>Features: %{{x}}<br>{metric}: %{{y:.4f}}<extra></extra>"
                ),
                row=1, col=c_idx
            )
        fig_plotly.update_xaxes(title_text="Number of Features", row=1, col=c_idx)
        fig_plotly.update_yaxes(title_text=metric, row=1, col=c_idx)
    fig_plotly.update_layout(title="Model Metrics vs Number of Features")
    
    mgr.save_dual_visualization(fig_mpl, fig_plotly, "07_baseline_metric_vs_num_features",
                               title="Model Metrics vs Number of Features", category="Baseline Models", show_inline=False)
    plt.close(fig_mpl)

    # 08_baseline_r2_heatmap
    pivot_r2 = summary_df.pivot(index='Group', columns='Model', values='R2')
    fig_mpl = plt.figure(figsize=(10, 6))
    sns.heatmap(pivot_r2, annot=True, fmt='.4f', cmap='RdYlGn', center=0.5, linewidths=0.5, cbar_kws={'label': 'R² Score'})
    plt.title('R² Heatmap: Feature Groups vs Models')
    plt.xlabel('Model')
    plt.ylabel('Feature Group')
    plt.tight_layout()
    
    fig_plotly = mgr.create_heatmap(pivot_r2, title="R² Heatmap: Feature Groups vs Models", colorscale="RdYlGn", zmin=0.5, zmax=1.0, fmt=".4f")
    mgr.save_dual_visualization(fig_mpl, fig_plotly, "08_baseline_r2_heatmap",
                               title="R² Heatmap: Feature Groups vs Models", category="Baseline Models", show_inline=False)
    plt.close(fig_mpl)

    # 09_baseline_rmse_heatmap
    pivot_rmse = summary_df.pivot(index='Group', columns='Model', values='RMSE')
    fig_mpl = plt.figure(figsize=(10, 6))
    sns.heatmap(pivot_rmse, annot=True, fmt='.4f', cmap='RdYlGn_r', linewidths=0.5, cbar_kws={'label': 'RMSE'})
    plt.title('RMSE Heatmap: Feature Groups vs Models (lower is better)')
    plt.xlabel('Model')
    plt.ylabel('Feature Group')
    plt.tight_layout()
    
    fig_plotly = mgr.create_heatmap(pivot_rmse, title="RMSE Heatmap: Feature Groups vs Models (lower is better)", colorscale="RdYlGn_r", zmin=pivot_rmse.values.min(), zmax=pivot_rmse.values.max(), fmt=".4f")
    mgr.save_dual_visualization(fig_mpl, fig_plotly, "09_baseline_rmse_heatmap",
                               title="RMSE Heatmap: Feature Groups vs Models", category="Baseline Models", show_inline=False)
    plt.close(fig_mpl)

    # 10_baseline_metric_distribution_boxplots
    fig_mpl, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, metric in zip(axes, ['RMSE', 'MAE', 'R2']):
        sns.boxplot(data=summary_df, x='Model', y=metric, ax=ax, palette='Set2')
        ax.set_title(f'{metric} Distribution Across All Feature Groups', fontsize=14)
        ax.set_xlabel('Model')
        ax.set_ylabel(metric)
        ax.tick_params(axis='x', rotation=30)
        ax.grid(alpha=0.3, axis='y')
    plt.tight_layout()

    fig_plotly = make_subplots(rows=1, cols=3, subplot_titles=['RMSE Distribution Across Groups', 'MAE Distribution Across Groups', 'R² Distribution Across Groups'])
    for c_idx, metric in enumerate(['RMSE', 'MAE', 'R2'], start=1):
        for m_idx, model in enumerate(models):
            sub = summary_df[summary_df['Model'] == model]
            fig_plotly.add_trace(
                go.Box(
                    y=sub[metric],
                    name=model,
                    marker_color=palette[m_idx % len(palette)],
                    showlegend=(c_idx == 1),
                    boxmean=True,
                    hovertemplate=f"Model: {model}<br>{metric}: %{{y:.4f}}<extra></extra>"
                ),
                row=1, col=c_idx
            )
        fig_plotly.update_xaxes(title_text="Model", row=1, col=c_idx, tickangle=-30)
        fig_plotly.update_yaxes(title_text=metric, row=1, col=c_idx)
    fig_plotly.update_layout(title="Metric Distributions Across All Feature Groups")
    
    mgr.save_dual_visualization(fig_mpl, fig_plotly, "10_baseline_metric_distribution_boxplots",
                               title="Metric Distributions Across All Feature Groups", category="Baseline Models", show_inline=False)
    plt.close(fig_mpl)

    # 11_baseline_best_model_performance (Grouped bar / dual-axis)
    best_per_group = summary_df.loc[summary_df.groupby('Group')['R2'].idxmax()].copy()
    fig_mpl, ax1 = plt.subplots(figsize=(12, 6))
    x = np.arange(len(best_per_group))
    width = 0.35
    ax1.bar(x - width/2, best_per_group['R2'], width, label='R²', color='green', alpha=0.7)
    ax1.set_xlabel('Feature Group')
    ax1.set_ylabel('R²', color='green')
    ax1.tick_params(axis='y', labelcolor='green')
    ax1.set_ylim(0.9, 1.0)
    
    ax2 = ax1.twinx()
    ax2.bar(x + width/2, best_per_group['RMSE'], width, label='RMSE', color='red', alpha=0.7)
    ax2.set_ylabel('RMSE', color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{g}\n({int(f)} features)" for g, f in zip(best_per_group['Group'], best_per_group['Features'])])
    ax1.set_title('Best Model Performance per Feature Group')
    ax1.legend(loc='upper left')
    ax2.legend(loc='upper right')
    plt.tight_layout()

    fig_plotly = make_subplots(specs=[[{"secondary_y": True}]])
    labels = [f"{g} ({int(f)} feat)" for g, f in zip(best_per_group['Group'], best_per_group['Features'])]
    fig_plotly.add_trace(
        go.Bar(
            x=labels,
            y=best_per_group['R2'],
            name="Best Model R²",
            marker_color='green',
            opacity=0.75,
            hovertemplate="Group: %{x}<br>Model: " + best_per_group['Model'] + "<br>R²: %{y:.4f}<extra></extra>"
        ),
        secondary_y=False
    )
    fig_plotly.add_trace(
        go.Bar(
            x=labels,
            y=best_per_group['RMSE'],
            name="Best Model RMSE",
            marker_color='red',
            opacity=0.75,
            hovertemplate="Group: %{x}<br>Model: " + best_per_group['Model'] + "<br>RMSE: %{y:.4f}<extra></extra>"
        ),
        secondary_y=True
    )
    fig_plotly.update_layout(title="Best Model Performance per Feature Group", barmode='group')
    fig_plotly.update_yaxes(title_text="R² Score", secondary_y=False)
    fig_plotly.update_yaxes(title_text="RMSE", secondary_y=True)
    
    mgr.save_dual_visualization(fig_mpl, fig_plotly, "11_baseline_best_model_performance",
                               title="Best Model Performance per Feature Group", category="Baseline Models", show_inline=False)
    plt.close(fig_mpl)

mgr.generate_gallery_dashboard()
print(f"\nSUCCESS: Generated all {len(mgr.registry)} paired visualizations in paired_model_outputs!")
