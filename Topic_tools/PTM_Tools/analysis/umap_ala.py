import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ks_2samp, mannwhitneyu
from statsmodels.stats.multitest import multipletests
import os
from tabulate import tabulate

def check_dimension_distribution_independence(embedding_2d, y, save_path):
    """
    Test distribution independence across labels in both UMAP dimensions and save the results to the specified location.
    
    Args:
    embedding_2d: Two-dimensional UMAP embedding (n_samples, 2).
    y: Sample labels (n_samples,).
    save_path: Directory where the results are saved.
    
    Returns:
    final_results_df: DataFrame containing all test results.
    """
    # Create the directory if it does not exist.
    os.makedirs(save_path, exist_ok=True)
    
    # Create the input DataFrame.
    df = pd.DataFrame({
        'UMAP1': embedding_2d[:, 0],
        'UMAP2': embedding_2d[:, 1],
        'Label': y
    })
    
    # Get the sorted unique labels.
    unique_labels = sorted(np.unique(y))
    n_labels = len(unique_labels)
    
    # Initialize the list of test results.
    results = []
    
    # Run the tests for each UMAP dimension.
    for dim, dim_name in enumerate(['UMAP1', 'UMAP2']):
        # Run the tests for each pair of labels.
        for i in range(n_labels):
            for j in range(i + 1, n_labels):
                label_i = unique_labels[i]
                label_j = unique_labels[j]
                
                # Extract data for the two label groups.
                data_i = df[df['Label'] == label_i][dim_name].values
                data_j = df[df['Label'] == label_j][dim_name].values
                
                # Run the Kolmogorov–Smirnov test.
                ks_stat, ks_pvalue = ks_2samp(data_i, data_j)
                
                # Run the Mann–Whitney U test.
                mw_stat, mw_pvalue = mannwhitneyu(data_i, data_j, alternative='two-sided')
                
                # Compute AUC as the effect size.
                n_i, n_j = len(data_i), len(data_j)
                auc = mw_stat / (n_i * n_j)
                
                # Append the results.
                results.append({
                    'Dimension': dim_name,
                    'Label1': label_i,
                    'Label2': label_j,
                    'KS_Statistic': ks_stat,
                    'KS_pvalue': ks_pvalue,
                    'MW_Statistic': mw_stat,
                    'MW_pvalue': mw_pvalue,
                    'AUC': auc,
                    'LabelGroup': f"{label_i} vs {label_j}"
                })
    
    # Create the results DataFrame.
    results_df = pd.DataFrame(results)
    
    # Correct for multiple testing separately in each dimension.
    corrected_results = []
    for dim in ['UMAP1', 'UMAP2']:
        dim_df = results_df[results_df['Dimension'] == dim]
        
        # Adjust the KS p-values.
        _, ks_corrected_pvals, _, _ = multipletests(
            dim_df['KS_pvalue'], method='fdr_bh'
        )
        
        # Adjust the Mann–Whitney p-values.
        _, mw_corrected_pvals, _, _ = multipletests(
            dim_df['MW_pvalue'], method='fdr_bh'
        )
        
        dim_df = dim_df.copy()
        dim_df['KS_pvalue_corrected'] = ks_corrected_pvals
        dim_df['MW_pvalue_corrected'] = mw_corrected_pvals
        corrected_results.append(dim_df)
    
    # Combine the adjusted results.
    final_results_df = pd.concat(corrected_results)
    
    # Add the significance flags.
    final_results_df['KS_Significant'] = final_results_df['KS_pvalue_corrected'] < 0.05
    final_results_df['MW_Significant'] = final_results_df['MW_pvalue_corrected'] < 0.05
    
    # Add categories for interpreting the effect size.
    final_results_df['AUC_Interpretation'] = pd.cut(
        final_results_df['AUC'],
        bins=[0, 0.55, 0.65, 0.75, 1],
        labels=['无区分', '弱区分', '中等区分', '强区分'],
        right=False
    )
    
    # Save the results to CSV.
    csv_path = os.path.join(save_path, "distribution_independence_results.csv")
    final_results_df.to_csv(csv_path, index=False)
    print(f"Results saved to CSV: {csv_path}")
    
    # Plot and save the results.
    visualize_distribution_independence(final_results_df, df, save_path)
    
    return final_results_df

def visualize_distribution_independence(results_df, data_df, save_path):
    """Plot the distribution independence test results and save them to disk."""
    # Create the main figure.
    plt.figure(figsize=(16, 10))
    
    # 1. Scatter plot of the two UMAP dimensions.
    plt.subplot(2, 2, 1)
    sns.scatterplot(
        data=data_df, 
        x='UMAP1', 
        y='UMAP2', 
        hue='Label',
        palette='viridis',
        alpha=0.7
    )
    plt.title('UMAP 2D Projection')
    
    # 2. Label distributions along UMAP1.
    plt.subplot(2, 2, 2)
    sns.kdeplot(
        data=data_df,
        x='UMAP1',
        hue='Label',
        fill=True,
        common_norm=False,
        palette='viridis',
        alpha=0.5
    )
    plt.title('Density Distribution of UMAP Dimension 1')
    
    # 3. Label distributions along UMAP2.
    plt.subplot(2, 2, 3)
    sns.kdeplot(
        data=data_df,
        x='UMAP2',
        hue='Label',
        fill=True,
        common_norm=False,
        palette='viridis',
        alpha=0.5
    )
    plt.title('Density Distribution of UMAP Dimension 2')
    
    # 4. Heatmap of discrimination ability.
    plt.subplot(2, 2, 4)
    # Pivot the results to display the AUC values.
    auc_pivot = results_df.pivot_table(
        index='LabelGroup', 
        columns='Dimension', 
        values='AUC',
        aggfunc='first'
    )
    sns.heatmap(
        auc_pivot, 
        annot=True, 
        fmt=".2f", 
        cmap='coolwarm', 
        vmin=0.4, 
        vmax=0.9,
        cbar_kws={'label': 'Discrimination Ability (AUC)'}
    )
    plt.title('Label Combination Discrimination Across Dimensions (AUC)')
    plt.xlabel('')
    plt.ylabel('Label Combinations')
    
    plt.tight_layout()
    
    # Save the figure.
    plot_path = os.path.join(save_path, "distribution_plots.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Figure saved to: {plot_path}")
    
    # Create and save the results table.
    display_cols = [
        'Dimension', 'LabelGroup', 
        'KS_Statistic', 'KS_pvalue_corrected', 'KS_Significant',
        'MW_Statistic', 'MW_pvalue_corrected', 'MW_Significant',
        'AUC', 'AUC_Interpretation'
    ]
    formatted_df = results_df[display_cols].sort_values(['Dimension', 'LabelGroup'])
    
    # Save as a text file.
    txt_path = os.path.join(save_path, "statistical_results.txt")
    with open(txt_path, 'w') as f:
        f.write("分布独立性检验结果:\n\n")
        f.write(tabulate(
            formatted_df, 
            headers='keys', 
            tablefmt='grid',
            floatfmt=".4f",
            showindex=False
        ))
    print(f"Statistical results saved to a text file: {txt_path}")
    
    # Save as an HTML table.
    html_path = os.path.join(save_path, "statistical_results.html")
    formatted_df.to_html(html_path, index=False)
    print(f"Statistical results saved as an HTML table: {html_path}")