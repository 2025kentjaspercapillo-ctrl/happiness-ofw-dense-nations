import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


def plot_happiest_countries_2024(df_final, top_n=15, ax=None):
    """
    Chart 1: Happiest Countries in 2024 (Horizontal Bar Chart)
    
    Parameters
    ----------
    df_final: Dataset
        Dataset containing the country-features data
    top_n: int (default 15)
        Number of countries to display
    ax: ax plot
    """
    df_2024 = df_final.xs(2024, level='Year')
    top_countries = df_2024.nlargest(top_n, 'WHI-Life evaluation')

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))

    ax.barh(range(len(top_countries)), top_countries['WHI-Life evaluation'], color='skyblue')
    ax.set_yticks(range(len(top_countries)))
    ax.set_yticklabels(top_countries.index)
    ax.invert_yaxis()
    ax.set_xlabel('WHI-Life Evaluation Score')
    ax.set_title(f'Top {top_n} Happiest Countries in 2024', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)

    if ax is None:
        plt.tight_layout()
        return fig
    return ax


def plot_happiest_countries_trend(df_final, top_n=10, ax=None):
    """
    Chart 2: Happiest Countries from 2015 to 2024 (Line Chart)
    
    Parameters
    ----------
    df_final: Dataset
        Dataset containing the country-features data
    top_n: int (default 15)
        Number of countries to display
    ax: ax plot
    """
    # Get top countries based on 2024 data
    df_2024 = df_final.xs(2024, level='Year')
    top_countries = df_2024.nlargest(top_n, 'WHI-Life evaluation').index.tolist()

    # Filter data for these countries
    df_trend = df_final.loc[(top_countries, slice(None)), 'WHI-Life evaluation'].unstack(level=0)

    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 8))

    for country in top_countries:
        if country in df_trend.columns:
            ax.plot(df_trend.index, df_trend[country], marker='o', label=country, linewidth=2)

    ax.set_xlabel('Year')
    ax.set_ylabel('Life Evaluation Score')
    ax.set_title(f'Life Evaluation Trends: Top {top_n} Countries (2015-2024)', fontsize=14, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(alpha=0.3)
    ax.set_ylim(bottom=0)

    if ax is None:
        plt.tight_layout()
        return fig
    return ax


def plot_happiness_indicators_ph_2024(df_final, ax=None):
    """
    Chart 3: Happiness Indicators in the Philippines 2024 (Bar Chart)
    Normalized to 0-1 scale for comparison
    """
    whi_cols = ['WHI-Life evaluation', 'WHI-Inequality', 'WHI-Social support',
                'WHI-GDP per capita', 'WHI-Freedom', 'WHI-Generosity',
                'WHI-Perceptions of corruption', 'WHI-Positive emotions',
                'WHI-Negative emotions', 'WHI-Donated', 'WHI-Volunteered',
                'WHI-Helped a stranger']

    ph_data = None
    try:
        ph_data = df_final.loc[('Philippines', 2024), whi_cols]
    except (KeyError, TypeError):
        # Try alternative country names
        for name in ['Philippines', 'Philippines, the', 'The Philippines']:
            try:
                ph_data = df_final.loc[(name, 2024), whi_cols]
                break
            except (KeyError, TypeError):
                continue

    if ph_data is None:
        raise KeyError("Philippines not found in dataset for 2024")

    # Ensure ph_data is a Series
    if isinstance(ph_data, pd.DataFrame):
        ph_data = ph_data.iloc[0]

    # Get global min/max for each indicator for normalization
    df_2024 = df_final.xs(2024, level='Year')
    normalized_data = pd.Series(index=ph_data.index, dtype=float)

    for col in whi_cols:
        if col in df_2024.columns:
            col_min = 0
            col_max = df_2024[col].max()
            if col_max > col_min:
                normalized_data[col] = (ph_data[col] - col_min) / (col_max - col_min)
            else:
                normalized_data[col] = 0.5  # If all values are the same

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))

    # Use a gradient color scheme
    colors = plt.cm.RdYlGn(normalized_data.values)
    ax.barh(range(len(normalized_data)), normalized_data.values, color=colors, alpha=0.8)
    ax.set_yticks(range(len(normalized_data)))
    ax.set_yticklabels(normalized_data.index)
    ax.invert_yaxis()
    ax.set_xlabel('Normalized Score (0-1)')
    ax.set_title('Happiness Indicators - Philippines 2024 (Normalized)', fontsize=14,
                 fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    ax.set_xlim(0, 1)

    if ax is None:
        plt.tight_layout()
        return fig
    return ax


def plot_happiness_indicators_ph_trend(df_final, ax=None):
    """
    Chart 4: Happiness Indicators in the Philippines from 2015 to 2024 (Line Chart)
    Normalized to 0-1 scale for comparison
    """
    whi_cols = ['WHI-Life evaluation', 'WHI-Inequality', 'WHI-Social support',
                'WHI-GDP per capita', 'WHI-Freedom', 'WHI-Generosity',
                'WHI-Perceptions of corruption', 'WHI-Positive emotions',
                'WHI-Negative emotions', 'WHI-Donated', 'WHI-Volunteered',
                'WHI-Helped a stranger']

    # Different markers for each line
    markers = ['o', 's', '^', 'D', 'v', 'p', '*', 'h', 'X', 'P', '<', '>', 'd', 'H']

    # Try different country name variations
    ph_data = None
    for name in ['Philippines', 'Philippines, the', 'The Philippines']:
        try:
            ph_data = df_final.loc[(name, slice(None)), whi_cols]
            break
        except KeyError:
            continue

    if ph_data is None:
        raise KeyError("Philippines not found in dataset")

    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 8))

    # Normalize each indicator independently to 0-1 scale
    for idx, col in enumerate(whi_cols):
        col_data = ph_data[col].values
        col_min = 0
        col_max = np.nanmax(col_data)

        if col_max > col_min:
            normalized = (col_data - col_min) / (col_max - col_min)
        else:
            normalized = np.full_like(col_data, 0.5)

        ax.plot(ph_data.index.get_level_values('Year'), normalized,
                marker=markers[idx], label=col, linewidth=2, markersize=8)

    ax.set_xlabel('Year')
    ax.set_ylabel('Normalized Score (0-1)')
    ax.set_title('Happiness Indicators Trends - Philippines (2015-2024, Normalized)',
                 fontsize=14, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 1)

    if ax is None:
        plt.tight_layout()
        return fig
    return ax


def plot_top_sdg_countries_2024(df_final, top_n=15, ax=None):
    """
    Chart 5: Top Countries by SDG Index 2024 (Horizontal Bar Chart)
    """
    df_2024 = df_final.xs(2024, level='Year')
    top_countries = df_2024.nlargest(top_n, 'SDG Index Score')

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))

    ax.barh(range(len(top_countries)), top_countries['SDG Index Score'], color='forestgreen')
    ax.set_yticks(range(len(top_countries)))
    ax.set_yticklabels(top_countries.index)
    ax.invert_yaxis()
    ax.set_xlabel('SDG Index Score')
    ax.set_title(f'Top {top_n} Countries by SDG Index 2024', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)

    if ax is None:
        plt.tight_layout()
        return fig
    return ax


def plot_sdg_countries_trend(df_final, top_n=10, ax=None):
    """
    Chart 6: Top Countries by SDG Index from 2015 to 2024 (Line Chart)
    """
    df_2024 = df_final.xs(2024, level='Year')
    top_countries = df_2024.nlargest(top_n, 'SDG Index Score').index.tolist()

    df_trend = df_final.loc[(top_countries, slice(None)), 'SDG Index Score'].unstack(level=0)

    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 8))

    for country in top_countries:
        if country in df_trend.columns:
            ax.plot(df_trend.index, df_trend[country], marker='o', label=country, linewidth=2)

    ax.set_xlabel('Year')
    ax.set_ylabel('SDG Index Score')
    ax.set_title(f'SDG Index Trends: Top {top_n} Countries (2015-2024)', fontsize=14, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(alpha=0.3)

    if ax is None:
        plt.tight_layout()
        return fig
    return ax


def plot_sdg_ph_2024(df_final, ax=None):
    """
    Chart 7: SDG Index Philippines 2024 (Horizontal Bar Chart)
    """
    sdg_cols = ['SDG Index Score', 'SDG1-No Poverty', 'SDG2-Zero Hunger',
                'SDG3-Good Health', 'SDG4-Quality Education', 'SDG5-Gender Equality',
                'SDG6-Clean Water', 'SDG7-Clean Energy', 'SDG8-Decent Work',
                'SDG9-Industry & Innovation', 'SDG10-Reduced Inequality',
                'SDG11-Sustainable Cities', 'SDG12-Responsible Consumption',
                'SDG13-Climate Action', 'SDG14-Life Below Water', 'SDG15-Life on Land',
                'SDG16-Peace & Justice', 'SDG17-Partnerships']

    for name in ['Philippines', 'Philippines, the', 'The Philippines']:
        try:
            ph_data = df_final.loc[(name, 2024), sdg_cols]
            break
        except KeyError:
            continue

    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 8))

    colors = plt.cm.viridis(np.linspace(0, 1, len(ph_data)))
    ax.barh(range(len(ph_data)), ph_data.values, color=colors, alpha=0.8)
    ax.set_yticks(range(len(ph_data)))
    ax.set_yticklabels(ph_data.index)
    ax.invert_yaxis()
    ax.set_xlabel('Score')
    ax.set_ylabel('SDG Indicators')
    ax.set_title('SDG Index - Philippines 2024', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)

    if ax is None:
        plt.tight_layout()
        return fig
    return ax


def plot_sdg_ph_trend(df_final, ax=None):
    """
    Chart 8: SDG Index Philippines 2015 to 2024 (Line Chart)
    """
    sdg_cols = ['SDG Index Score', 'SDG1-No Poverty', 'SDG2-Zero Hunger',
                'SDG3-Good Health', 'SDG4-Quality Education', 'SDG5-Gender Equality',
                'SDG6-Clean Water', 'SDG7-Clean Energy', 'SDG8-Decent Work',
                'SDG9-Industry & Innovation', 'SDG10-Reduced Inequality',
                'SDG11-Sustainable Cities', 'SDG12-Responsible Consumption',
                'SDG13-Climate Action', 'SDG14-Life Below Water', 'SDG15-Life on Land',
                'SDG16-Peace & Justice', 'SDG17-Partnerships']

    ph_data = None
    for name in ['Philippines', 'Philippines, the', 'The Philippines']:
        try:
            ph_data = df_final.loc[(name, slice(None)), sdg_cols]
            break
        except KeyError:
            continue

    if ph_data is None:
        raise KeyError("Philippines not found in dataset")

    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 8))

    for col in sdg_cols:
        ax.plot(ph_data.index.get_level_values('Year'), ph_data[col],
                marker='o', label=col, linewidth=2)

    ax.set_xlabel('Year')
    ax.set_ylabel('Score')
    ax.set_title('SDG Index Trends - Philippines (2015-2024)', fontsize=14, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(alpha=0.3)

    if ax is None:
        plt.tight_layout()
        return fig
    return ax


def plot_wdi_heatmap_2024(df_final, top_n=20):
    """
    Chart 9: World Development Index 2024 (Heatmap)
    Shows top countries with key WDI indicators
    """
    # Key WDI indicators
    wdi_cols = ['WDI-GNI per Capita', 'WDI-Life Expectancy', 'WDI-Secondary Enroll',
                'WDI-Electricity Use', 'WDI-Child Mortality', 'WDI-Mobile Subs',
                'WDI-Population Density', 'WDI-Exports', 'WDI-Urban Growth']

    # Readable labels
    labels = ['GNI per capita', 'Life Expectancy', 'Secondary Enrollment',
              'Electric Power Use', 'Mortality Rate', 'Mobile Subscriptions',
              'Population Density', 'Exports % GDP', 'Urban Growth']

    df_2024 = df_final.xs(2024, level='Year')

    # Get top countries by Life evaluation
    top_countries = df_2024.nlargest(top_n, 'WHI-Life evaluation').index.tolist()

    # Extract WDI data
    wdi_data = df_2024.loc[top_countries, wdi_cols].copy()

    # Standardize the data
    scaler = StandardScaler()
    wdi_normalized = pd.DataFrame(
        scaler.fit_transform(wdi_data),
        index=wdi_data.index,
        columns=labels
    )

    fig, ax = plt.subplots(figsize=(22, 10))
    sns.heatmap(wdi_normalized, cmap='RdYlGn', center=0,
                cbar_kws={'label': 'Standardized Score'},
                ax=ax, linewidths=0.5)
    ax.set_title(f'World Development Indicators - Top {top_n} Countries (2024)\n'
                 f'Standardized Score',
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('Indicators')
    ax.set_ylabel('Countries')
    plt.tight_layout()
    return fig


def plot_wdi_faceted_trend(df_final, countries=None):
    """
    Chart 10: World Development Index 2015 to 2024 (Faceted Line Chart)
    Shows trends of key WDI indicators over time
    """
    # Key WDI indicators
    wdi_cols = ['WDI-GNI per Capita', 'WDI-Total Population', 'WDI-Urban Growth',
                'WDI-Primary Completion', 'WDI-Protected Areas', 'WDI-HIV Prevalence']

    labels = ['GNI per capita', 'Total Population', 'Urban Growth',
              'Primary Completion', 'Protected Areas', 'HIV Prevalence']

    # If no countries specified, get top 5 by Life evaluation in 2024
    if countries is None:
        df_2024 = df_final.xs(2024, level='Year')
        countries = df_2024.nlargest(5, 'Life evaluation').index.tolist()
        # Add Philippines if not in top 5
        ph_names = ['Philippines', 'Philippines, the', 'The Philippines']
        ph_in_list = any(ph in countries for ph in ph_names)
        if not ph_in_list:
            for ph in ph_names:
                if ph in df_final.index.get_level_values('Country'):
                    countries.append(ph)
                    break

    fig, axes = plt.subplots(2, 3, figsize=(22, 10))
    axes = axes.flatten()

    for idx, (col, label) in enumerate(zip(wdi_cols, labels)):
        ax = axes[idx]

        for country in countries:
            try:
                country_data = df_final.loc[(country, slice(None)), col]
                years = country_data.index.get_level_values('Year')
                ax.plot(years, country_data.values, marker='o', label=country, linewidth=2)
            except KeyError:
                continue

        ax.set_xlabel('Year')
        ax.set_ylabel(label)
        ax.set_title(label, fontweight='bold')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle('World Development Indicators Trends (2015-2024)',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_wdi_ph_2024(df_final, ax=None):
    """
    Chart 11: WDI Philippines 2024 (Bar Chart)
    Normalized to 0-1 scale for comparison
    """
    wdi_cols = ['WDI-GNI per Capita', 'WDI-Life Expectancy', 'WDI-Secondary Enroll',
                'WDI-Electricity Use', 'WDI-Child Mortality', 'WDI-Mobile Subs',
                'WDI-Population Density', 'WDI-Exports', 'WDI-Urban Growth']

    labels = ['GNI per capita', 'Life Expectancy', 'Primary Enrollment', 'Secondary Enrollment',
              'Electric Power', 'Mortality Rate', 'Mobile Subs',
              'Pop Density', 'Urban Growth', 'GDP Growth']

    for name in ['Philippines', 'Philippines, the', 'The Philippines']:
        try:
            ph_data = df_final.loc[(name, 2024), wdi_cols]
            break
        except KeyError:
            continue

    # Get global min/max for each indicator for normalization
    df_2024 = df_final.xs(2024, level='Year')
    normalized_data = pd.Series(index=labels, dtype=float)

    for col, label in zip(wdi_cols, labels):
        if col in df_2024.columns:
            col_min = 0
            col_max = df_2024[col].max()
            if col_max > col_min:
                normalized_data[label] = (ph_data[col] - col_min) / (col_max - col_min)
            else:
                normalized_data[label] = 0.5

    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 8))

    colors = plt.cm.RdYlGn(normalized_data.values)
    ax.barh(range(len(normalized_data)), normalized_data.values, color=colors, alpha=0.8)
    ax.set_yticks(range(len(normalized_data)))
    ax.set_yticklabels(normalized_data.index)
    ax.invert_yaxis()
    ax.set_xlabel('Normalized Score (0-1)')
    ax.set_title('World Development Indicators - Philippines 2024 (Normalized)', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    ax.set_xlim(0, 1)

    if ax is None:
        plt.tight_layout()
        return fig
    return ax


def plot_wdi_ph_trend(df_final, ax=None):
    """
    Chart 12: WDI Philippines from 2015 to 2024 (Line Chart)
    Normalized to 0-1 scale for comparison with distinct markers
    """
    wdi_cols = ['WDI-GNI per Capita', 'WDI-Life Expectancy', 'WDI-Secondary Enroll',
                'WDI-Electricity Use', 'WDI-Child Mortality', 'WDI-Mobile Subs',
                'WDI-Population Density', 'WDI-Exports', 'WDI-Urban Growth']

    labels = ['GNI per capita', 'Life Expectancy', 'Primary Enrollment', 'Secondary Enrollment',
              'Electric Power', 'Mortality Rate', 'Mobile Subs',
              'Pop Density', 'Urban Growth', 'GDP Growth']

    # Different markers for each line
    markers = ['o', 's', '^', 'D', 'v', 'p', '*', 'h', 'X', 'P', '<', '>', 'd', 'H']

    ph_data = None
    for name in ['Philippines', 'Philippines, the', 'The Philippines']:
        try:
            ph_data = df_final.loc[(name, slice(None)), wdi_cols]
            break
        except KeyError:
            continue

    if ph_data is None:
        raise KeyError("Philippines not found in dataset")

    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 8))

    for idx, (col, label) in enumerate(zip(wdi_cols, labels)):
        years = ph_data.index.get_level_values('Year')
        # Normalize each indicator to 0-1 for better comparison
        values = ph_data[col].values
        col_min = 0
        col_max = np.nanmax(values)

        if col_max > col_min:
            normalized = (values - col_min) / (col_max - col_min)
        else:
            normalized = np.full_like(values, 0.5)

        ax.plot(years, normalized, marker=markers[idx], label=label, linewidth=2, markersize=8)

    ax.set_xlabel('Year')
    ax.set_ylabel('Normalized Score (0-1)')
    ax.set_title('World Development Indicators Trends - Philippines (2015-2024, Normalized)',
                 fontsize=14, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 1)

    if ax is None:
        plt.tight_layout()
        return fig
    return ax


def create_combined_dashboard(df_final):
    """
    Creates a complete dashboard with all charts in combined rows
    """
    fig = plt.figure(figsize=(24, 36))
    gs = fig.add_gridspec(6, 2, hspace=0.3, wspace=0.3)

    # Row 1: Charts 1 and 2
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # Row 2: Charts 3 and 4
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    # Row 3: Charts 5 and 6
    ax5 = fig.add_subplot(gs[2, 0])
    ax6 = fig.add_subplot(gs[2, 1])

    # Row 4: Charts 7 and 8
    ax7 = fig.add_subplot(gs[3, 0])
    ax8 = fig.add_subplot(gs[3, 1])

    # Row 5: Charts 9 and 10
    ax9 = fig.add_subplot(gs[4, :])

    # Row 6: Charts 11 and 12
    ax11 = fig.add_subplot(gs[5, 0])
    ax12 = fig.add_subplot(gs[5, 1])

    plt.suptitle('Comprehensive Data Analysis Dashboard', fontsize=20, fontweight='bold', y=0.995)

    return fig


def plot_env_heatmap_2024(df_final, top_n=20):
    """
    Chart 10: Environment 2024 (Heatmap)
    Shows top countries with key ENV indicators
    """
    # Key WDI indicators
    env_cols = ['ENV-Biodiversity & Habitat', 'ENV-Forests', 'ENV-Fisheries',
                'ENV-Air Pollution', 'ENV-Agriculture', 'ENV-Water Resources',
                'ENV-Air Quality', 'ENV-Sanitation & Drinking Water',
                'ENV-Solid Waste', 'ENV-Climate Change Mitigation',
                'ENV-Heavy Metals']

    # Readable labels
    labels = ['Biodiversity & Habitat', 'Forests', 'Fisheries',
              'Air Pollution', 'Agriculture', 'Water Resources',
              'Air Quality', 'Sanitation & Drinking Water',
              'Solid Waste', 'Climate Change Mitigation',
              'Heavy Metals']

    df_2024 = df_final.xs(2024, level='Year').copy()

    # Get top countries by Life evaluation
    top_countries = df_2024.nlargest(top_n, 'WHI-Life evaluation').index.tolist()

    # Extract ENV data
    env_data = df_2024.loc[top_countries, env_cols].copy()

    # Standardize the data
    scaler = StandardScaler()
    env_normalized = pd.DataFrame(
        scaler.fit_transform(env_data),
        index=env_data.index,
        columns=labels
    )

    fig, ax = plt.subplots(figsize=(22, 10))
    sns.heatmap(env_normalized, cmap='RdYlGn', center=0,
                cbar_kws={'label': 'Standardized Score'},
                ax=ax, linewidths=0.5)
    ax.set_title(f'Environment Performance Index - Top {top_n} Countries (2024)\n'
                 f'Standardized Score',
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('Indicators')
    ax.set_ylabel('Countries')
    plt.tight_layout()
    return fig


def plot_env_faceted_trend(df_final, countries=None):
    """
    Chart 10:Environment Index 2015 to 2024 (Faceted Line Chart)
    Shows trends of key WDI indicators over time
    """
    # Key WDI indicators
    env_cols = ['ENV-Biodiversity & Habitat', 'ENV-Forests',
                'ENV-Air Pollution', 'ENV-Air Quality',
                'ENV-Sanitation & Drinking Water',
                'ENV-Climate Change Mitigation']

    # Readable labels
    labels = ['Biodiversity & Habitat', 'Forests',
              'Air Pollution', 'Air Quality',
              'Sanitation & Drinking Water',
              'Climate Change Mitigation']

    # If no countries specified, get top 5 by Life evaluation in 2024
    if countries is None:
        df_2024 = df_final.xs(2024, level='Year')
        countries = df_2024.nlargest(5, 'Life evaluation').index.tolist()
        # Add Philippines if not in top 5
        ph_names = ['Philippines', 'Philippines, the', 'The Philippines']
        ph_in_list = any(ph in countries for ph in ph_names)
        if not ph_in_list:
            for ph in ph_names:
                if ph in df_final.index.get_level_values('Country'):
                    countries.append(ph)
                    break

    fig, axes = plt.subplots(2, 3, figsize=(22, 10))
    axes = axes.flatten()

    for idx, (col, label) in enumerate(zip(env_cols, labels)):
        ax = axes[idx]

        for country in countries:
            try:
                country_data = df_final.loc[(country, slice(None)), col]
                years = country_data.index.get_level_values('Year')
                ax.plot(years, country_data.values, marker='o', label=country, linewidth=2)
            except KeyError:
                continue

        ax.set_xlabel('Year')
        ax.set_ylabel(label)
        ax.set_title(label, fontweight='bold')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle('Environment Performance Index Trends (2015-2024)',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_pc_loadings(pca, X, start_pc=1, end_pc=10, top_k=10):
    """
    Plot top feature loadings for a range of principal components.

    Parameters:
    -----------
    pca : PCA object
        Fitted PCA model
    X : DataFrame
        Feature data with column names
    start_pc : int, default=1
        Starting PC number (1-indexed)
    end_pc : int, default=10
        Ending PC number (1-indexed, inclusive)
    top_k : int, default=10
        Number of top features to display per plot
    """
    # Get the loadings for all components
    w = pca.components_

    # Convert to 0-indexed
    start_idx = start_pc - 1
    end_idx = end_pc

    # Number of components to plot
    n_plot = end_idx - start_idx

    # Create subplots - 1 row, N columns
    fig, axes = plt.subplots(1, n_plot, figsize=(14, 8))

    # Handle case where there's only 1 component
    if n_plot == 1:
        axes = [axes]

    for i, pc_idx in enumerate(range(start_idx, end_idx)):
        ax = axes[i]

        # Get loadings for this component
        component_loadings = w[pc_idx, :]

        # Create a series with feature names and their loadings
        feature_importance = pd.Series(component_loadings, index=X.columns)

        # Sort by absolute value (descending) to get most important features
        sorted_features = feature_importance.abs().sort_values(ascending=False)

        # Take only top K features
        sorted_features = sorted_features.head(top_k)

        # Get the actual coefficient values in sorted order
        coefficients = [feature_importance[feature] for feature in sorted_features.index]

        # Create y-positions (rank from top to bottom)
        y_pos = np.arange(len(sorted_features))

        # Create horizontal bars
        bars = ax.barh(y_pos, coefficients, color=['red' if c < 0 else 'green' for c in coefficients], alpha=0.6)

        # Add feature names centered at x=0
        for j, feature in enumerate(sorted_features.index):
            ax.text(0, j, feature, va='center', ha='center', fontsize=8, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='none', alpha=0.8))

        # Customize the plot
        ax.set_yticks(y_pos)
        ax.set_yticklabels(range(1, len(sorted_features) + 1))  # Rank numbers
        ax.set_xlabel('Coefficient Value', fontsize=10)
        ax.set_ylabel('Rank', fontsize=10)
        ax.set_title(f'PC{pc_idx+1}\n(Var: {pca.explained_variance_ratio_[pc_idx]:.1%})',
                     fontsize=11, fontweight='bold')
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        ax.grid(axis='x', alpha=0.3)
        ax.invert_yaxis()  # Rank 1 at top

    plt.tight_layout()
    plt.show()


def plot_top_features_correlation(X_years, pca_objects, year, component_k, top_n=10):
    """
    Plot correlation heatmap of top N features for a given principal component.

    Parameters:
    -----------
    X_years : dict
        Dictionary of DataFrames with years as keys
    pca_objects : dict
        Dictionary of fitted PCA objects with years as keys
    year : int
        Year to analyze (e.g., 2018, 2021, 2024)
    component_k : int
        Principal component number (1-indexed, e.g., 1 for PC1)
    top_n : int
        Number of top features to include in correlation plot
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Get the data and PCA object for the specified year
    dataset = X_years[year]
    pca = pca_objects[year]

    # Get loadings for the specified component (convert to 0-indexed)
    component_idx = component_k - 1
    component_loadings = pca.components_[component_idx, :]

    # Create a series with feature names and their absolute loadings
    feature_importance = pd.Series(
        np.abs(component_loadings),
        index=dataset.columns
    ).sort_values(ascending=False)

    # Get top N features
    top_features = feature_importance.head(top_n).index.tolist()

    # Extract the subset of data with only top features
    data_subset = dataset[top_features]

    # Calculate correlation matrix
    correlation_matrix = data_subset.corr()

    # Create the plot
    plt.figure(figsize=(14, 12))
    sns.heatmap(
        correlation_matrix,
        annot=False,
        fmt='.2f',
        cmap='coolwarm',
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={'label': 'Correlation'}
    )
    plt.title(f'Correlation Heatmap: Top {top_n} Features in PC{component_k} ({year})')
    plt.tight_layout()
    plt.show()

    # Print the top features with their loadings
    print(f"\nTop {top_n} features for PC{component_k} in {year}:")
    for i, feature in enumerate(top_features, 1):
        loading = component_loadings[dataset.columns.get_loc(feature)]
        print(f"{i}. {feature}: {loading:.4f}")


def plot_biplot(countries_in_pc_space, pca, X, Y, pc_x=1, pc_y=2, top_k=10, vector_scale=1.0):
    """
    Create a biplot showing countries as points and top features as vectors.

    Parameters:
    -----------
    countries_in_pc_space : DataFrame
        Countries projected into PC space with 'Country' column
    pca : PCA object
        Fitted PCA model
    X : DataFrame
        Feature data with column names
    Y : Series/array
        Life evaluation scores for coloring points
    pc_x : int, default=1
        Principal component for x-axis (1-indexed)
    pc_y : int, default=2
        Principal component for y-axis (1-indexed)
    top_k : int, default=10
        Number of top feature vectors to display
    vector_scale : float, default=1.0
        Scaling factor for vector lengths (adjust for visibility)
    """
    col_x = f"PC{pc_x}"
    col_y = f"PC{pc_y}"
    pc_x_idx = pc_x - 1
    pc_y_idx = pc_y - 1

    fig, ax = plt.subplots(figsize=(14, 8))

    # Plot country points
    scatter = ax.scatter(
        countries_in_pc_space[col_x],
        countries_in_pc_space[col_y],
        alpha=0.6,
        s=100,
        c=Y.values,
        cmap='RdYlGn'
    )

    # Add country labels
    for idx, row in countries_in_pc_space.iterrows():
        annotation = ax.annotate(
            row['Country'],
            (row[col_x], row[col_y]),
            fontsize=8,
            alpha=0.7,
            xytext=(5, 5),
            textcoords='offset points'
        )

        # Highlight Philippines
        if row['Country'] == 'Philippines':
            annotation.set_bbox(dict(boxstyle='round,pad=0.5',
                                     edgecolor='red',
                                     facecolor='none',
                                     linewidth=2))

    # Get loadings for the two selected PCs
    loadings_x = pca.components_[pc_x_idx, :]
    loadings_y = pca.components_[pc_y_idx, :]

    # Calculate combined importance (sum of absolute loadings on both PCs)
    combined_importance = np.abs(loadings_x) + np.abs(loadings_y)
    top_feature_indices = np.argsort(combined_importance)[-top_k:]

    # Plot feature vectors
    for idx in top_feature_indices:
        feature_name = X.columns[idx]
        # Scale the vectors for visibility
        vec_x = loadings_x[idx] * vector_scale
        vec_y = loadings_y[idx] * vector_scale

        # Draw arrow
        ax.arrow(0, 0, vec_x, vec_y,
                 head_width=0.05, head_length=0.05,
                 fc='blue', ec='blue', alpha=0.6, linewidth=2)

        # Add feature label at the end of arrow
        ax.text(vec_x * 1.15, vec_y * 1.15, feature_name,
                fontsize=9, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow',
                          edgecolor='blue', alpha=0.7))

    ax.set_xlabel(f'{col_x} ({pca.explained_variance_ratio_[pc_x_idx]:.1%} variance)', fontsize=12)
    ax.set_ylabel(f'{col_y} ({pca.explained_variance_ratio_[pc_y_idx]:.1%} variance)', fontsize=12)
    ax.set_title(f'Biplot: Countries and Top {top_k} Features in {col_x}-{col_y} Space',
                 fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax.axvline(x=0, color='k', linestyle='--', alpha=0.3)

    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Life Evaluation Score', rotation=270, labelpad=20)

    plt.tight_layout()
    plt.show()


def plot_feature_importance_comparison(models_dict, X, hptuner, exclude_models=None,
                                       figsize=(16, 8), top_n_features=None):
    """
    Visualize feature importances/coefficients across multiple regression models.

    Parameters:
    -----------
    models_dict : dict
        Dictionary with model names as keys and result dictionaries as values.
        Each result dict should contain 'model' and 'test_score' keys.
    X : pd.DataFrame or array-like
        Feature data (used to extract feature names)
    hptuner : object
        Hyperparameter tuner object with get_feature_coefficients() method
    exclude_models : list, optional
        List of model names to exclude (e.g., ["k-NN", "SVR"])
        Default: ["k-NN", "SVR"]
    figsize : tuple, optional
        Figure size (width, height). Default: (16, 8)
    top_n_features : int, optional
        Show only top N features by average absolute coefficient.
        Default: None (show all features)

    Returns:
    --------
    fig, (ax1, ax2) : matplotlib figure and axes objects
    """
    if exclude_models is None:
        exclude_models = ["k-NN", "SVR"]

    # Filter models that have feature coefficients
    models_with_features = {name: result for name, result in models_dict.items()
                            if name not in exclude_models}

    if not models_with_features:
        raise ValueError("No models with feature coefficients found")

    # Get all unique features across all models
    all_features = set()
    for name, result in models_with_features.items():
        features_coeffs = hptuner.get_feature_coefficients(X, result['model'])
        all_features.update([feat for feat, _ in features_coeffs])

    all_features = sorted(all_features)

    # Create coefficient matrix: rows = features, columns = models
    coef_matrix = []
    model_names = list(models_with_features.keys())
    test_scores = [models_with_features[name]['test_score'] for name in model_names]

    for feature in all_features:
        feature_coefs = []
        for name in model_names:
            features_coeffs = dict(hptuner.get_feature_coefficients(X, models_with_features[name]['model']))
            feature_coefs.append(features_coeffs.get(feature, 0))
        coef_matrix.append(feature_coefs)

    coef_matrix = np.array(coef_matrix)

    # Filter top N features if specified
    if top_n_features is not None and top_n_features < len(all_features):
        avg_abs_coefs = np.mean(np.abs(coef_matrix), axis=1)
        top_indices = np.argsort(avg_abs_coefs)[-top_n_features:][::-1]
        coef_matrix = coef_matrix[top_indices]
        all_features = [all_features[i] for i in top_indices]

    # Create the plot
    fig, ax1 = plt.subplots(figsize=figsize)

    # Set up x-axis positions
    x = np.arange(len(all_features))
    width = 0.8 / len(model_names)  # Width of each bar

    # Plot bars for each model
    colors = plt.cm.tab10(np.linspace(0, 1, len(model_names)))
    for i, (name, color) in enumerate(zip(model_names, colors)):
        offset = (i - len(model_names)/2 + 0.5) * width
        ax1.bar(x + offset, coef_matrix[:, i], width, label=name, color=color, alpha=0.8)

    # Configure left y-axis (coefficients)
    ax1.set_xlabel('Features', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Coefficient Value', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(all_features, rotation=45, ha='right')
    ax1.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.legend(loc='upper left', fontsize=9)

    # Create right y-axis for R² scores
    ax2 = ax1.twinx()

    # Add R² values as horizontal lines with labels
    for i, (name, score, color) in enumerate(zip(model_names, test_scores, colors)):
        # Plot horizontal line at the model's R² score
        ax2.axhline(y=score, color=color, linestyle=':', alpha=0.5, linewidth=1)
        # Add label at the right edge
        ax2.text(len(all_features) - 0.5, score, f'{name}: {score:.3f}',
                 fontsize=8, va='center', ha='left', color=color,
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor=color))

    ax2.set_ylabel('Test R² Score', fontsize=12, fontweight='bold', color='red')
    ax2.tick_params(axis='y', labelcolor='red')

    # Set y-axis limits with padding
    score_range = max(test_scores) - min(test_scores)
    padding = max(0.05, score_range * 0.1)
    ax2.set_ylim([min(test_scores) - padding, max(test_scores) + padding])

    plt.title('Feature Coefficients by Model with Test R² Scores',
              fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()

    return fig, (ax1, ax2)


def plot_pca_feature_tracking(pca_objects, feature_names, years,
                              reference_year, pc_number=1, top_k=10,
                              figsize=(12, 8)):
    """
    Track and plot how top-k features from a reference year's PC evolve across years.

    Parameters:
    -----------
    pca_objects : dict
        Dictionary with years as keys and fitted PCA objects as values
    feature_names : list or Index
        Names of the original features
    years : list
        List of years to track (in chronological order)
    reference_year : int or str
        Year to use for identifying top-k features
    pc_number : int, default=1
        Which principal component to analyze (1-indexed)
    top_k : int, default=10
        Number of top features to track
    figsize : tuple, default=(12, 8)
        Figure size (width, height)

    Returns:
    --------
    fig, ax : matplotlib figure and axis objects
    tracked_features : list
        Names of the features being tracked
    """
    # Get the reference PC loadings
    pc_idx = pc_number - 1  # Convert to 0-indexed
    reference_pca = pca_objects[reference_year]
    reference_loadings = reference_pca.components_[pc_idx]

    # Get top-k features by absolute weight in reference year
    feature_weights = [
        (feature_names[i], abs(reference_loadings[i]), i)
        for i in range(len(feature_names))
    ]
    feature_weights.sort(key=lambda x: x[1], reverse=True)
    top_features = [(name, idx) for name, _, idx in feature_weights[:top_k]]
    tracked_features = [name for name, _ in top_features]

    # Collect weights across all years for these features
    weights_over_time = {feat: [] for feat, _ in top_features}
    variance_explained = []

    for year in years:
        pca = pca_objects[year]
        loadings = pca.components_[pc_idx]

        for feat_name, feat_idx in top_features:
            weights_over_time[feat_name].append(loadings[feat_idx])

        # Collect variance explained for this PC
        variance_explained.append(pca.explained_variance_ratio_[pc_idx] * 100)

    # Create the plot
    fig, ax = plt.subplots(figsize=figsize)

    # Define different markers for variety
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h', 'H', '+', 'x', 'd']

    # Plot each feature with a different marker
    for i, feat_name in enumerate(tracked_features):
        marker = markers[i % len(markers)]  # Cycle through markers if more features than markers
        ax.plot(years, weights_over_time[feat_name],
                marker=marker, linewidth=2, markersize=8,
                label=feat_name, alpha=0.7)

    # Formatting for primary y-axis
    ax.axhline(y=0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    ax.set_xlabel('Year', fontsize=12, fontweight='bold')
    ax.set_ylabel(f'PC{pc_number} Loading Weight', fontsize=12, fontweight='bold')
    ax.set_title(f'Top {top_k} Features from {reference_year} PC{pc_number} Tracked Across Years',
                 fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(bbox_to_anchor=(1.15, 1), loc='upper left',
              fontsize=10, framealpha=0.9, title='Features')

    # Set x-axis to show all years
    ax.set_xticks(years)

    # Create secondary y-axis for variance explained
    ax2 = ax.twinx()
    ax2.plot(years, variance_explained,
             color='red', linewidth=3, marker='D', markersize=10,
             linestyle='--', alpha=0.6, label='Variance Explained')
    ax2.set_ylabel('Variance Explained (%)', fontsize=12, fontweight='bold', color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    ax2.legend(loc='upper right', fontsize=10, framealpha=0.9)

    plt.tight_layout()

    return fig, ax, tracked_features
