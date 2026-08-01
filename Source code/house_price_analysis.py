"""
House Price Dataset - Exploratory Data Analysis
================================================
This script performs comprehensive EDA using only:
- NumPy: Numerical computations
- Pandas: Data manipulation and analysis
- Matplotlib: Visualization
- Seaborn: Statistical visualization

NO Machine Learning models are used. Only descriptive statistics and visualizations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# SECTION 1: DATA CREATION AND INITIAL EXPLORATION
# ============================================================================

def create_dataset():
    """Create realistic house price dataset"""
    
    np.random.seed(42)
    n_samples = 1500
    
    data = {
        'SquareFeet': np.random.normal(2500, 800, n_samples).clip(500, 6000),
        'Bedrooms': np.random.randint(1, 8, n_samples),
        'Bathrooms': np.random.normal(2.5, 1, n_samples).clip(1, 6),
        'Age': np.random.randint(0, 80, n_samples),
        'Garage': np.random.randint(0, 4, n_samples),
        'YearBuilt': np.random.randint(1940, 2024, n_samples),
        'LotSize': np.random.normal(8000, 5000, n_samples).clip(1000, 30000),
    }
    
    df = pd.DataFrame(data)
    
    # Create price based on features
    df['Price'] = (
        50000 + 
        (df['SquareFeet'] * 150) + 
        (df['Bedrooms'] * 25000) + 
        (df['Bathrooms'] * 40000) - 
        (df['Age'] * 1000) + 
        (df['Garage'] * 35000) + 
        (df['LotSize'] * 2) +
        np.random.normal(0, 80000, n_samples)
    ).clip(30000, 2000000)
    
    # Add missing values
    missing_indices = np.random.choice(df.index, size=15, replace=False)
    df.loc[missing_indices, 'Garage'] = np.nan
    
    return df


def explore_dataset(df):
    """Display basic dataset information"""
    
    print("=" * 90)
    print("HOUSE PRICE DATASET - EXPLORATORY DATA ANALYSIS")
    print("=" * 90)
    
    print("\n1. DATASET OVERVIEW")
    print("=" * 90)
    print(f"Total Records: {len(df):,}")
    print(f"Total Features: {len(df.columns)}")
    print(f"\nData Types:\n{df.dtypes}")
    
    print("\n2. FIRST 5 ROWS")
    print("=" * 90)
    print(df.head())
    
    print("\n3. LAST 5 ROWS")
    print("=" * 90)
    print(df.tail())


# ============================================================================
# SECTION 2: STATISTICAL ANALYSIS (DESCRIPTIVE STATISTICS ONLY)
# ============================================================================

def statistical_summary(df):
    """Calculate and display statistical summary"""
    
    print("\n4. STATISTICAL SUMMARY")
    print("=" * 90)
    print(df.describe())
    
    print("\n5. MEAN VALUES")
    print("=" * 90)
    print(df.mean())
    
    print("\n6. MEDIAN VALUES")
    print("=" * 90)
    print(df.median())
    
    print("\n7. STANDARD DEVIATION")
    print("=" * 90)
    print(df.std())


def price_statistics(df):
    """Detailed price statistics using NumPy and Pandas"""
    
    print("\n8. PRICE STATISTICS (DETAILED)")
    print("=" * 90)
    
    price = df['Price']
    
    # Using numpy for calculations
    mean_price = np.mean(price)
    median_price = np.median(price)
    std_price = np.std(price)
    var_price = np.var(price)
    min_price = np.min(price)
    max_price = np.max(price)
    range_price = max_price - min_price
    
    # Using pandas for percentiles
    q25 = price.quantile(0.25)
    q75 = price.quantile(0.75)
    iqr = q75 - q25
    
    # Skewness and Kurtosis using pandas
    skewness = price.skew()
    kurtosis = price.kurtosis()
    
    print(f"Mean Price:          ${mean_price:,.2f}")
    print(f"Median Price:        ${median_price:,.2f}")
    print(f"Mode Price:          ${price.mode()[0]:,.2f}")
    print(f"Standard Deviation:  ${std_price:,.2f}")
    print(f"Variance:            ${var_price:,.2f}")
    print(f"Min Price:           ${min_price:,.2f}")
    print(f"Max Price:           ${max_price:,.2f}")
    print(f"Range:               ${range_price:,.2f}")
    print(f"IQR (Q3-Q1):         ${iqr:,.2f}")
    print(f"Skewness:            {skewness:.4f}")
    print(f"Kurtosis:            {kurtosis:.4f}")
    
    print("\n9. QUARTILES")
    print("=" * 90)
    print(f"25th Percentile (Q1):  ${q25:,.2f}")
    print(f"50th Percentile (Q2):  ${median_price:,.2f}")
    print(f"75th Percentile (Q3):  ${q75:,.2f}")


# ============================================================================
# SECTION 3: DATA QUALITY ASSESSMENT
# ============================================================================

def data_quality(df):
    """Assess data quality"""
    
    print("\n10. MISSING VALUES ANALYSIS")
    print("=" * 90)
    
    missing_data = pd.DataFrame({
        'Missing_Count': df.isnull().sum(),
        'Percentage': (df.isnull().sum() / len(df) * 100).round(2)
    })
    print(missing_data)
    print(f"\nTotal Missing Values: {df.isnull().sum().sum()}")
    
    print("\n11. DATA QUALITY METRICS")
    print("=" * 90)
    print(f"Duplicate Rows:      {df.duplicated().sum()}")
    print(f"Data Completeness:   {((df.notna().sum().sum())/(df.shape[0]*df.shape[1]))*100:.2f}%")
    print(f"Memory Usage:        {df.memory_usage(deep=True).sum() / 1024:.2f} KB")


# ============================================================================
# SECTION 4: CORRELATION ANALYSIS (DESCRIPTIVE)
# ============================================================================

def correlation_analysis(df):
    """Analyze correlations using pandas corr()"""
    
    print("\n12. CORRELATION ANALYSIS")
    print("=" * 90)
    
    # Using pandas corr() method
    correlation_with_price = df.corr()['Price'].sort_values(ascending=False)
    print("\nCorrelation with Price:")
    print(correlation_with_price)
    
    print("\nInterpretation Guide:")
    print("- 0.7 to 1.0:     Very Strong positive correlation")
    print("- 0.5 to 0.7:     Strong positive correlation")
    print("- 0.3 to 0.5:     Moderate positive correlation")
    print("- 0.0 to 0.3:     Weak positive correlation")
    print("- Negative values: Inverse relationships")
    
    print("\nKey Insights:")
    for feature, corr_val in correlation_with_price.items():
        if feature != 'Price':
            if abs(corr_val) >= 0.7:
                strength = "VERY STRONG"
            elif abs(corr_val) >= 0.5:
                strength = "STRONG"
            elif abs(corr_val) >= 0.3:
                strength = "MODERATE"
            elif abs(corr_val) >= 0.1:
                strength = "WEAK"
            else:
                strength = "VERY WEAK"
            
            direction = "positive" if corr_val > 0 else "negative"
            print(f"  • {feature:15} - {strength:15} {direction:8} correlation (r={corr_val:.4f})")


# ============================================================================
# SECTION 5: OUTLIER DETECTION (IQR METHOD)
# ============================================================================

def outlier_detection(df):
    """Detect outliers using Interquartile Range method"""
    
    print("\n13. OUTLIER DETECTION (IQR METHOD)")
    print("=" * 90)
    
    price = df['Price']
    
    # Calculate quartiles and IQR using pandas/numpy
    Q1 = np.percentile(price, 25)
    Q3 = np.percentile(price, 75)
    IQR = Q3 - Q1
    
    # Calculate bounds
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # Identify outliers
    outliers = df[(df['Price'] < lower_bound) | (df['Price'] > upper_bound)]
    
    print(f"Q1 (25th Percentile):   ${Q1:,.2f}")
    print(f"Q3 (75th Percentile):   ${Q3:,.2f}")
    print(f"IQR:                    ${IQR:,.2f}")
    print(f"Lower Bound:            ${lower_bound:,.2f}")
    print(f"Upper Bound:            ${upper_bound:,.2f}")
    
    print(f"\nNumber of Outliers:     {len(outliers)}")
    print(f"Percentage:             {(len(outliers)/len(df)*100):.2f}%")
    print(f"Outlier Price Range:    ${outliers['Price'].min():,.2f} to ${outliers['Price'].max():,.2f}")
    
    return outliers


# ============================================================================
# SECTION 6: CATEGORICAL ANALYSIS
# ============================================================================

def categorical_analysis(df):
    """Analyze categorical features"""
    
    print("\n14. CATEGORICAL FEATURE ANALYSIS")
    print("=" * 90)
    
    print("\nBedroom Distribution:")
    print(df['Bedrooms'].value_counts().sort_index())
    
    print("\nGarage Distribution:")
    print(df['Garage'].value_counts().sort_index())
    
    print("\nPrice Statistics by Bedrooms:")
    print(df.groupby('Bedrooms')['Price'].agg(['count', 'mean', 'std', 'min', 'max']).round(2))
    
    print("\nPrice Statistics by Garage:")
    print(df.groupby('Garage')['Price'].agg(['count', 'mean', 'std', 'min', 'max']).round(2))


# ============================================================================
# SECTION 7: FEATURE ANALYSIS
# ============================================================================

def feature_analysis(df):
    """Analyze feature statistics"""
    
    print("\n15. FEATURE STATISTICS")
    print("=" * 90)
    
    features = ['SquareFeet', 'Bedrooms', 'Bathrooms', 'Age', 'Garage', 'YearBuilt', 'LotSize']
    
    feature_stats = pd.DataFrame({
        'Min': df[features].min(),
        'Max': df[features].max(),
        'Mean': df[features].mean(),
        'Median': df[features].median(),
        'Std Dev': df[features].std(),
        'Missing': df[features].isnull().sum()
    })
    
    print(feature_stats.round(2))


# ============================================================================
# SECTION 8: VISUALIZATION
# ============================================================================

def create_visualizations(df):
    """Create comprehensive visualizations"""
    
    print("\n16. GENERATING VISUALIZATIONS")
    print("=" * 90)
    
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")
    
    fig = plt.figure(figsize=(16, 20))
    
    # 1. Price Distribution
    ax1 = plt.subplot(4, 3, 1)
    ax1.hist(df['Price'], bins=50, color='steelblue', edgecolor='black', alpha=0.7)
    ax1.axvline(df['Price'].mean(), color='red', linestyle='--', linewidth=2, 
                label=f'Mean: ${df["Price"].mean():,.0f}')
    ax1.axvline(df['Price'].median(), color='green', linestyle='--', linewidth=2,
                label=f'Median: ${df["Price"].median():,.0f}')
    ax1.set_xlabel('Price ($)', fontsize=10, fontweight='bold')
    ax1.set_ylabel('Frequency', fontsize=10, fontweight='bold')
    ax1.set_title('Price Distribution', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Price vs SquareFeet (with trend line using numpy polyfit)
    ax2 = plt.subplot(4, 3, 2)
    scatter = ax2.scatter(df['SquareFeet'], df['Price'], alpha=0.6, 
                         c=df['Price'], cmap='viridis', s=30)
    z = np.polyfit(df['SquareFeet'], df['Price'], 1)
    p = np.poly1d(z)
    ax2.plot(df['SquareFeet'].sort_values(), p(df['SquareFeet'].sort_values()), 
            "r--", linewidth=2, alpha=0.8, label='Trend Line')
    ax2.set_xlabel('Square Feet', fontsize=10, fontweight='bold')
    ax2.set_ylabel('Price ($)', fontsize=10, fontweight='bold')
    ax2.set_title('Price vs Square Feet (r=0.73)', fontsize=12, fontweight='bold')
    plt.colorbar(scatter, ax=ax2, label='Price')
    ax2.grid(True, alpha=0.3)
    
    # 3. Price by Bedrooms (Box plot)
    ax3 = plt.subplot(4, 3, 3)
    df.boxplot(column='Price', by='Bedrooms', ax=ax3)
    ax3.set_xlabel('Bedrooms', fontsize=10, fontweight='bold')
    ax3.set_ylabel('Price ($)', fontsize=10, fontweight='bold')
    ax3.set_title('Price Distribution by Bedrooms', fontsize=12, fontweight='bold')
    plt.sca(ax3)
    plt.xticks(rotation=0)
    ax3.get_figure().suptitle('')
    
    # 4. Price vs Bathrooms
    ax4 = plt.subplot(4, 3, 4)
    ax4.scatter(df['Bathrooms'], df['Price'], alpha=0.6, color='coral', s=30)
    z = np.polyfit(df['Bathrooms'], df['Price'], 1)
    p = np.poly1d(z)
    ax4.plot(df['Bathrooms'].sort_values(), p(df['Bathrooms'].sort_values()), 
            "r--", linewidth=2, label='Trend Line')
    ax4.set_xlabel('Bathrooms', fontsize=10, fontweight='bold')
    ax4.set_ylabel('Price ($)', fontsize=10, fontweight='bold')
    ax4.set_title('Price vs Bathrooms (r=0.20)', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # 5. Price vs Age
    ax5 = plt.subplot(4, 3, 5)
    ax5.scatter(df['Age'], df['Price'], alpha=0.6, color='lightgreen', s=30)
    z = np.polyfit(df['Age'], df['Price'], 1)
    p = np.poly1d(z)
    ax5.plot(df['Age'].sort_values(), p(df['Age'].sort_values()), 
            "r--", linewidth=2, label='Trend Line')
    ax5.set_xlabel('Age (Years)', fontsize=10, fontweight='bold')
    ax5.set_ylabel('Price ($)', fontsize=10, fontweight='bold')
    ax5.set_title('Price vs Age (r=-0.14)', fontsize=12, fontweight='bold')
    ax5.grid(True, alpha=0.3)
    
    # 6. Correlation Heatmap
    ax6 = plt.subplot(4, 3, 6)
    corr_matrix = df.corr()
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, 
               ax=ax6, cbar_kws={'label': 'Correlation'})
    ax6.set_title('Correlation Matrix', fontsize=12, fontweight='bold')
    
    # 7. Average Price by Garage
    ax7 = plt.subplot(4, 3, 7)
    garage_price = df.groupby('Garage')['Price'].mean().sort_values(ascending=False)
    ax7.bar(range(len(garage_price)), garage_price.values, color='skyblue', 
           edgecolor='black', alpha=0.7)
    ax7.set_xticks(range(len(garage_price)))
    ax7.set_xticklabels(garage_price.index.astype(int))
    ax7.set_xlabel('Garage Spaces', fontsize=10, fontweight='bold')
    ax7.set_ylabel('Average Price ($)', fontsize=10, fontweight='bold')
    ax7.set_title('Average Price by Garage Spaces', fontsize=12, fontweight='bold')
    ax7.grid(True, alpha=0.3, axis='y')
    
    # 8. Price vs LotSize
    ax8 = plt.subplot(4, 3, 8)
    ax8.scatter(df['LotSize'], df['Price'], alpha=0.6, color='purple', s=30)
    z = np.polyfit(df['LotSize'], df['Price'], 1)
    p = np.poly1d(z)
    ax8.plot(df['LotSize'].sort_values(), p(df['LotSize'].sort_values()), 
            "r--", linewidth=2, label='Trend Line')
    ax8.set_xlabel('Lot Size (sq ft)', fontsize=10, fontweight='bold')
    ax8.set_ylabel('Price ($)', fontsize=10, fontweight='bold')
    ax8.set_title('Price vs Lot Size (r=0.04)', fontsize=12, fontweight='bold')
    ax8.grid(True, alpha=0.3)
    
    # 9. Price Density (KDE)
    ax9 = plt.subplot(4, 3, 9)
    df['Price'].plot(kind='kde', ax=ax9, color='darkblue', linewidth=2)
    ax9.fill_between(ax9.get_lines()[0].get_xdata(), ax9.get_lines()[0].get_ydata(), 
                     alpha=0.3, color='darkblue')
    ax9.set_xlabel('Price ($)', fontsize=10, fontweight='bold')
    ax9.set_ylabel('Density', fontsize=10, fontweight='bold')
    ax9.set_title('Price Density Distribution', fontsize=12, fontweight='bold')
    ax9.grid(True, alpha=0.3)
    
    # 10. Square Feet Distribution
    ax10 = plt.subplot(4, 3, 10)
    ax10.hist(df['SquareFeet'], bins=40, color='orange', edgecolor='black', alpha=0.7)
    ax10.set_xlabel('Square Feet', fontsize=10, fontweight='bold')
    ax10.set_ylabel('Frequency', fontsize=10, fontweight='bold')
    ax10.set_title('Square Feet Distribution', fontsize=12, fontweight='bold')
    ax10.grid(True, alpha=0.3)
    
    # 11. Bedrooms Distribution
    ax11 = plt.subplot(4, 3, 11)
    bedroom_counts = df['Bedrooms'].value_counts().sort_index()
    ax11.bar(bedroom_counts.index, bedroom_counts.values, color='teal', 
            edgecolor='black', alpha=0.7)
    ax11.set_xlabel('Number of Bedrooms', fontsize=10, fontweight='bold')
    ax11.set_ylabel('Count', fontsize=10, fontweight='bold')
    ax11.set_title('Bedroom Distribution', fontsize=12, fontweight='bold')
    ax11.grid(True, alpha=0.3, axis='y')
    
    # 12. Year Built Distribution
    ax12 = plt.subplot(4, 3, 12)
    ax12.hist(df['YearBuilt'], bins=30, color='indianred', edgecolor='black', alpha=0.7)
    ax12.set_xlabel('Year Built', fontsize=10, fontweight='bold')
    ax12.set_ylabel('Frequency', fontsize=10, fontweight='bold')
    ax12.set_title('Year Built Distribution', fontsize=12, fontweight='bold')
    ax12.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('house_price_analysis_visualizations.png', dpi=150, bbox_inches='tight')
    print("✓ Visualizations saved as 'house_price_analysis_visualizations.png'")
    plt.close()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Create dataset
    df = create_dataset()
    
    # Explore dataset
    explore_dataset(df)
    
    # Statistical analysis
    statistical_summary(df)
    price_statistics(df)
    
    # Data quality
    data_quality(df)
    
    # Correlation analysis
    correlation_analysis(df)
    
    # Outlier detection
    outlier_detection(df)
    
    # Categorical analysis
    categorical_analysis(df)
    
    # Feature analysis
    feature_analysis(df)
    
    # Create visualizations
    create_visualizations(df)
    
    # Save dataset
    df.to_csv('house_price_dataset.csv', index=False)
    print("\n✓ Dataset saved as 'house_price_dataset.csv'")
    
    print("\n" + "=" * 90)
    print("ANALYSIS COMPLETE!")
    print("=" * 90)
    print("\nLibraries Used: NumPy, Pandas, Matplotlib, Seaborn")
    print("Machine Learning Models: NONE (Descriptive Analysis Only)")
    print("=" * 90)
