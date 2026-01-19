"""
Statistical analysis and correlation utilities for Instagram analytics
"""
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class InstagramStatisticalAnalyzer:
    """Handles statistical analysis of Instagram data"""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.numeric_columns = ['likes', 'comments', 'shares', 'saves', 'reach', 'impressions', 'engagement_rate']
        self.numeric_columns = [col for col in self.numeric_columns if col in self.df.columns]
        
    def basic_statistics(self) -> Dict:
        """Calculate basic statistics for all numeric columns"""
        stats_dict = {}
        
        for col in self.numeric_columns:
            if col in self.df.columns:
                stats_dict[col] = {
                    'count': int(self.df[col].count()),
                    'mean': float(self.df[col].mean()),
                    'median': float(self.df[col].median()),
                    'std': float(self.df[col].std()),
                    'min': float(self.df[col].min()),
                    'max': float(self.df[col].max()),
                    'q25': float(self.df[col].quantile(0.25)),
                    'q75': float(self.df[col].quantile(0.75)),
                    'skewness': float(self.df[col].skew()),
                    'kurtosis': float(self.df[col].kurtosis())
                }
        
        return stats_dict
    
    def correlation_analysis(self) -> Dict:
        """Perform correlation analysis between variables"""
        if len(self.numeric_columns) < 2:
            return {"error": "Need at least 2 numeric columns for correlation analysis"}
        
        # Pearson correlation
        pearson_corr = self.df[self.numeric_columns].corr(method='pearson')
        
        # Spearman correlation
        spearman_corr = self.df[self.numeric_columns].corr(method='spearman')
        
        # Find significant correlations
        significant_correlations = []
        for i in range(len(self.numeric_columns)):
            for j in range(i+1, len(self.numeric_columns)):
                col1, col2 = self.numeric_columns[i], self.numeric_columns[j]
                pearson_r = pearson_corr.loc[col1, col2]
                spearman_r = spearman_corr.loc[col1, col2]
                
                # Calculate p-value
                n = len(self.df)
                t_stat = pearson_r * np.sqrt((n-2) / (1 - pearson_r**2))
                p_value = 2 * (1 - stats.t.cdf(abs(t_stat), n-2))
                
                if abs(pearson_r) > 0.3 and p_value < 0.05:  # Significant correlation
                    significant_correlations.append({
                        'variable1': col1,
                        'variable2': col2,
                        'pearson_r': float(pearson_r),
                        'spearman_r': float(spearman_r),
                        'p_value': float(p_value),
                        'strength': self._interpret_correlation(abs(pearson_r))
                    })
        
        return {
            'pearson_correlation': pearson_corr.to_dict(),
            'spearman_correlation': spearman_corr.to_dict(),
            'significant_correlations': significant_correlations
        }
    
    def _interpret_correlation(self, r: float) -> str:
        """Interpret correlation strength"""
        if r < 0.1:
            return "negligible"
        elif r < 0.3:
            return "weak"
        elif r < 0.5:
            return "moderate"
        elif r < 0.7:
            return "strong"
        else:
            return "very strong"
    
    def engagement_analysis(self) -> Dict:
        """Detailed engagement analysis"""
        if 'engagement_rate' not in self.df.columns:
            return {"error": "engagement_rate column not found"}
        
        engagement_stats = {
            'overall': {
                'mean': float(self.df['engagement_rate'].mean()),
                'median': float(self.df['engagement_rate'].median()),
                'std': float(self.df['engagement_rate'].std()),
                'min': float(self.df['engagement_rate'].min()),
                'max': float(self.df['engagement_rate'].max())
            },
            'distribution': self._analyze_distribution(self.df['engagement_rate']),
            'outliers': self._detect_outliers(self.df['engagement_rate']),
            'percentiles': {
                f'p{p}': float(self.df['engagement_rate'].quantile(p/100))
                for p in [10, 25, 50, 75, 90, 95, 99]
            }
        }
        
        # Engagement by content type
        if 'type' in self.df.columns:
            engagement_by_type = {}
            for content_type in self.df['type'].unique():
                type_data = self.df[self.df['type'] == content_type]['engagement_rate']
                engagement_by_type[content_type] = {
                    'mean': float(type_data.mean()),
                    'median': float(type_data.median()),
                    'std': float(type_data.std()),
                    'count': int(len(type_data))
                }
            engagement_stats['by_content_type'] = engagement_by_type
        
        return engagement_stats
    
    def _analyze_distribution(self, series: pd.Series) -> Dict:
        """Analyze distribution characteristics"""
        # Normality test
        shapiro_stat, shapiro_p = stats.shapiro(series.sample(min(5000, len(series))))
        
        return {
            'is_normal': shapiro_p > 0.05,
            'shapiro_wilk_stat': float(shapiro_stat),
            'shapiro_p_value': float(shapiro_p),
            'distribution_type': 'normal' if shapiro_p > 0.05 else 'non-normal'
        }
    
    def _detect_outliers(self, series: pd.Series, method: str = 'iqr') -> Dict:
        """Detect outliers using specified method"""
        if method == 'iqr':
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = series[(series < lower_bound) | (series > upper_bound)]
            
            return {
                'method': 'iqr',
                'lower_bound': float(lower_bound),
                'upper_bound': float(upper_bound),
                'outlier_count': int(len(outliers)),
                'outlier_percentage': float(len(outliers) / len(series) * 100),
                'outlier_values': outliers.tolist()[:20]  # First 20 outliers
            }
        
        elif method == 'zscore':
            z_scores = np.abs(stats.zscore(series))
            outliers = series[z_scores > 3]
            
            return {
                'method': 'zscore',
                'threshold': 3,
                'outlier_count': int(len(outliers)),
                'outlier_percentage': float(len(outliers) / len(series) * 100),
                'outlier_values': outliers.tolist()[:20]
            }
    
    def performance_clustering(self, n_clusters: int = 3) -> Dict:
        """Cluster posts based on performance metrics"""
        if len(self.numeric_columns) < 2:
            return {"error": "Need at least 2 numeric columns for clustering"}
        
        # Prepare data for clustering
        cluster_data = self.df[self.numeric_columns].dropna()
        
        if len(cluster_data) < n_clusters:
            return {"error": f"Not enough data points for {n_clusters} clusters"}
        
        # Standardize data
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(cluster_data)
        
        # Perform K-means clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_labels = kmeans.fit_predict(scaled_data)
        
        # Add cluster labels to original data
        cluster_data = cluster_data.copy()
        cluster_data['cluster'] = cluster_labels
        
        # Analyze clusters
        cluster_analysis = {}
        for i in range(n_clusters):
            cluster_posts = cluster_data[cluster_data['cluster'] == i]
            cluster_analysis[f'cluster_{i}'] = {
                'size': int(len(cluster_posts)),
                'percentage': float(len(cluster_posts) / len(cluster_data) * 100),
                'characteristics': {
                    col: {
                        'mean': float(cluster_posts[col].mean()),
                        'median': float(cluster_posts[col].median()),
                        'std': float(cluster_posts[col].std())
                    } for col in self.numeric_columns
                }
            }
        
        return {
            'n_clusters': n_clusters,
            'cluster_analysis': cluster_analysis,
            'cluster_centers': kmeans.cluster_centers_.tolist(),
            'inertia': float(kmeans.inertia_)
        }
    
    def trend_analysis(self) -> Dict:
        """Analyze trends over time"""
        if 'date' not in self.df.columns:
            return {"error": "date column not found"}
        
        # Ensure date is datetime
        df_time = self.df.copy()
        df_time['date'] = pd.to_datetime(df_time['date'])
        df_time = df_time.sort_values('date')
        
        trend_analysis = {}
        
        # Analyze trends for each numeric column
        for col in self.numeric_columns:
            if col in df_time.columns:
                # Calculate trend using linear regression
                x = np.arange(len(df_time))
                y = df_time[col].values
                
                slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
                
                trend_analysis[col] = {
                    'slope': float(slope),
                    'intercept': float(intercept),
                    'r_squared': float(r_value**2),
                    'p_value': float(p_value),
                    'trend_direction': 'increasing' if slope > 0 else 'decreasing' if slope < 0 else 'stable',
                    'trend_strength': self._interpret_trend_strength(abs(r_value))
                }
        
        # Monthly trends
        if len(df_time) > 30:
            df_time['month'] = df_time['date'].dt.to_period('M')
            monthly_trends = {}
            
            for col in ['engagement_rate', 'likes', 'reach']:
                if col in df_time.columns:
                    monthly_data = df_time.groupby('month')[col].mean()
                    if len(monthly_data) > 1:
                        x = np.arange(len(monthly_data))
                        y = monthly_data.values
                        
                        slope, _, r_value, p_value, _ = stats.linregress(x, y)
                        
                        monthly_trends[col] = {
                            'slope': float(slope),
                            'r_squared': float(r_value**2),
                            'p_value': float(p_value),
                            'trend_direction': 'increasing' if slope > 0 else 'decreasing' if slope < 0 else 'stable'
                        }
            
            trend_analysis['monthly_trends'] = monthly_trends
        
        return trend_analysis
    
    def _interpret_trend_strength(self, r_squared: float) -> str:
        """Interpret trend strength based on R-squared"""
        if r_squared < 0.1:
            return "very weak"
        elif r_squared < 0.3:
            return "weak"
        elif r_squared < 0.5:
            return "moderate"
        elif r_squared < 0.7:
            return "strong"
        else:
            return "very strong"
    
    def content_performance_analysis(self) -> Dict:
        """Analyze content performance patterns"""
        analysis = {}
        
        # Performance by content type
        if 'type' in self.df.columns:
            type_performance = {}
            for content_type in self.df['type'].unique():
                type_data = self.df[self.df['type'] == content_type]
                
                type_performance[content_type] = {
                    'count': int(len(type_data)),
                    'percentage': float(len(type_data) / len(self.df) * 100),
                    'avg_engagement': float(type_data['engagement_rate'].mean()) if 'engagement_rate' in type_data.columns else None,
                    'avg_likes': float(type_data['likes'].mean()) if 'likes' in type_data.columns else None,
                    'avg_comments': float(type_data['comments'].mean()) if 'comments' in type_data.columns else None,
                    'avg_reach': float(type_data['reach'].mean()) if 'reach' in type_data.columns else None
                }
            
            analysis['by_content_type'] = type_performance
        
        # Performance by caption length
        if 'caption_length' in self.df.columns:
            # Create caption length buckets
            self.df['length_bucket'] = pd.cut(
                self.df['caption_length'],
                bins=[0, 50, 100, 200, 500, float('inf')],
                labels=['Very Short', 'Short', 'Medium', 'Long', 'Very Long']
            )
            
            length_performance = {}
            for bucket in self.df['length_bucket'].cat.categories:
                bucket_data = self.df[self.df['length_bucket'] == bucket]
                
                length_performance[str(bucket)] = {
                    'count': int(len(bucket_data)),
                    'avg_engagement': float(bucket_data['engagement_rate'].mean()) if 'engagement_rate' in bucket_data.columns else None,
                    'avg_likes': float(bucket_data['likes'].mean()) if 'likes' in bucket_data.columns else None
                }
            
            analysis['by_caption_length'] = length_performance
        
        # Performance by hashtag count
        if 'hashtag_count' in self.df.columns:
            hashtag_performance = {}
            for count in sorted(self.df['hashtag_count'].unique()):
                count_data = self.df[self.df['hashtag_count'] == count]
                
                hashtag_performance[str(count)] = {
                    'count': int(len(count_data)),
                    'avg_engagement': float(count_data['engagement_rate'].mean()) if 'engagement_rate' in count_data.columns else None,
                    'avg_likes': float(count_data['likes'].mean()) if 'likes' in count_data.columns else None
                }
            
            analysis['by_hashtag_count'] = hashtag_performance
        
        return analysis
    
    def statistical_summary(self) -> Dict:
        """Generate comprehensive statistical summary"""
        return {
            'basic_statistics': self.basic_statistics(),
            'correlation_analysis': self.correlation_analysis(),
            'engagement_analysis': self.engagement_analysis(),
            'trend_analysis': self.trend_analysis(),
            'content_performance_analysis': self.content_performance_analysis(),
            'data_quality': {
                'total_records': int(len(self.df)),
                'numeric_columns': self.numeric_columns,
                'missing_values': self.df[self.numeric_columns].isnull().sum().to_dict(),
                'data_types': self.df[self.numeric_columns].dtypes.to_dict()
            }
        }

# Convenience functions
def analyze_instagram_statistics(df: pd.DataFrame) -> Dict:
    """Perform comprehensive statistical analysis"""
    analyzer = InstagramStatisticalAnalyzer(df)
    return analyzer.statistical_summary()

def calculate_correlation_matrix(df: pd.DataFrame, method: str = 'pearson') -> pd.DataFrame:
    """Calculate correlation matrix"""
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    return df[numeric_columns].corr(method=method)

def detect_performance_outliers(df: pd.DataFrame, metric: str = 'engagement_rate') -> Dict:
    """Detect outliers in performance metrics"""
    if metric not in df.columns:
        return {"error": f"Column '{metric}' not found"}
    
    analyzer = InstagramStatisticalAnalyzer(df)
    return analyzer._detect_outliers(df[metric])

def cluster_content_performance(df: pd.DataFrame, n_clusters: int = 3) -> Dict:
    """Cluster content based on performance"""
    analyzer = InstagramStatisticalAnalyzer(df)
    return analyzer.performance_clustering(n_clusters)