"""
KPI calculation and dashboard utilities for Instagram analytics
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

class InstagramKPIAnalyzer:
    """Handles KPI calculation and analysis for Instagram data"""
    
    def __init__(self):
        self.kpi_targets = {
            'engagement_rate': 5.0,
            'reach_per_post': 10000,
            'follower_growth_rate': 10.0,
            'content_performance_index': 70.0,
            'sentiment_score': 0.3
        }
        
    def calculate_basic_kpis(self, df: pd.DataFrame) -> Dict:
        """Calculate basic KPIs"""
        if df.empty:
            return {"error": "No data available"}
        
        kpis = {}
        
        # Basic metrics
        kpis['total_posts'] = int(len(df))
        kpis['total_likes'] = int(df['likes'].sum()) if 'likes' in df.columns else 0
        kpis['total_comments'] = int(df['comments'].sum()) if 'comments' in df.columns else 0
        kpis['total_shares'] = int(df['shares'].sum()) if 'shares' in df.columns else 0
        kpis['total_saves'] = int(df['saves'].sum()) if 'saves' in df.columns else 0
        kpis['total_reach'] = int(df['reach'].sum()) if 'reach' in df.columns else 0
        kpis['total_impressions'] = int(df['impressions'].sum()) if 'impressions' in df.columns else 0
        
        # Average metrics
        kpis['avg_likes_per_post'] = float(df['likes'].mean()) if 'likes' in df.columns else 0
        kpis['avg_comments_per_post'] = float(df['comments'].mean()) if 'comments' in df.columns else 0
        kpis['avg_shares_per_post'] = float(df['shares'].mean()) if 'shares' in df.columns else 0
        kpis['avg_saves_per_post'] = float(df['saves'].mean()) if 'saves' in df.columns else 0
        kpis['avg_reach_per_post'] = float(df['reach'].mean()) if 'reach' in df.columns else 0
        kpis['avg_impressions_per_post'] = float(df['impressions'].mean()) if 'impressions' in df.columns else 0
        
        # Engagement rate
        if 'engagement_rate' in df.columns:
            kpis['avg_engagement_rate'] = float(df['engagement_rate'].mean())
            kpis['median_engagement_rate'] = float(df['engagement_rate'].median())
            kpis['max_engagement_rate'] = float(df['engagement_rate'].max())
            kpis['min_engagement_rate'] = float(df['engagement_rate'].min())
        else:
            # Calculate engagement rate if not present
            if all(col in df.columns for col in ['likes', 'comments', 'saves', 'reach']):
                df['engagement_rate'] = ((df['likes'] + df['comments'] + df['saves']) / df['reach']) * 100
                kpis['avg_engagement_rate'] = float(df['engagement_rate'].mean())
                kpis['median_engagement_rate'] = float(df['engagement_rate'].median())
                kpis['max_engagement_rate'] = float(df['engagement_rate'].max())
                kpis['min_engagement_rate'] = float(df['engagement_rate'].min())
        
        return kpis
    
    def calculate_engagement_kpis(self, df: pd.DataFrame) -> Dict:
        """Calculate engagement-specific KPIs"""
        if df.empty:
            return {"error": "No data available"}
        
        engagement_kpis = {}
        
        # Engagement rate distribution
        if 'engagement_rate' in df.columns:
            engagement_kpis['engagement_rate_distribution'] = {
                'q10': float(df['engagement_rate'].quantile(0.1)),
                'q25': float(df['engagement_rate'].quantile(0.25)),
                'q50': float(df['engagement_rate'].quantile(0.5)),
                'q75': float(df['engagement_rate'].quantile(0.75)),
                'q90': float(df['engagement_rate'].quantile(0.9))
            }
            
            # High performing posts (top 20%)
            high_performing_threshold = df['engagement_rate'].quantile(0.8)
            high_performing_posts = df[df['engagement_rate'] >= high_performing_threshold]
            
            engagement_kpis['high_performing_posts'] = {
                'count': int(len(high_performing_posts)),
                'percentage': float(len(high_performing_posts) / len(df) * 100),
                'avg_engagement': float(high_performing_posts['engagement_rate'].mean()),
                'threshold': float(high_performing_threshold)
            }
            
            # Engagement consistency (coefficient of variation)
            if df['engagement_rate'].std() > 0:
                engagement_kpis['engagement_consistency'] = float(
                    df['engagement_rate'].std() / df['engagement_rate'].mean()
                )
            else:
                engagement_kpis['engagement_consistency'] = 0
        
        # Engagement quality metrics
        if all(col in df.columns for col in ['likes', 'comments', 'shares', 'saves']):
            total_engagement = df['likes'] + df['comments'] + df['shares'] + df['saves']
            
            engagement_kpis['engagement_breakdown'] = {
                'likes_percentage': float(df['likes'].sum() / total_engagement.sum() * 100),
                'comments_percentage': float(df['comments'].sum() / total_engagement.sum() * 100),
                'shares_percentage': float(df['shares'].sum() / total_engagement.sum() * 100),
                'saves_percentage': float(df['saves'].sum() / total_engagement.sum() * 100)
            }
            
            # Comment to like ratio
            engagement_kpis['comment_to_like_ratio'] = float(
                df['comments'].sum() / df['likes'].sum() if df['likes'].sum() > 0 else 0
            )
            
            # Save to like ratio
            engagement_kpis['save_to_like_ratio'] = float(
                df['saves'].sum() / df['likes'].sum() if df['likes'].sum() > 0 else 0
            )
        
        return engagement_kpis
    
    def calculate_growth_kpis(self, df: pd.DataFrame) -> Dict:
        """Calculate growth-related KPIs"""
        if df.empty or 'date' not in df.columns:
            return {"error": "No data or date column available"}
        
        growth_kpis = {}
        
        # Sort by date
        df_sorted = df.sort_values('date')
        
        # Follower growth
        if 'followers' in df.columns:
            initial_followers = df_sorted['followers'].iloc[0]
            final_followers = df_sorted['followers'].iloc[-1]
            
            if initial_followers > 0:
                growth_kpis['follower_growth_rate'] = float(
                    ((final_followers - initial_followers) / initial_followers) * 100
                )
            else:
                growth_kpis['follower_growth_rate'] = 0
            
            growth_kpis['follower_growth_absolute'] = int(final_followers - initial_followers)
            growth_kpis['initial_followers'] = int(initial_followers)
            growth_kpis['final_followers'] = int(final_followers)
        
        # Posting frequency growth
        df_sorted['date_only'] = pd.to_datetime(df_sorted['date']).dt.date
        posts_per_day = df_sorted.groupby('date_only').size()
        
        if len(posts_per_day) > 1:
            recent_frequency = posts_per_day.tail(7).mean()  # Last 7 days
            earlier_frequency = posts_per_day.head(7).mean()  # First 7 days
            
            if earlier_frequency > 0:
                growth_kpis['posting_frequency_growth'] = float(
                    ((recent_frequency - earlier_frequency) / earlier_frequency) * 100
                )
            else:
                growth_kpis['posting_frequency_growth'] = 0
        
        # Engagement growth over time
        if 'engagement_rate' in df.columns:
            df_sorted['month'] = pd.to_datetime(df_sorted['date']).dt.to_period('M')
            monthly_engagement = df_sorted.groupby('month')['engagement_rate'].mean()
            
            if len(monthly_engagement) > 1:
                first_month = monthly_engagement.iloc[0]
                last_month = monthly_engagement.iloc[-1]
                
                if first_month > 0:
                    growth_kpis['engagement_growth_rate'] = float(
                        ((last_month - first_month) / first_month) * 100
                    )
                else:
                    growth_kpis['engagement_growth_rate'] = 0
        
        return growth_kpis
    
    def calculate_content_performance_index(self, df: pd.DataFrame) -> Dict:
        """Calculate Content Performance Index (CPI)"""
        if df.empty:
            return {"error": "No data available"}
        
        # Define weights for different metrics
        weights = {
            'likes': 0.25,
            'comments': 0.20,
            'saves': 0.20,
            'shares': 0.15,
            'reach': 0.10,
            'engagement_rate': 0.10
        }
        
        # Normalize metrics to 0-100 scale
        normalized_metrics = {}
        
        for metric, weight in weights.items():
            if metric in df.columns:
                max_value = df[metric].max()
                if max_value > 0:
                    normalized_metrics[metric] = (df[metric] / max_value) * 100
                else:
                    normalized_metrics[metric] = pd.Series([0] * len(df))
        
        # Calculate CPI for each post
        cpi_scores = pd.Series([0] * len(df))
        
        for metric, weight in weights.items():
            if metric in normalized_metrics:
                cpi_scores += normalized_metrics[metric] * weight
        
        # Add CPI to dataframe
        df_with_cpi = df.copy()
        df_with_cpi['cpi'] = cpi_scores
        
        # Calculate CPI statistics
        cpi_stats = {
            'avg_cpi': float(cpi_scores.mean()),
            'median_cpi': float(cpi_scores.median()),
            'max_cpi': float(cpi_scores.max()),
            'min_cpi': float(cpi_scores.min()),
            'std_cpi': float(cpi_scores.std())
        }
        
        # CPI distribution
        cpi_stats['distribution'] = {
            'excellent': int(len(cpi_scores[cpi_scores >= 80])),
            'good': int(len(cpi_scores[(cpi_scores >= 60) & (cpi_scores < 80)])),
            'average': int(len(cpi_scores[(cpi_scores >= 40) & (cpi_scores < 60)])),
            'poor': int(len(cpi_scores[cpi_scores < 40]))
        }
        
        # Top performing posts by CPI
        top_cpi_posts = df_with_cpi.nlargest(5, 'cpi')
        cpi_stats['top_posts'] = top_cpi_posts[['post_id', 'cpi', 'engagement_rate', 'type']].to_dict('records')
        
        return cpi_stats
    
    def calculate_sentiment_kpis(self, df: pd.DataFrame) -> Dict:
        """Calculate sentiment-related KPIs"""
        if df.empty:
            return {"error": "No data available"}
        
        sentiment_kpis = {}
        
        if 'sentiment_score' in df.columns:
            # Overall sentiment metrics
            sentiment_kpis['avg_sentiment_score'] = float(df['sentiment_score'].mean())
            sentiment_kpis['median_sentiment_score'] = float(df['sentiment_score'].median())
            sentiment_kpis['sentiment_std'] = float(df['sentiment_score'].std())
            
            # Sentiment distribution
            if 'sentiment_label' in df.columns:
                sentiment_distribution = df['sentiment_label'].value_counts().to_dict()
                total_posts = len(df)
                
                sentiment_kpis['sentiment_distribution'] = {
                    label: {
                        'count': int(count),
                        'percentage': float(count / total_posts * 100)
                    } for label, count in sentiment_distribution.items()
                }
                
                # Positive sentiment percentage
                positive_count = sentiment_distribution.get('Positive', 0)
                sentiment_kpis['positive_sentiment_percentage'] = float(positive_count / total_posts * 100)
            
            # Sentiment vs engagement correlation
            if 'engagement_rate' in df.columns:
                correlation = df['sentiment_score'].corr(df['engagement_rate'])
                sentiment_kpis['sentiment_engagement_correlation'] = float(correlation)
        
        return sentiment_kpis
    
    def calculate_hashtag_efficiency_kpis(self, df: pd.DataFrame) -> Dict:
        """Calculate hashtag efficiency KPIs"""
        if df.empty or 'hashtags' not in df.columns:
            return {"error": "No data or hashtags column available"}
        
        hashtag_kpis = {}
        
        # Extract hashtags
        all_hashtags = []
        for _, row in df.iterrows():
            if pd.notna(row['hashtags']):
                hashtags = [h.strip() for h in str(row['hashtags']).split(',')]
                all_hashtags.extend(hashtags)
        
        if all_hashtags:
            hashtag_counts = pd.Series(all_hashtags).value_counts()
            
            hashtag_kpis['total_unique_hashtags'] = int(len(hashtag_counts))
            hashtag_kpis['total_hashtag_usage'] = int(len(all_hashtags))
            hashtag_kpis['avg_hashtags_per_post'] = float(len(all_hashtags) / len(df))
            
            # Top hashtag performance
            top_hashtag = hashtag_counts.index[0]
            top_hashtag_usage = hashtag_counts.iloc[0]
            
            hashtag_kpis['top_hashtag'] = {
                'hashtag': top_hashtag,
                'usage_count': int(top_hashtag_usage),
                'usage_percentage': float(top_hashtag_usage / len(df) * 100)
            }
            
            # Hashtag diversity (entropy)
            hashtag_probabilities = hashtag_counts / len(all_hashtags)
            hashtag_entropy = -np.sum(hashtag_probabilities * np.log2(hashtag_probabilities + 1e-10))
            hashtag_kpis['hashtag_diversity_entropy'] = float(hashtag_entropy)
        
        return hashtag_kpis
    
    def calculate_time_based_kpis(self, df: pd.DataFrame) -> Dict:
        """Calculate time-based KPIs"""
        if df.empty or 'date' not in df.columns:
            return {"error": "No data or date column available"}
        
        time_kpis = {}
        
        # Convert date to datetime
        df_time = df.copy()
        df_time['date'] = pd.to_datetime(df_time['date'])
        
        # Posting consistency
        df_time['date_only'] = df_time['date'].dt.date
        posting_days = df_time['date_only'].nunique()
        total_days = (df_time['date'].max() - df_time['date'].min()).days + 1
        
        time_kpis['posting_consistency'] = float(posting_days / total_days * 100)
        time_kpis['total_posting_days'] = int(posting_days)
        time_kpis['analysis_period_days'] = int(total_days)
        
        # Best performing day and hour
        if 'engagement_rate' in df.columns:
            df_time['day_of_week'] = df_time['date'].dt.day_name()
            df_time['hour'] = df_time['date'].dt.hour
            
            # Best day
            daily_performance = df_time.groupby('day_of_week')['engagement_rate'].mean()
            best_day = daily_performance.idxmax()
            time_kpis['best_posting_day'] = {
                'day': best_day,
                'avg_engagement': float(daily_performance.max())
            }
            
            # Best hour
            hourly_performance = df_time.groupby('hour')['engagement_rate'].mean()
            best_hour = hourly_performance.idxmax()
            time_kpis['best_posting_hour'] = {
                'hour': int(best_hour),
                'avg_engagement': float(hourly_performance.max())
            }
        
        return time_kpis
    
    def calculate_all_kpis(self, df: pd.DataFrame) -> Dict:
        """Calculate all KPIs"""
        if df.empty:
            return {"error": "No data available"}
        
        all_kpis = {}
        
        # Calculate different KPI categories
        all_kpis['basic_metrics'] = self.calculate_basic_kpis(df)
        all_kpis['engagement_metrics'] = self.calculate_engagement_kpis(df)
        all_kpis['growth_metrics'] = self.calculate_growth_kpis(df)
        all_kpis['content_performance'] = self.calculate_content_performance_index(df)
        all_kpis['sentiment_metrics'] = self.calculate_sentiment_kpis(df)
        all_kpis['hashtag_metrics'] = self.calculate_hashtag_efficiency_kpis(df)
        all_kpis['time_metrics'] = self.calculate_time_based_kpis(df)
        
        # Calculate overall performance score
        all_kpis['overall_performance_score'] = self._calculate_overall_score(all_kpis)
        
        # KPI targets and status
        all_kpis['target_analysis'] = self._analyze_kpi_targets(all_kpis)
        
        return all_kpis
    
    def _calculate_overall_score(self, kpis: Dict) -> Dict:
        """Calculate overall performance score"""
        score_components = {}
        
        # Engagement score (40% weight)
        engagement_score = 0
        if 'engagement_metrics' in kpis and 'avg_engagement_rate' in kpis['engagement_metrics']:
            er = kpis['engagement_metrics']['avg_engagement_rate']
            engagement_score = min(er / 10 * 100, 100)  # Cap at 100
        score_components['engagement_score'] = engagement_score
        
        # Growth score (25% weight)
        growth_score = 0
        if 'growth_metrics' in kpis:
            growth_items = []
            if 'follower_growth_rate' in kpis['growth_metrics']:
                growth_items.append(min(kpis['growth_metrics']['follower_growth_rate'] / 20 * 100, 100))
            if 'engagement_growth_rate' in kpis['growth_metrics']:
                growth_items.append(min(kpis['growth_metrics']['engagement_growth_rate'] / 20 * 100, 100))
            if growth_items:
                growth_score = np.mean(growth_items)
        score_components['growth_score'] = growth_score
        
        # Content quality score (20% weight)
        content_score = 0
        if 'content_performance' in kpis and 'avg_cpi' in kpis['content_performance']:
            cpi = kpis['content_performance']['avg_cpi']
            content_score = min(cpi, 100)
        score_components['content_score'] = content_score
        
        # Sentiment score (15% weight)
        sentiment_score = 0
        if 'sentiment_metrics' in kpis and 'avg_sentiment_score' in kpis['sentiment_metrics']:
            sentiment = kpis['sentiment_metrics']['avg_sentiment_score']
            sentiment_score = (sentiment + 1) * 50  # Convert -1 to 1 range to 0-100
        score_components['sentiment_score'] = sentiment_score
        
        # Calculate weighted overall score
        overall_score = (
            engagement_score * 0.4 +
            growth_score * 0.25 +
            content_score * 0.2 +
            sentiment_score * 0.15
        )
        
        return {
            'overall_score': float(overall_score),
            'components': score_components,
            'grade': self._get_performance_grade(overall_score)
        }
    
    def _get_performance_grade(self, score: float) -> str:
        """Get performance grade based on score"""
        if score >= 90:
            return 'A+'
        elif score >= 85:
            return 'A'
        elif score >= 80:
            return 'A-'
        elif score >= 75:
            return 'B+'
        elif score >= 70:
            return 'B'
        elif score >= 65:
            return 'B-'
        elif score >= 60:
            return 'C+'
        elif score >= 55:
            return 'C'
        elif score >= 50:
            return 'C-'
        elif score >= 45:
            return 'D+'
        elif score >= 40:
            return 'D'
        else:
            return 'F'
    
    def _analyze_kpi_targets(self, kpis: Dict) -> Dict:
        """Analyze KPI performance against targets"""
        target_analysis = {}
        
        # Define target comparisons
        target_comparisons = [
            ('engagement_rate', 'engagement_metrics', 'avg_engagement_rate'),
            ('reach_per_post', 'basic_metrics', 'avg_reach_per_post'),
            ('follower_growth_rate', 'growth_metrics', 'follower_growth_rate'),
            ('content_performance_index', 'content_performance', 'avg_cpi'),
            ('sentiment_score', 'sentiment_metrics', 'avg_sentiment_score')
        ]
        
        for target_name, category, metric_name in target_comparisons:
            if category in kpis and metric_name in kpis[category]:
                actual_value = kpis[category][metric_name]
                target_value = self.kpi_targets.get(target_name, 0)
                
                achievement_percentage = (actual_value / target_value) * 100 if target_value > 0 else 0
                
                target_analysis[target_name] = {
                    'target': target_value,
                    'actual': actual_value,
                    'achievement_percentage': achievement_percentage,
                    'status': 'on_target' if achievement_percentage >= 100 else 'below_target',
                    'gap': target_value - actual_value if actual_value < target_value else 0
                }
        
        # Overall target achievement
        if target_analysis:
            achievements = [item['achievement_percentage'] for item in target_analysis.values()]
            overall_achievement = np.mean(achievements)
            
            target_analysis['overall'] = {
                'achievement_percentage': overall_achievement,
                'status': 'excellent' if overall_achievement >= 120 else 'good' if overall_achievement >= 100 else 'needs_improvement'
            }
        
        return target_analysis
    
    def generate_kpi_summary(self, kpis: Dict) -> Dict:
        """Generate KPI summary for dashboard"""
        summary = {
            'key_metrics': {},
            'performance_indicators': {},
            'alerts': [],
            'recommendations': []
        }
        
        # Extract key metrics
        if 'basic_metrics' in kpis:
            basic = kpis['basic_metrics']
            summary['key_metrics'] = {
                'total_posts': basic.get('total_posts', 0),
                'avg_engagement_rate': basic.get('avg_engagement_rate', 0),
                'total_reach': basic.get('total_reach', 0),
                'avg_likes_per_post': basic.get('avg_likes_per_post', 0)
            }
        
        # Performance indicators
        if 'overall_performance_score' in kpis:
            overall = kpis['overall_performance_score']
            summary['performance_indicators'] = {
                'overall_score': overall.get('overall_score', 0),
                'grade': overall.get('grade', 'N/A'),
                'engagement_score': overall.get('components', {}).get('engagement_score', 0),
                'growth_score': overall.get('components', {}).get('growth_score', 0)
            }
        
        # Generate alerts
        if 'target_analysis' in kpis:
            targets = kpis['target_analysis']
            for metric, analysis in targets.items():
                if metric != 'overall' and analysis['status'] == 'below_target':
                    summary['alerts'].append({
                        'type': 'warning',
                        'metric': metric.replace('_', ' ').title(),
                        'message': f"{metric.replace('_', ' ').title()} is {analysis['achievement_percentage']:.1f}% of target"
                    })
        
        # Generate recommendations
        if 'engagement_metrics' in kpis:
            engagement = kpis['engagement_metrics']
            if engagement.get('avg_engagement_rate', 0) < 3.0:
                summary['recommendations'].append({
                    'priority': 'high',
                    'area': 'engagement',
                    'message': 'Focus on improving engagement rate through better content and interaction'
                })
        
        if 'growth_metrics' in kpis:
            growth = kpis['growth_metrics']
            if growth.get('follower_growth_rate', 0) < 5.0:
                summary['recommendations'].append({
                    'priority': 'medium',
                    'area': 'growth',
                    'message': 'Implement strategies to increase follower growth rate'
                })
        
        return summary

# Convenience functions
def calculate_instagram_kpis(df: pd.DataFrame) -> Dict:
    """Calculate all Instagram KPIs"""
    analyzer = InstagramKPIAnalyzer()
    return analyzer.calculate_all_kpis(df)

def get_kpi_summary(kpis: Dict) -> Dict:
    """Get KPI summary for dashboard"""
    analyzer = InstagramKPIAnalyzer()
    return analyzer.generate_kpi_summary(kpis)

def check_kpi_targets(kpis: Dict) -> Dict:
    """Check KPI performance against targets"""
    analyzer = InstagramKPIAnalyzer()
    return analyzer._analyze_kpi_targets(kpis)