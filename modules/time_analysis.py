"""
Time-based analysis utilities for Instagram analytics
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class InstagramTimeAnalyzer:
    """Handles time-based analysis for Instagram data"""
    
    def __init__(self):
        self.optimal_times_cache = {}
        
    def prepare_time_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare time-based columns for analysis"""
        if 'date' not in df.columns:
            raise ValueError("DataFrame must have 'date' column")
        
        df_time = df.copy()
        df_time['date'] = pd.to_datetime(df_time['date'])
        
        # Extract time components
        df_time['hour'] = df_time['date'].dt.hour
        df_time['day_of_week'] = df_time['date'].dt.day_name()
        df_time['day_of_week_num'] = df_time['date'].dt.dayofweek
        df_time['month'] = df_time['date'].dt.month_name()
        df_time['month_num'] = df_time['date'].dt.month
        df_time['year'] = df_time['date'].dt.year
        df_time['week'] = df_time['date'].dt.isocalendar().week
        df_time['quarter'] = df_time['date'].dt.quarter
        df_time['day_of_year'] = df_time['date'].dt.dayofyear
        
        # Create time periods
        df_time['time_period'] = df_time['hour'].apply(self._categorize_time_period)
        df_time['weekend'] = df_time['day_of_week_num'].apply(lambda x: x >= 5)
        
        return df_time
    
    def _categorize_time_period(self, hour: int) -> str:
        """Categorize hour into time periods"""
        if 5 <= hour < 12:
            return 'Morning'
        elif 12 <= hour < 17:
            return 'Afternoon'
        elif 17 <= hour < 21:
            return 'Evening'
        else:
            return 'Night'
    
    def analyze_hourly_performance(self, df: pd.DataFrame) -> Dict:
        """Analyze performance by hour of day"""
        df_time = self.prepare_time_data(df)
        
        hourly_stats = df_time.groupby('hour').agg({
            'engagement_rate': ['mean', 'median', 'std', 'count'],
            'likes': ['mean', 'sum'],
            'comments': ['mean', 'sum'],
            'shares': ['mean', 'sum'],
            'saves': ['mean', 'sum'],
            'reach': ['mean', 'sum']
        }).round(2)
        
        # Flatten column names
        hourly_stats.columns = ['_'.join(col).strip() for col in hourly_stats.columns]
        hourly_stats = hourly_stats.reset_index()
        
        # Find optimal hours
        best_hours = hourly_stats.nlargest(3, 'engagement_rate_mean')
        worst_hours = hourly_stats.nsmallest(3, 'engagement_rate_mean')
        
        # Calculate hour efficiency score
        hourly_stats['efficiency_score'] = (
            (hourly_stats['engagement_rate_mean'] / hourly_stats['engagement_rate_mean'].max() * 100) * 0.6 +
            (hourly_stats['reach_mean'] / hourly_stats['reach_mean'].max() * 100) * 0.4
        ).round(2)
        
        # Statistical significance test
        hourly_groups = [group['engagement_rate'].values for name, group in df_time.groupby('hour')]
        if len(hourly_groups) > 1:
            f_stat, p_value = stats.f_oneway(*hourly_groups)
            significant_difference = p_value < 0.05
        else:
            f_stat, p_value, significant_difference = 0, 1, False
        
        return {
            'hourly_stats': hourly_stats.to_dict('records'),
            'best_hours': best_hours[['hour', 'engagement_rate_mean']].to_dict('records'),
            'worst_hours': worst_hours[['hour', 'engagement_rate_mean']].to_dict('records'),
            'optimal_hour_range': self._find_optimal_hour_range(hourly_stats),
            'statistical_test': {
                'f_statistic': float(f_stat),
                'p_value': float(p_value),
                'significant_difference': significant_difference
            }
        }
    
    def _find_optimal_hour_range(self, hourly_stats: pd.DataFrame) -> Dict:
        """Find optimal continuous hour range"""
        if len(hourly_stats) < 3:
            return {"start": 0, "end": 0, "avg_engagement": 0}
        
        # Find 3-hour window with highest average engagement
        max_avg_engagement = 0
        best_range = {"start": 0, "end": 0, "avg_engagement": 0}
        
        for start_hour in range(0, 22):  # Up to 22 to allow 3-hour window
            end_hour = start_hour + 3
            if end_hour <= 24:
                window_data = hourly_stats[
                    (hourly_stats['hour'] >= start_hour) & 
                    (hourly_stats['hour'] < end_hour)
                ]
                
                if len(window_data) > 0:
                    avg_engagement = window_data['engagement_rate_mean'].mean()
                    if avg_engagement > max_avg_engagement:
                        max_avg_engagement = avg_engagement
                        best_range = {
                            "start": start_hour,
                            "end": end_hour,
                            "avg_engagement": float(avg_engagement)
                        }
        
        return best_range
    
    def analyze_daily_performance(self, df: pd.DataFrame) -> Dict:
        """Analyze performance by day of week"""
        df_time = self.prepare_time_data(df)
        
        # Define day order
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        
        daily_stats = df_time.groupby('day_of_week').agg({
            'engagement_rate': ['mean', 'median', 'std', 'count'],
            'likes': ['mean', 'sum'],
            'comments': ['mean', 'sum'],
            'shares': ['mean', 'sum'],
            'saves': ['mean', 'sum'],
            'reach': ['mean', 'sum']
        }).round(2)
        
        # Flatten column names
        daily_stats.columns = ['_'.join(col).strip() for col in daily_stats.columns]
        daily_stats = daily_stats.reset_index()
        
        # Sort by day order
        daily_stats['day_of_week'] = pd.Categorical(
            daily_stats['day_of_week'], 
            categories=day_order, 
            ordered=True
        )
        daily_stats = daily_stats.sort_values('day_of_week')
        
        # Find best and worst days
        best_day = daily_stats.loc[daily_stats['engagement_rate_mean'].idxmax()]
        worst_day = daily_stats.loc[daily_stats['engagement_rate_mean'].idxmin()]
        
        # Weekend vs weekday analysis
        weekend_performance = df_time[df_time['weekend'] == True]['engagement_rate'].mean()
        weekday_performance = df_time[df_time['weekend'] == False]['engagement_rate'].mean()
        
        # Statistical test
        weekend_data = df_time[df_time['weekend'] == True]['engagement_rate']
        weekday_data = df_time[df_time['weekend'] == False]['engagement_rate']
        
        if len(weekend_data) > 0 and len(weekday_data) > 0:
            t_stat, p_value = stats.ttest_ind(weekend_data, weekday_data)
            significant_difference = p_value < 0.05
        else:
            t_stat, p_value, significant_difference = 0, 1, False
        
        return {
            'daily_stats': daily_stats.to_dict('records'),
            'best_day': {
                'day': best_day['day_of_week'],
                'engagement_rate': float(best_day['engagement_rate_mean'])
            },
            'worst_day': {
                'day': worst_day['day_of_week'],
                'engagement_rate': float(worst_day['engagement_rate_mean'])
            },
            'weekend_vs_weekday': {
                'weekend_avg': float(weekend_performance),
                'weekday_avg': float(weekday_performance),
                'difference': float(weekend_performance - weekday_performance),
                'statistical_test': {
                    't_statistic': float(t_stat),
                    'p_value': float(p_value),
                    'significant_difference': significant_difference
                }
            }
        }
    
    def analyze_monthly_performance(self, df: pd.DataFrame) -> Dict:
        """Analyze performance by month"""
        df_time = self.prepare_time_data(df)
        
        # Define month order
        month_order = ['January', 'February', 'March', 'April', 'May', 'June',
                      'July', 'August', 'September', 'October', 'November', 'December']
        
        monthly_stats = df_time.groupby('month').agg({
            'engagement_rate': ['mean', 'median', 'std', 'count'],
            'likes': ['mean', 'sum'],
            'comments': ['mean', 'sum'],
            'shares': ['mean', 'sum'],
            'saves': ['mean', 'sum'],
            'reach': ['mean', 'sum']
        }).round(2)
        
        # Flatten column names
        monthly_stats.columns = ['_'.join(col).strip() for col in monthly_stats.columns]
        monthly_stats = monthly_stats.reset_index()
        
        # Sort by month order
        monthly_stats['month'] = pd.Categorical(
            monthly_stats['month'], 
            categories=month_order, 
            ordered=True
        )
        monthly_stats = monthly_stats.sort_values('month')
        
        # Find best and worst months
        best_month = monthly_stats.loc[monthly_stats['engagement_rate_mean'].idxmax()]
        worst_month = monthly_stats.loc[monthly_stats['engagement_rate_mean'].idxmin()]
        
        # Seasonal analysis
        seasonal_performance = df_time.groupby('quarter')['engagement_rate'].mean().to_dict()
        
        # Trend analysis
        monthly_trend = self._analyze_monthly_trend(df_time)
        
        return {
            'monthly_stats': monthly_stats.to_dict('records'),
            'best_month': {
                'month': best_month['month'],
                'engagement_rate': float(best_month['engagement_rate_mean'])
            },
            'worst_month': {
                'month': worst_month['month'],
                'engagement_rate': float(worst_month['engagement_rate_mean'])
            },
            'seasonal_performance': seasonal_performance,
            'monthly_trend': monthly_trend
        }
    
    def _analyze_monthly_trend(self, df_time: pd.DataFrame) -> Dict:
        """Analyze monthly trend"""
        monthly_data = df_time.groupby(df_time['date'].dt.to_period('M'))['engagement_rate'].mean()
        
        if len(monthly_data) < 3:
            return {"trend": "insufficient_data"}
        
        # Linear trend analysis
        x = np.arange(len(monthly_data))
        y = monthly_data.values
        
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
        
        trend_direction = 'increasing' if slope > 0 else 'decreasing' if slope < 0 else 'stable'
        trend_strength = 'strong' if abs(r_value) > 0.7 else 'moderate' if abs(r_value) > 0.3 else 'weak'
        
        return {
            'trend_direction': trend_direction,
            'trend_strength': trend_strength,
            'slope': float(slope),
            'r_squared': float(r_value**2),
            'p_value': float(p_value),
            'monthly_data': monthly_data.to_dict()
        }
    
    def analyze_content_timing(self, df: pd.DataFrame) -> Dict:
        """Analyze optimal timing for different content types"""
        if 'type' not in df.columns:
            return {"error": "type column not found"}
        
        df_time = self.prepare_time_data(df)
        
        content_timing_analysis = {}
        
        for content_type in df_time['type'].unique():
            type_data = df_time[df_time['type'] == content_type]
            
            # Best hours for this content type
            hourly_performance = type_data.groupby('hour')['engagement_rate'].mean()
            best_hours = hourly_performance.nlargest(3).index.tolist()
            
            # Best days for this content type
            daily_performance = type_data.groupby('day_of_week')['engagement_rate'].mean()
            best_days = daily_performance.nlargest(2).index.tolist()
            
            content_timing_analysis[content_type] = {
                'best_hours': best_hours,
                'best_days': best_days,
                'avg_engagement': float(type_data['engagement_rate'].mean()),
                'post_count': len(type_data)
            }
        
        return content_timing_analysis
    
    def create_posting_schedule(self, df: pd.DataFrame) -> Dict:
        """Create optimal posting schedule"""
        hourly_analysis = self.analyze_hourly_performance(df)
        daily_analysis = self.analyze_daily_performance(df)
        content_timing = self.analyze_content_timing(df)
        
        schedule = {
            'daily_optimal_times': [],
            'weekly_schedule': {},
            'content_specific_schedule': content_timing
        }
        
        # Daily optimal times
        best_hours = [hour['hour'] for hour in hourly_analysis['best_hours']]
        schedule['daily_optimal_times'] = best_hours
        
        # Weekly schedule
        best_days = [daily_analysis['best_day']['day']]
        if daily_analysis['weekend_vs_weekday']['weekend_avg'] > daily_analysis['weekend_vs_weekday']['weekday_avg']:
            best_days.extend(['Saturday', 'Sunday'])
        
        schedule['weekly_schedule'] = {
            'priority_days': best_days,
            'optimal_hours': best_hours,
            'avoid_hours': [hour['hour'] for hour in hourly_analysis['worst_hours']]
        }
        
        return schedule
    
    def analyze_posting_frequency(self, df: pd.DataFrame) -> Dict:
        """Analyze posting frequency and its impact on engagement"""
        df_time = self.prepare_time_data(df)
        
        # Calculate daily posting frequency
        daily_posts = df_time.groupby(df_time['date'].dt.date).size()
        
        frequency_analysis = {
            'avg_posts_per_day': float(daily_posts.mean()),
            'max_posts_per_day': int(daily_posts.max()),
            'min_posts_per_day': int(daily_posts.min()),
            'posting_days': len(daily_posts),
            'total_days_analyzed': (df_time['date'].max() - df_time['date'].min()).days + 1
        }
        
        # Analyze engagement by posting frequency
        df_time['posting_date'] = df_time['date'].dt.date
        daily_engagement = df_time.groupby('posting_date').agg({
            'engagement_rate': 'mean',
            'post_id': 'count'
        }).rename(columns={'post_id': 'posts_count'})
        
        # Categorize posting frequency
        daily_engagement['frequency_category'] = pd.cut(
            daily_engagement['posts_count'],
            bins=[0, 1, 2, 5, float('inf')],
            labels=['Low', 'Medium', 'High', 'Very High']
        )
        
        frequency_performance = daily_engagement.groupby('frequency_category')['engagement_rate'].mean().to_dict()
        
        # Find optimal posting frequency
        optimal_frequency = max(frequency_performance, key=frequency_performance.get)
        
        frequency_analysis.update({
            'frequency_performance': frequency_performance,
            'optimal_frequency': optimal_frequency,
            'frequency_recommendation': self._generate_frequency_recommendation(frequency_performance)
        })
        
        return frequency_analysis
    
    def _generate_frequency_recommendation(self, frequency_performance: Dict) -> str:
        """Generate posting frequency recommendation"""
        if not frequency_performance:
            return "Insufficient data for recommendation"
        
        best_category = max(frequency_performance, key=frequency_performance.get)
        best_performance = frequency_performance[best_category]
        
        recommendations = {
            'Low': "Consider increasing posting frequency to 1-2 posts per day",
            'Medium': "Current posting frequency is optimal",
            'High': "Maintain current posting frequency, monitor for fatigue",
            'Very High': "Consider reducing posting frequency to avoid audience fatigue"
        }
        
        return recommendations.get(best_category, "Analyze posting patterns further")
    
    def generate_time_based_insights(self, df: pd.DataFrame) -> List[Dict]:
        """Generate time-based insights and recommendations"""
        insights = []
        
        # Hourly insights
        hourly_analysis = self.analyze_hourly_performance(df)
        optimal_range = hourly_analysis['optimal_hour_range']
        
        if optimal_range['avg_engagement'] > 0:
            insights.append({
                'type': 'timing',
                'priority': 'high',
                'title': 'Optimal Posting Window',
                'description': f'Post between {optimal_range["start"]}:00-{optimal_range["end"]}:00 for {optimal_range["avg_engagement"]:.1f}% higher engagement',
                'action': f'Schedule posts during {optimal_range["start"]}:00-{optimal_range["end"]}:00 window'
            })
        
        # Daily insights
        daily_analysis = self.analyze_daily_performance(df)
        best_day = daily_analysis['best_day']
        
        insights.append({
            'type': 'timing',
            'priority': 'medium',
            'title': 'Best Posting Day',
            'description': f'{best_day["day"]} shows highest engagement at {best_day["engagement_rate"]:.1f}%',
            'action': f'Prioritize content creation for {best_day["day"]}'
        })
        
        # Weekend vs weekday insights
        weekend_comparison = daily_analysis['weekend_vs_weekday']
        if abs(weekend_comparison['difference']) > 1.0:
            better_time = 'weekend' if weekend_comparison['difference'] > 0 else 'weekday'
            insights.append({
                'type': 'timing',
                'priority': 'medium',
                'title': f'{"Weekend" if better_time == "weekend" else "Weekday"} Performance',
                'description': f'{"Weekend" if better_time == "weekend" else "Weekday"} posts perform {abs(weekend_comparison["difference"]):.1f}% better',
                'action': f'Focus more content on {better_time}s'
            })
        
        # Content timing insights
        content_timing = self.analyze_content_timing(df)
        for content_type, timing in content_timing.items():
            if isinstance(timing, dict) and 'best_hours' in timing:
                best_hours_str = ', '.join([f"{h}:00" for h in timing['best_hours']])
                insights.append({
                    'type': 'content_timing',
                    'priority': 'medium',
                    'title': f'Optimal {content_type.title()} Timing',
                    'description': f'{content_type} content performs best at {best_hours_str}',
                    'action': f'Schedule {content_type} posts for {best_hours_str}'
                })
        
        # Posting frequency insights
        frequency_analysis = self.analyze_posting_frequency(df)
        if 'frequency_recommendation' in frequency_analysis:
            insights.append({
                'type': 'frequency',
                'priority': 'low',
                'title': 'Posting Frequency Optimization',
                'description': frequency_analysis['frequency_recommendation'],
                'action': 'Adjust posting schedule based on frequency analysis'
            })
        
        return insights

# Convenience functions
def analyze_posting_times(df: pd.DataFrame) -> Dict:
    """Analyze optimal posting times"""
    analyzer = InstagramTimeAnalyzer()
    return {
        'hourly': analyzer.analyze_hourly_performance(df),
        'daily': analyzer.analyze_daily_performance(df),
        'monthly': analyzer.analyze_monthly_performance(df),
        'content_timing': analyzer.analyze_content_timing(df),
        'frequency': analyzer.analyze_posting_frequency(df)
    }

def get_optimal_posting_schedule(df: pd.DataFrame) -> Dict:
    """Get optimal posting schedule"""
    analyzer = InstagramTimeAnalyzer()
    return analyzer.create_posting_schedule(df)

def generate_timing_insights(df: pd.DataFrame) -> List[Dict]:
    """Generate time-based insights"""
    analyzer = InstagramTimeAnalyzer()
    return analyzer.generate_time_based_insights(df)