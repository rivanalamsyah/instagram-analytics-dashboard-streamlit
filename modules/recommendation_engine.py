"""
Strategic recommendations engine for Instagram analytics
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import logging
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

class InstagramRecommendationEngine:
    """Generates strategic recommendations based on Instagram analytics"""
    
    def __init__(self):
        self.recommendation_rules = self._initialize_recommendation_rules()
        self.priority_weights = {
            'high': 3,
            'medium': 2,
            'low': 1
        }
        
    def _initialize_recommendation_rules(self) -> Dict:
        """Initialize recommendation rules"""
        return {
            'engagement': {
                'low_engagement': {
                    'condition': lambda kpis: kpis.get('avg_engagement_rate', 0) < 3.0,
                    'priority': 'high',
                    'title': 'Improve Engagement Rate',
                    'description_template': 'Current engagement rate ({value:.1f}%) is below industry average',
                    'action_template': 'Focus on creating more interactive content, asking questions, and using relevant hashtags'
                },
                'moderate_engagement': {
                    'condition': lambda kpis: 3.0 <= kpis.get('avg_engagement_rate', 0) < 5.0,
                    'priority': 'medium',
                    'title': 'Optimize Engagement Strategy',
                    'description_template': 'Engagement rate ({value:.1f}%) has room for improvement',
                    'action_template': 'Analyze top performing posts and replicate successful content patterns'
                },
                'high_engagement': {
                    'condition': lambda kpis: kpis.get('avg_engagement_rate', 0) >= 5.0,
                    'priority': 'low',
                    'title': 'Maintain High Engagement',
                    'description_template': 'Excellent engagement rate ({value:.1f}%) - keep up the good work!',
                    'action_template': 'Continue current strategy while monitoring for changes in audience behavior'
                }
            },
            'growth': {
                'low_growth': {
                    'condition': lambda kpis: kpis.get('follower_growth_rate', 0) < 5.0,
                    'priority': 'high',
                    'title': 'Accelerate Follower Growth',
                    'description_template': 'Follower growth rate ({value:.1f}%) is below target',
                    'action_template': 'Implement collaboration strategies, increase posting frequency, and optimize content for discoverability'
                },
                'moderate_growth': {
                    'condition': lambda kpis: 5.0 <= kpis.get('follower_growth_rate', 0) < 10.0,
                    'priority': 'medium',
                    'title': 'Maintain Growth Momentum',
                    'description_template': 'Steady follower growth ({value:.1f}%) - opportunities for optimization exist',
                    'action_template': 'Focus on converting engagement into followers and explore new audience segments'
                },
                'high_growth': {
                    'condition': lambda kpis: kpis.get('follower_growth_rate', 0) >= 10.0,
                    'priority': 'low',
                    'title': 'Sustain Growth Strategy',
                    'description_template': 'Excellent follower growth ({value:.1f}%) - maintain current approach',
                    'action_template': 'Scale successful strategies and explore advanced growth tactics'
                }
            },
            'content': {
                'low_cpi': {
                    'condition': lambda kpis: kpis.get('avg_cpi', 0) < 50,
                    'priority': 'high',
                    'title': 'Improve Content Quality',
                    'description_template': 'Content Performance Index ({value:.1f}) indicates room for improvement',
                    'action_template': 'Focus on higher quality visuals, better captions, and more engaging content formats'
                },
                'moderate_cpi': {
                    'condition': lambda kpis: 50 <= kpis.get('avg_cpi', 0) < 70,
                    'priority': 'medium',
                    'title': 'Optimize Content Strategy',
                    'description_template': 'Content Performance Index ({value:.1f}) shows good potential',
                    'action_template': 'Analyze top performing content and double down on successful formats'
                },
                'high_cpi': {
                    'condition': lambda kpis: kpis.get('avg_cpi', 0) >= 70,
                    'priority': 'low',
                    'title': 'Leverage Content Excellence',
                    'description_template': 'Outstanding Content Performance Index ({value:.1f})',
                    'action_template': 'Use high-performing content as templates and explore innovative formats'
                }
            },
            'sentiment': {
                'low_sentiment': {
                    'condition': lambda kpis: kpis.get('avg_sentiment_score', 0) < 0.1,
                    'priority': 'medium',
                    'title': 'Improve Content Sentiment',
                    'description_template': 'Average sentiment score ({value:.2f}) could be more positive',
                    'action_template': 'Focus on uplifting, inspiring, and positive content themes'
                },
                'moderate_sentiment': {
                    'condition': lambda kpis: 0.1 <= kpis.get('avg_sentiment_score', 0) < 0.3,
                    'priority': 'low',
                    'title': 'Maintain Positive Sentiment',
                    'description_template': 'Good sentiment score ({value:.2f}) with room for improvement',
                    'action_template': 'Continue positive messaging while addressing audience pain points'
                },
                'high_sentiment': {
                    'condition': lambda kpis: kpis.get('avg_sentiment_score', 0) >= 0.3,
                    'priority': 'low',
                    'title': 'Leverage Positive Sentiment',
                    'description_template': 'Excellent sentiment score ({value:.2f})',
                    'action_template': 'Use positive sentiment to build community and brand advocacy'
                }
            }
        }
    
    def generate_kpi_based_recommendations(self, kpis: Dict) -> List[Dict]:
        """Generate recommendations based on KPI analysis"""
        recommendations = []
        
        # Process each category of recommendations
        for category, rules in self.recommendation_rules.items():
            for rule_name, rule in rules.items():
                try:
                    # Extract relevant KPI value
                    kpi_value = self._extract_kpi_value(kpis, category)
                    
                    if kpi_value is not None and rule['condition'](kpis):
                        recommendation = {
                            'category': category,
                            'type': rule_name,
                            'priority': rule['priority'],
                            'title': rule['title'],
                            'description': rule['description_template'].format(value=kpi_value),
                            'action': rule['action_template'].format(value=kpi_value),
                            'kpi_value': kpi_value,
                            'confidence': self._calculate_confidence(kpis, category, kpi_value),
                            'expected_impact': self._estimate_impact(category, kpi_value),
                            'implementation_difficulty': self._assess_difficulty(category),
                            'time_to_results': self._estimate_time_to_results(category)
                        }
                        
                        recommendations.append(recommendation)
                        
                except Exception as e:
                    logger.error(f"Error generating recommendation for {category}.{rule_name}: {str(e)}")
                    continue
        
        # Sort recommendations by priority and confidence
        recommendations.sort(key=lambda x: (
            self.priority_weights.get(x['priority'], 1),
            x['confidence']
        ), reverse=True)
        
        return recommendations
    
    def _extract_kpi_value(self, kpis: Dict, category: str) -> Optional[float]:
        """Extract relevant KPI value for category"""
        kpi_mappings = {
            'engagement': ['engagement_metrics', 'avg_engagement_rate'],
            'growth': ['growth_metrics', 'follower_growth_rate'],
            'content': ['content_performance', 'avg_cpi'],
            'sentiment': ['sentiment_metrics', 'avg_sentiment_score']
        }
        
        if category in kpi_mappings:
            category_key, metric_key = kpi_mappings[category]
            if category_key in kpis and metric_key in kpis[category_key]:
                return kpis[category_key][metric_key]
        
        return None
    
    def _calculate_confidence(self, kpis: Dict, category: str, kpi_value: float) -> float:
        """Calculate confidence score for recommendation"""
        base_confidence = 0.7
        
        # Adjust confidence based on data quality
        if 'basic_metrics' in kpis:
            total_posts = kpis['basic_metrics'].get('total_posts', 0)
            if total_posts > 100:
                base_confidence += 0.2
            elif total_posts > 50:
                base_confidence += 0.1
            elif total_posts < 20:
                base_confidence -= 0.2
        
        # Adjust confidence based on KPI stability
        if category == 'engagement' and 'engagement_metrics' in kpis:
            consistency = kpis['engagement_metrics'].get('engagement_consistency', 1)
            if consistency < 0.5:  # Less variation = more confidence
                base_confidence += 0.1
        
        return min(max(base_confidence, 0.3), 1.0)
    
    def _estimate_impact(self, category: str, kpi_value: float) -> str:
        """Estimate potential impact of implementing recommendation"""
        impact_levels = {
            'engagement': {
                'low': '10-20% improvement in engagement rate',
                'medium': '20-40% improvement in engagement rate',
                'high': '40-60% improvement in engagement rate'
            },
            'growth': {
                'low': '5-15% increase in follower growth',
                'medium': '15-30% increase in follower growth',
                'high': '30-50% increase in follower growth'
            },
            'content': {
                'low': '5-15 point increase in CPI',
                'medium': '15-30 point increase in CPI',
                'high': '30-50 point increase in CPI'
            },
            'sentiment': {
                'low': '0.05-0.1 improvement in sentiment score',
                'medium': '0.1-0.2 improvement in sentiment score',
                'high': '0.2-0.3 improvement in sentiment score'
            }
        }
        
        # Determine impact level based on current KPI value
        if category in impact_levels:
            if kpi_value < 2:  # Very low performance
                return impact_levels[category]['high']
            elif kpi_value < 5:  # Low performance
                return impact_levels[category]['medium']
            else:
                return impact_levels[category]['low']
        
        return 'Moderate improvement expected'
    
    def _assess_difficulty(self, category: str) -> str:
        """Assess implementation difficulty"""
        difficulty_levels = {
            'engagement': 'medium',
            'growth': 'high',
            'content': 'medium',
            'sentiment': 'low'
        }
        return difficulty_levels.get(category, 'medium')
    
    def _estimate_time_to_results(self, category: str) -> str:
        """Estimate time to see results"""
        time_estimates = {
            'engagement': '2-4 weeks',
            'growth': '4-8 weeks',
            'content': '1-3 weeks',
            'sentiment': '1-2 weeks'
        }
        return time_estimates.get(category, '3-6 weeks')
    
    def generate_content_recommendations(self, df: pd.DataFrame, content_analysis: Dict) -> List[Dict]:
        """Generate content-specific recommendations"""
        recommendations = []
        
        # Hashtag recommendations
        if 'hashtag_stats' in content_analysis:
            hashtag_stats = content_analysis['hashtag_stats']
            if hashtag_stats:
                top_hashtags = hashtag_stats[:5]
                for hashtag in top_hashtags:
                    if hashtag.get('engagement_rate_mean', 0) > 5.0:
                        recommendations.append({
                            'category': 'content',
                            'type': 'hashtag_optimization',
                            'priority': 'medium',
                            'title': f'Use #{hashtag["hashtag"]} More Frequently',
                            'description': f'This hashtag has {hashtag["engagement_rate_mean"]:.1f}% average engagement rate',
                            'action': f'Include #{hashtag["hashtag"]} in relevant posts consistently',
                            'expected_impact': f'Potential {hashtag["engagement_rate_mean"]:.1f}% engagement rate',
                            'implementation_difficulty': 'low',
                            'time_to_results': '1-2 weeks'
                        })
        
        # Caption length recommendations
        if 'length_analysis' in content_analysis:
            length_analysis = content_analysis['length_analysis']
            if 'optimal_length_range' in length_analysis:
                optimal_range = length_analysis['optimal_length_range']
                recommendations.append({
                    'category': 'content',
                    'type': 'caption_optimization',
                    'priority': 'medium',
                    'title': f'Optimize Caption Length to {optimal_range}',
                    'description': f'{optimal_range} captions show highest engagement',
                    'action': f'Aim for {optimal_range.lower()} captions in future posts',
                    'expected_impact': 'Improved engagement consistency',
                    'implementation_difficulty': 'low',
                    'time_to_results': '1-2 weeks'
                })
        
        # CTA recommendations
        if 'cta_analysis' in content_analysis:
            cta_analysis = content_analysis['cta_analysis']
            if cta_analysis.get('performance_difference', 0) > 1.0:
                recommendations.append({
                    'category': 'content',
                    'type': 'cta_optimization',
                    'priority': 'high',
                    'title': 'Add More Call-to-Action Phrases',
                    'description': f'Posts with CTA have {cta_analysis["performance_difference"]:.1f}% higher engagement',
                    'action': 'Include phrases like "link in bio" or "comment below" in captions',
                    'expected_impact': f'{cta_analysis["performance_difference"]:.1f}% higher engagement',
                    'implementation_difficulty': 'low',
                    'time_to_results': '1-2 weeks'
                })
        
        return recommendations
    
    def generate_timing_recommendations(self, df: pd.DataFrame, time_analysis: Dict) -> List[Dict]:
        """Generate timing-specific recommendations"""
        recommendations = []
        
        # Optimal posting times
        if 'hourly' in time_analysis and 'optimal_hour_range' in time_analysis['hourly']:
            optimal_range = time_analysis['hourly']['optimal_hour_range']
            if optimal_range['avg_engagement'] > 0:
                recommendations.append({
                    'category': 'timing',
                    'type': 'posting_schedule',
                    'priority': 'high',
                    'title': 'Optimize Posting Schedule',
                    'description': f'Post between {optimal_range["start"]}:00-{optimal_range["end"]}:00 for {optimal_range["avg_engagement"]:.1f}% higher engagement',
                    'action': f'Schedule posts during {optimal_range["start"]}:00-{optimal_range["end"]}:00 window',
                    'expected_impact': f'{optimal_range["avg_engagement"]:.1f}% average engagement rate',
                    'implementation_difficulty': 'medium',
                    'time_to_results': '2-3 weeks'
                })
        
        # Best posting days
        if 'daily' in time_analysis and 'best_day' in time_analysis['daily']:
            best_day = time_analysis['daily']['best_day']
            recommendations.append({
                'category': 'timing',
                'type': 'day_optimization',
                'priority': 'medium',
                'title': f'Focus on {best_day["day"]} Content',
                'description': f'{best_day["day"]} shows highest engagement at {best_day["engagement_rate"]:.1f}%',
                'action': f'Prioritize important content for {best_day["day"]}',
                'expected_impact': f'{best_day["engagement_rate"]:.1f}% engagement rate',
                'implementation_difficulty': 'low',
                'time_to_results': '1-2 weeks'
            })
        
        # Content type timing
        if 'content_timing' in time_analysis:
            for content_type, timing in time_analysis['content_timing'].items():
                if isinstance(timing, dict) and 'best_hours' in timing:
                    best_hours_str = ', '.join([f"{h}:00" for h in timing['best_hours']])
                    recommendations.append({
                        'category': 'timing',
                        'type': 'content_timing',
                        'priority': 'medium',
                        'title': f'Optimal {content_type.title()} Timing',
                        'description': f'{content_type} content performs best at {best_hours_str}',
                        'action': f'Schedule {content_type} posts for {best_hours_str}',
                        'expected_impact': 'Improved content performance',
                        'implementation_difficulty': 'medium',
                        'time_to_results': '2-3 weeks'
                    })
        
        return recommendations
    
    def generate_predictive_recommendations(self, df: pd.DataFrame) -> List[Dict]:
        """Generate predictive recommendations using ML models"""
        recommendations = []
        
        if len(df) < 30:
            return recommendations  # Not enough data for predictive analysis
        
        try:
            # Prepare features for prediction
            feature_columns = ['hour', 'day_of_week_num', 'caption_length', 'hashtag_count']
            available_features = [col for col in feature_columns if col in df.columns]
            
            if len(available_features) < 2:
                return recommendations
            
            # Prepare data
            X = df[available_features].fillna(0)
            y = df['engagement_rate'].fillna(0)
            
            # Train Random Forest model
            rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
            rf_model.fit(X, y)
            
            # Get feature importance
            feature_importance = dict(zip(available_features, rf_model.feature_importances_))
            
            # Generate recommendations based on feature importance
            most_important_feature = max(feature_importance, key=feature_importance.get)
            
            if most_important_feature == 'hour':
                # Find optimal hour
                hourly_performance = df.groupby('hour')['engagement_rate'].mean()
                optimal_hour = hourly_performance.idxmax()
                
                recommendations.append({
                    'category': 'predictive',
                    'type': 'optimal_timing',
                    'priority': 'high',
                    'title': f'Post at {optimal_hour}:00 for Maximum Engagement',
                    'description': f'ML analysis shows {optimal_hour}:00 as optimal posting time',
                    'action': f'Schedule posts for {optimal_hour}:00 consistently',
                    'expected_impact': 'Predicted 15-25% engagement improvement',
                    'implementation_difficulty': 'medium',
                    'time_to_results': '2-4 weeks',
                    'confidence': 0.8
                })
            
            elif most_important_feature == 'caption_length':
                # Find optimal caption length range
                length_performance = df.groupby(pd.cut(df['caption_length'], bins=5))['engagement_rate'].mean()
                optimal_length_bin = length_performance.idxmax()
                
                recommendations.append({
                    'category': 'predictive',
                    'type': 'caption_optimization',
                    'priority': 'medium',
                    'title': 'Optimize Caption Length Based on ML Analysis',
                    'description': f'ML analysis shows optimal caption length in range: {optimal_length_bin}',
                    'action': f'Aim for caption lengths in {optimal_length_bin} range',
                    'expected_impact': 'Predicted 10-20% engagement improvement',
                    'implementation_difficulty': 'low',
                    'time_to_results': '1-3 weeks',
                    'confidence': 0.75
                })
            
            elif most_important_feature == 'hashtag_count':
                # Find optimal hashtag count
                hashtag_performance = df.groupby('hashtag_count')['engagement_rate'].mean()
                optimal_count = hashtag_performance.idxmax()
                
                recommendations.append({
                    'category': 'predictive',
                    'type': 'hashtag_optimization',
                    'priority': 'medium',
                    'title': f'Use {optimal_count} Hashtags per Post',
                    'description': f'ML analysis shows {optimal_count} hashtags as optimal',
                    'action': f'Consistently use {optimal_count} hashtags per post',
                    'expected_impact': 'Predicted 10-15% engagement improvement',
                    'implementation_difficulty': 'low',
                    'time_to_results': '1-2 weeks',
                    'confidence': 0.7
                })
            
        except Exception as e:
            logger.error(f"Error in predictive recommendations: {str(e)}")
        
        return recommendations
    
    def generate_comprehensive_recommendations(self, df: pd.DataFrame, kpis: Dict, 
                                            content_analysis: Dict, time_analysis: Dict) -> Dict:
        """Generate comprehensive recommendations"""
        all_recommendations = []
        
        # KPI-based recommendations
        kpi_recommendations = self.generate_kpi_based_recommendations(kpis)
        all_recommendations.extend(kpi_recommendations)
        
        # Content recommendations
        content_recommendations = self.generate_content_recommendations(df, content_analysis)
        all_recommendations.extend(content_recommendations)
        
        # Timing recommendations
        timing_recommendations = self.generate_timing_recommendations(df, time_analysis)
        all_recommendations.extend(timing_recommendations)
        
        # Predictive recommendations
        predictive_recommendations = self.generate_predictive_recommendations(df)
        all_recommendations.extend(predictive_recommendations)
        
        # Remove duplicates and sort
        unique_recommendations = self._remove_duplicate_recommendations(all_recommendations)
        unique_recommendations.sort(key=lambda x: (
            self.priority_weights.get(x['priority'], 1),
            x.get('confidence', 0.5)
        ), reverse=True)
        
        # Categorize recommendations
        categorized_recommendations = {
            'high_priority': [r for r in unique_recommendations if r['priority'] == 'high'],
            'medium_priority': [r for r in unique_recommendations if r['priority'] == 'medium'],
            'low_priority': [r for r in unique_recommendations if r['priority'] == 'low'],
            'all_recommendations': unique_recommendations
        }
        
        # Generate implementation plan
        implementation_plan = self._generate_implementation_plan(categorized_recommendations)
        
        # Calculate expected impact
        expected_impact = self._calculate_expected_impact(categorized_recommendations)
        
        return {
            'recommendations': categorized_recommendations,
            'implementation_plan': implementation_plan,
            'expected_impact': expected_impact,
            'summary': {
                'total_recommendations': len(unique_recommendations),
                'high_priority_count': len(categorized_recommendations['high_priority']),
                'medium_priority_count': len(categorized_recommendations['medium_priority']),
                'low_priority_count': len(categorized_recommendations['low_priority']),
                'avg_confidence': np.mean([r.get('confidence', 0.5) for r in unique_recommendations])
            }
        }
    
    def _remove_duplicate_recommendations(self, recommendations: List[Dict]) -> List[Dict]:
        """Remove duplicate recommendations"""
        seen_titles = set()
        unique_recommendations = []
        
        for rec in recommendations:
            title = rec.get('title', '')
            if title not in seen_titles:
                seen_titles.add(title)
                unique_recommendations.append(rec)
        
        return unique_recommendations
    
    def _generate_implementation_plan(self, recommendations: Dict) -> Dict:
        """Generate implementation plan"""
        plan = {
            'immediate_actions': [],
            'short_term_goals': [],
            'long_term_strategy': []
        }
        
        # Categorize by time to results
        for rec in recommendations['all_recommendations']:
            time_to_results = rec.get('time_to_results', '3-6 weeks')
            
            if '1-2' in time_to_results or '1-3' in time_to_results:
                plan['immediate_actions'].append(rec)
            elif '2-4' in time_to_results or '3-6' in time_to_results:
                plan['short_term_goals'].append(rec)
            else:
                plan['long_term_strategy'].append(rec)
        
        return plan
    
    def _calculate_expected_impact(self, recommendations: Dict) -> Dict:
        """Calculate expected impact of recommendations"""
        impact_summary = {
            'engagement_improvement': 0,
            'growth_improvement': 0,
            'content_improvement': 0,
            'overall_score_improvement': 0
        }
        
        # Simple impact calculation based on priority and category
        for rec in recommendations['all_recommendations']:
            category = rec.get('category', '')
            priority = rec.get('priority', 'medium')
            
            impact_multiplier = {'high': 1.5, 'medium': 1.0, 'low': 0.5}.get(priority, 1.0)
            
            if category == 'engagement':
                impact_summary['engagement_improvement'] += 15 * impact_multiplier
            elif category == 'growth':
                impact_summary['growth_improvement'] += 10 * impact_multiplier
            elif category == 'content':
                impact_summary['content_improvement'] += 20 * impact_multiplier
            
            impact_summary['overall_score_improvement'] += 5 * impact_multiplier
        
        # Cap improvements at reasonable levels
        impact_summary['engagement_improvement'] = min(impact_summary['engagement_improvement'], 100)
        impact_summary['growth_improvement'] = min(impact_summary['growth_improvement'], 100)
        impact_summary['content_improvement'] = min(impact_summary['content_improvement'], 100)
        impact_summary['overall_score_improvement'] = min(impact_summary['overall_score_improvement'], 50)
        
        return impact_summary

# Convenience functions
def generate_strategic_recommendations(df: pd.DataFrame, kpis: Dict, 
                                     content_analysis: Dict, time_analysis: Dict) -> Dict:
    """Generate comprehensive strategic recommendations"""
    engine = InstagramRecommendationEngine()
    return engine.generate_comprehensive_recommendations(df, kpis, content_analysis, time_analysis)

def get_kpi_recommendations(kpis: Dict) -> List[Dict]:
    """Get KPI-based recommendations"""
    engine = InstagramRecommendationEngine()
    return engine.generate_kpi_based_recommendations(kpis)

def get_predictive_recommendations(df: pd.DataFrame) -> List[Dict]:
    """Get predictive recommendations"""
    engine = InstagramRecommendationEngine()
    return engine.generate_predictive_recommendations(df)