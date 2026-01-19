"""
Hashtag and caption performance analysis utilities
"""
import pandas as pd
import numpy as np
import re
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from wordcloud import WordCloud
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class InstagramContentAnalyzer:
    """Analyzes hashtag and caption performance for Instagram content"""
    
    def __init__(self):
        self.tfidf_vectorizer = None
        self.hashtag_performance_cache = {}
        
    def extract_hashtags(self, text: str) -> List[str]:
        """Extract hashtags from text"""
        if pd.isna(text) or text == "":
            return []
        
        hashtags = re.findall(r'#(\w+)', str(text))
        return [hashtag.lower() for hashtag in hashtags]
    
    def extract_mentions(self, text: str) -> List[str]:
        """Extract mentions from text"""
        if pd.isna(text) or text == "":
            return []
        
        mentions = re.findall(r'@(\w+)', str(text))
        return [mention.lower() for mention in mentions]
    
    def analyze_hashtag_performance(self, df: pd.DataFrame) -> Dict:
        """Comprehensive hashtag performance analysis"""
        if 'hashtags' not in df.columns:
            return {"error": "hashtags column not found"}
        
        # Extract all hashtags with their performance metrics
        hashtag_data = []
        
        for _, row in df.iterrows():
            hashtags = self.extract_hashtags(row['hashtags'])
            engagement_rate = row.get('engagement_rate', 0)
            likes = row.get('likes', 0)
            comments = row.get('comments', 0)
            shares = row.get('shares', 0)
            saves = row.get('saves', 0)
            reach = row.get('reach', 0)
            
            for hashtag in hashtags:
                hashtag_data.append({
                    'hashtag': hashtag,
                    'engagement_rate': engagement_rate,
                    'likes': likes,
                    'comments': comments,
                    'shares': shares,
                    'saves': saves,
                    'reach': reach,
                    'post_id': row.get('post_id', ''),
                    'date': row.get('date', ''),
                    'type': row.get('type', '')
                })
        
        if not hashtag_data:
            return {"error": "No hashtags found in the data"}
        
        hashtag_df = pd.DataFrame(hashtag_data)
        
        # Aggregate performance by hashtag
        hashtag_stats = hashtag_df.groupby('hashtag').agg({
            'engagement_rate': ['mean', 'median', 'std', 'count'],
            'likes': ['mean', 'sum', 'std'],
            'comments': ['mean', 'sum', 'std'],
            'shares': ['mean', 'sum', 'std'],
            'saves': ['mean', 'sum', 'std'],
            'reach': ['mean', 'sum', 'std'],
            'post_id': 'count'
        }).round(2)
        
        # Flatten column names
        hashtag_stats.columns = ['_'.join(col).strip() for col in hashtag_stats.columns]
        hashtag_stats = hashtag_stats.reset_index()
        
        # Calculate hashtag efficiency score
        hashtag_stats['efficiency_score'] = (
            hashtag_stats['engagement_rate_mean'] * 0.4 +
            (hashtag_stats['reach_mean'] / hashtag_stats['reach_mean'].max() * 100) * 0.3 +
            (hashtag_stats['post_id_count'] / hashtag_stats['post_id_count'].max() * 100) * 0.3
        ).round(2)
        
        # Sort by efficiency score
        hashtag_stats = hashtag_stats.sort_values('efficiency_score', ascending=False)
        
        # Categorize hashtags
        hashtag_stats['category'] = hashtag_stats.apply(self._categorize_hashtag, axis=1)
        
        # Top performing hashtags
        top_hashtags = hashtag_stats.head(20).to_dict('records')
        
        # Hashtag combinations analysis
        combinations = self._analyze_hashtag_combinations(df)
        
        # Hashtag trends over time
        trends = self._analyze_hashtag_trends(hashtag_df)
        
        return {
            'hashtag_stats': hashtag_stats.to_dict('records'),
            'top_hashtags': top_hashtags,
            'total_unique_hashtags': len(hashtag_stats),
            'hashtag_combinations': combinations,
            'hashtag_trends': trends,
            'summary': {
                'most_used': hashtag_stats.loc[hashtag_stats['post_id_count'].idxmax()]['hashtag'] if not hashtag_stats.empty else None,
                'highest_engagement': hashtag_stats.loc[hashtag_stats['engagement_rate_mean'].idxmax()]['hashtag'] if not hashtag_stats.empty else None,
                'most_efficient': hashtag_stats.loc[hashtag_stats['efficiency_score'].idxmax()]['hashtag'] if not hashtag_stats.empty else None
            }
        }
    
    def _categorize_hashtag(self, row) -> str:
        """Categorize hashtag based on performance"""
        usage_count = row['post_id_count']
        avg_engagement = row['engagement_rate_mean']
        
        if usage_count >= 10 and avg_engagement >= 5:
            return 'power_performer'
        elif usage_count >= 10:
            return 'frequent'
        elif avg_engagement >= 5:
            return 'high_potential'
        elif usage_count >= 5:
            return 'moderate'
        else:
            return 'experimental'
    
    def _analyze_hashtag_combinations(self, df: pd.DataFrame) -> Dict:
        """Analyze hashtag combinations and their performance"""
        combinations_data = []
        
        for _, row in df.iterrows():
            hashtags = self.extract_hashtags(row['hashtags'])
            if len(hashtags) >= 2:
                # Create combination pairs
                for i in range(len(hashtags)):
                    for j in range(i+1, min(i+3, len(hashtags))):  # Analyze pairs and triplets
                        combination = '+'.join(sorted(hashtags[i:j+1]))
                        combinations_data.append({
                            'combination': combination,
                            'engagement_rate': row.get('engagement_rate', 0),
                            'likes': row.get('likes', 0),
                            'reach': row.get('reach', 0),
                            'hashtags_count': len(hashtags)
                        })
        
        if not combinations_data:
            return {"error": "No hashtag combinations found"}
        
        combinations_df = pd.DataFrame(combinations_data)
        
        # Aggregate by combination
        combo_stats = combinations_df.groupby('combination').agg({
            'engagement_rate': ['mean', 'count'],
            'likes': 'mean',
            'reach': 'mean'
        }).round(2)
        
        combo_stats.columns = ['_'.join(col).strip() for col in combo_stats.columns]
        combo_stats = combo_stats.reset_index()
        combo_stats = combo_stats.sort_values('engagement_rate_mean', ascending=False)
        
        return {
            'top_combinations': combo_stats.head(15).to_dict('records'),
            'total_combinations': len(combo_stats)
        }
    
    def _analyze_hashtag_trends(self, hashtag_df: pd.DataFrame) -> Dict:
        """Analyze hashtag performance trends over time"""
        if 'date' not in hashtag_df.columns:
            return {"error": "date column not found"}
        
        hashtag_df['date'] = pd.to_datetime(hashtag_df['date'])
        hashtag_df['month'] = hashtag_df['date'].dt.to_period('M')
        
        # Monthly performance for top hashtags
        top_hashtags = hashtag_df['hashtag'].value_counts().head(10).index
        
        trends = {}
        for hashtag in top_hashtags:
            hashtag_data = hashtag_df[hashtag_df['hashtag'] == hashtag]
            monthly_performance = hashtag_data.groupby('month')['engagement_rate'].mean()
            
            trends[hashtag] = {
                'monthly_performance': monthly_performance.to_dict(),
                'trend_direction': self._calculate_trend_direction(monthly_performance.values) if len(monthly_performance) > 1 else 'insufficient_data'
            }
        
        return trends
    
    def _calculate_trend_direction(self, values: np.ndarray) -> str:
        """Calculate trend direction from time series"""
        if len(values) < 2:
            return 'insufficient_data'
        
        # Simple linear trend
        x = np.arange(len(values))
        slope = np.polyfit(x, values, 1)[0]
        
        if slope > 0.1:
            return 'increasing'
        elif slope < -0.1:
            return 'decreasing'
        else:
            return 'stable'
    
    def analyze_caption_performance(self, df: pd.DataFrame) -> Dict:
        """Comprehensive caption performance analysis"""
        if 'caption' not in df.columns:
            return {"error": "caption column not found"}
        
        analysis = {}
        
        # Caption length analysis
        df['caption_length'] = df['caption'].str.len()
        df['word_count'] = df['caption'].str.split().str.len()
        
        length_analysis = self._analyze_caption_length_performance(df)
        analysis['length_analysis'] = length_analysis
        
        # Caption keyword analysis using TF-IDF
        keyword_analysis = self._analyze_caption_keywords(df)
        analysis['keyword_analysis'] = keyword_analysis
        
        # Caption structure analysis
        structure_analysis = self._analyze_caption_structure(df)
        analysis['structure_analysis'] = structure_analysis
        
        # Emotional words analysis
        emotion_analysis = self._analyze_caption_emotions(df)
        analysis['emotion_analysis'] = emotion_analysis
        
        # Call-to-action analysis
        cta_analysis = self._analyze_call_to_action(df)
        analysis['cta_analysis'] = cta_analysis
        
        return analysis
    
    def _analyze_caption_length_performance(self, df: pd.DataFrame) -> Dict:
        """Analyze performance by caption length"""
        # Create length buckets
        df['length_bucket'] = pd.cut(
            df['caption_length'],
            bins=[0, 50, 100, 200, 500, float('inf')],
            labels=['Very Short', 'Short', 'Medium', 'Long', 'Very Long']
        )
        
        length_performance = df.groupby('length_bucket').agg({
            'engagement_rate': ['mean', 'median', 'count'],
            'likes': 'mean',
            'comments': 'mean',
            'reach': 'mean'
        }).round(2)
        
        length_performance.columns = ['_'.join(col).strip() for col in length_performance.columns]
        length_performance = length_performance.reset_index()
        
        # Find optimal length range
        optimal_bucket = length_performance.loc[length_performance['engagement_rate_mean'].idxmax()]
        
        return {
            'length_performance': length_performance.to_dict('records'),
            'optimal_length_range': optimal_bucket['length_bucket'],
            'optimal_avg_engagement': float(optimal_bucket['engagement_rate_mean']),
            'length_statistics': {
                'mean_length': float(df['caption_length'].mean()),
                'median_length': float(df['caption_length'].median()),
                'std_length': float(df['caption_length'].std())
            }
        }
    
    def _analyze_caption_keywords(self, df: pd.DataFrame) -> Dict:
        """Analyze caption keywords using TF-IDF"""
        # Preprocess captions
        def preprocess_caption(text):
            if pd.isna(text):
                return ""
            # Remove hashtags and mentions
            text = re.sub(r'#\w+', '', str(text))
            text = re.sub(r'@\w+', '', str(text))
            # Remove URLs
            text = re.sub(r'http\S+', '', text)
            # Remove special characters
            text = re.sub(r'[^a-zA-Z\s]', '', text)
            return text.lower()
        
        processed_captions = df['caption'].apply(preprocess_caption)
        
        # TF-IDF analysis
        vectorizer = TfidfVectorizer(
            max_features=100,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2
        )
        
        try:
            tfidf_matrix = vectorizer.fit_transform(processed_captions)
            feature_names = vectorizer.get_feature_names_out()
            
            # Get average TF-IDF scores
            mean_scores = np.mean(tfidf_matrix.toarray(), axis=0)
            
            # Create keyword ranking
            keyword_scores = list(zip(feature_names, mean_scores))
            keyword_scores.sort(key=lambda x: x[1], reverse=True)
            
            # Analyze keywords by engagement
            high_engagement_indices = df[df['engagement_rate'] > df['engagement_rate'].quantile(0.75)].index
            if len(high_engagement_indices) > 0:
                high_engagement_tfidf = tfidf_matrix[high_engagement_indices]
                high_engagement_scores = np.mean(high_engagement_tfidf.toarray(), axis=0)
                
                high_engagement_keywords = list(zip(feature_names, high_engagement_scores))
                high_engagement_keywords.sort(key=lambda x: x[1], reverse=True)
            else:
                high_engagement_keywords = []
            
            return {
                'top_keywords': keyword_scores[:20],
                'high_engagement_keywords': high_engagement_keywords[:20],
                'total_keywords': len(keyword_scores)
            }
            
        except Exception as e:
            logger.error(f"Error in keyword analysis: {str(e)}")
            return {"error": f"Error in keyword analysis: {str(e)}"}
    
    def _analyze_caption_structure(self, df: pd.DataFrame) -> Dict:
        """Analyze caption structure patterns"""
        structure_stats = {
            'hashtag_usage': 0,
            'mention_usage': 0,
            'question_usage': 0,
            'emoji_usage': 0,
            'url_usage': 0
        }
        
        total_captions = len(df)
        
        for caption in df['caption']:
            if pd.notna(caption):
                caption_str = str(caption)
                
                # Check for hashtags
                if re.search(r'#\w+', caption_str):
                    structure_stats['hashtag_usage'] += 1
                
                # Check for mentions
                if re.search(r'@\w+', caption_str):
                    structure_stats['mention_usage'] += 1
                
                # Check for questions
                if '?' in caption_str:
                    structure_stats['question_usage'] += 1
                
                # Check for emojis (simplified)
                emoji_pattern = re.compile(
                    "["
                    "\U0001F600-\U0001F64F"  # emoticons
                    "\U0001F300-\U0001F5FF"  # symbols & pictographs
                    "\U0001F680-\U0001F6FF"  # transport & map symbols
                    "\U0001F1E0-\U0001F1FF"  # flags (iOS)
                    "]+", flags=re.UNICODE
                )
                if emoji_pattern.search(caption_str):
                    structure_stats['emoji_usage'] += 1
                
                # Check for URLs
                if re.search(r'http\S+', caption_str):
                    structure_stats['url_usage'] += 1
        
        # Convert to percentages
        for key in structure_stats:
            structure_stats[key] = (structure_stats[key] / total_captions) * 100 if total_captions > 0 else 0
        
        # Analyze performance by structure
        structure_performance = {}
        
        for structure_type in ['hashtag_usage', 'mention_usage', 'question_usage', 'emoji_usage']:
            mask = df['caption'].apply(lambda x: self._has_structure_element(x, structure_type))
            if mask.sum() > 0:
                with_structure = df[mask]['engagement_rate'].mean()
                without_structure = df[~mask]['engagement_rate'].mean()
                
                structure_performance[structure_type] = {
                    'with_structure_avg': float(with_structure),
                    'without_structure_avg': float(without_structure),
                    'performance_diff': float(with_structure - without_structure)
                }
        
        return {
            'usage_percentages': structure_stats,
            'performance_by_structure': structure_performance
        }
    
    def _has_structure_element(self, caption, element_type):
        """Check if caption has specific structure element"""
        if pd.isna(caption):
            return False
        
        caption_str = str(caption)
        
        if element_type == 'hashtag_usage':
            return bool(re.search(r'#\w+', caption_str))
        elif element_type == 'mention_usage':
            return bool(re.search(r'@\w+', caption_str))
        elif element_type == 'question_usage':
            return '?' in caption_str
        elif element_type == 'emoji_usage':
            emoji_pattern = re.compile(
                "["
                "\U0001F600-\U0001F64F"
                "\U0001F300-\U0001F5FF"
                "\U0001F680-\U0001F6FF"
                "\U0001F1E0-\U0001F1FF"
                "]+", flags=re.UNICODE
            )
            return bool(emoji_pattern.search(caption_str))
        
        return False
    
    def _analyze_caption_emotions(self, df: pd.DataFrame) -> Dict:
        """Analyze emotional words in captions"""
        # Simple emotion word lists
        emotion_words = {
            'joy': ['happy', 'excited', 'joy', 'amazing', 'wonderful', 'great', 'love', 'fantastic'],
            'surprise': ['surprised', 'shocked', 'amazed', 'wow', 'unbelievable', 'incredible'],
            'sadness': ['sad', 'disappointed', 'unhappy', 'sorry', 'regret', 'miss'],
            'anger': ['angry', 'frustrated', 'annoyed', 'upset', 'disappointed'],
            'fear': ['scared', 'afraid', 'worried', 'anxious', 'nervous'],
            'anticipation': ['excited', 'looking forward', 'can\'t wait', 'anticipating', 'coming soon']
        }
        
        emotion_counts = {emotion: 0 for emotion in emotion_words}
        emotion_performance = {emotion: [] for emotion in emotion_words}
        
        for _, row in df.iterrows():
            caption = str(row['caption']).lower()
            engagement = row.get('engagement_rate', 0)
            
            for emotion, words in emotion_words.items():
                word_count = sum(1 for word in words if word in caption)
                if word_count > 0:
                    emotion_counts[emotion] += word_count
                    emotion_performance[emotion].append(engagement)
        
        # Calculate average performance by emotion
        emotion_avg_performance = {}
        for emotion in emotion_words:
            if emotion_performance[emotion]:
                emotion_avg_performance[emotion] = np.mean(emotion_performance[emotion])
            else:
                emotion_avg_performance[emotion] = 0
        
        return {
            'emotion_counts': emotion_counts,
            'emotion_performance': emotion_avg_performance,
            'top_emotion': max(emotion_avg_performance, key=emotion_avg_performance.get) if emotion_avg_performance else None
        }
    
    def _analyze_call_to_action(self, df: pd.DataFrame) -> Dict:
        """Analyze call-to-action phrases in captions"""
        cta_phrases = [
            'click here', 'shop now', 'buy now', 'order now', 'get yours',
            'link in bio', 'swipe up', 'tap here', 'comment below',
            'share this', 'tag a friend', 'double tap', 'like this',
            'follow us', 'subscribe', 'join now', 'sign up'
        ]
        
        cta_stats = {
            'total_with_cta': 0,
            'cta_engagement_avg': 0,
            'no_cta_engagement_avg': 0,
            'cta_phrases_found': {}
        }
        
        cta_engagement_rates = []
        no_cta_engagement_rates = []
        
        for _, row in df.iterrows():
            caption = str(row['caption']).lower()
            engagement = row.get('engagement_rate', 0)
            
            found_cta = False
            for phrase in cta_phrases:
                if phrase in caption:
                    found_cta = True
                    cta_stats['cta_phrases_found'][phrase] = cta_stats['cta_phrases_found'].get(phrase, 0) + 1
                    break
            
            if found_cta:
                cta_stats['total_with_cta'] += 1
                cta_engagement_rates.append(engagement)
            else:
                no_cta_engagement_rates.append(engagement)
        
        # Calculate averages
        if cta_engagement_rates:
            cta_stats['cta_engagement_avg'] = np.mean(cta_engagement_rates)
        if no_cta_engagement_rates:
            cta_stats['no_cta_engagement_avg'] = np.mean(no_cta_engagement_rates)
        
        cta_stats['cta_percentage'] = (cta_stats['total_with_cta'] / len(df)) * 100 if len(df) > 0 else 0
        cta_stats['performance_difference'] = cta_stats['cta_engagement_avg'] - cta_stats['no_cta_engagement_avg']
        
        return cta_stats
    
    def generate_content_recommendations(self, hashtag_analysis: Dict, caption_analysis: Dict) -> List[Dict]:
        """Generate content recommendations based on analysis"""
        recommendations = []
        
        # Hashtag recommendations
        if 'top_hashtags' in hashtag_analysis:
            top_hashtags = hashtag_analysis['top_hashtags'][:5]
            for hashtag in top_hashtags:
                if hashtag['engagement_rate_mean'] > 5.0:
                    recommendations.append({
                        'type': 'hashtag',
                        'priority': 'high',
                        'title': f'Use #{hashtag["hashtag"]} more frequently',
                        'description': f'This hashtag has {hashtag["engagement_rate_mean"]:.1f}% average engagement rate',
                        'action': f'Include #{hashtag["hashtag"]} in relevant posts'
                    })
        
        # Caption length recommendations
        if 'length_analysis' in caption_analysis:
            optimal_length = caption_analysis['length_analysis']['optimal_length_range']
            recommendations.append({
                'type': 'caption_length',
                'priority': 'medium',
                'title': f'Optimize caption length to {optimal_length}',
                'description': f'{optimal_length} captions show highest engagement',
                'action': f'Aim for {optimal_length.lower()} captions'
            })
        
        # CTA recommendations
        if 'cta_analysis' in caption_analysis:
            cta_stats = caption_analysis['cta_analysis']
            if cta_stats['performance_difference'] > 1.0:
                recommendations.append({
                    'type': 'cta',
                    'priority': 'high',
                    'title': 'Add more call-to-action phrases',
                    'description': f'Posts with CTA have {cta_stats["performance_difference"]:.1f}% higher engagement',
                    'action': 'Include phrases like "link in bio" or "comment below"'
                })
        
        # Structure recommendations
        if 'structure_analysis' in caption_analysis:
            structure = caption_analysis['structure_analysis']
            if 'performance_by_structure' in structure:
                for struct_type, perf in structure['performance_by_structure'].items():
                    if perf['performance_diff'] > 1.0:
                        recommendations.append({
                            'type': 'structure',
                            'priority': 'medium',
                            'title': f'Use more {struct_type.replace("_", " ")}',
                            'description': f'Posts with {struct_type.replace("_", " ")} have {perf["performance_diff"]:.1f}% higher engagement',
                            'action': f'Include {struct_type.replace("_", " ")} in captions'
                        })
        
        return recommendations

# Convenience functions
def analyze_hashtags(df: pd.DataFrame) -> Dict:
    """Analyze hashtag performance"""
    analyzer = InstagramContentAnalyzer()
    return analyzer.analyze_hashtag_performance(df)

def analyze_captions(df: pd.DataFrame) -> Dict:
    """Analyze caption performance"""
    analyzer = InstagramContentAnalyzer()
    return analyzer.analyze_caption_performance(df)

def get_content_recommendations(df: pd.DataFrame) -> List[Dict]:
    """Get content recommendations"""
    analyzer = InstagramContentAnalyzer()
    hashtag_analysis = analyzer.analyze_hashtag_performance(df)
    caption_analysis = analyzer.analyze_caption_performance(df)
    return analyzer.generate_content_recommendations(hashtag_analysis, caption_analysis)