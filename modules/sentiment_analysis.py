"""
Sentiment analysis utilities for Instagram analytics
"""
import pandas as pd
import numpy as np
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from wordcloud import WordCloud
import re
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class InstagramSentimentAnalyzer:
    """Handles sentiment analysis for Instagram content"""
    
    def __init__(self):
        self.vader_analyzer = SentimentIntensityAnalyzer()
        self.sentiment_model = None
        self.vectorizer = None
        
    def analyze_sentiment_vader(self, text: str) -> Dict:
        """Analyze sentiment using VADER"""
        if pd.isna(text) or text == "":
            return {
                'compound': 0.0,
                'positive': 0.0,
                'negative': 0.0,
                'neutral': 1.0,
                'label': 'Neutral'
            }
        
        scores = self.vader_analyzer.polarity_scores(str(text))
        
        # Determine sentiment label
        if scores['compound'] >= 0.05:
            label = 'Positive'
        elif scores['compound'] <= -0.05:
            label = 'Negative'
        else:
            label = 'Neutral'
        
        return {
            'compound': scores['compound'],
            'positive': scores['pos'],
            'negative': scores['neg'],
            'neutral': scores['neu'],
            'label': label
        }
    
    def analyze_sentiment_textblob(self, text: str) -> Dict:
        """Analyze sentiment using TextBlob"""
        if pd.isna(text) or text == "":
            return {
                'polarity': 0.0,
                'subjectivity': 0.0,
                'label': 'Neutral'
            }
        
        blob = TextBlob(str(text))
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        # Determine sentiment label
        if polarity > 0.1:
            label = 'Positive'
        elif polarity < -0.1:
            label = 'Negative'
        else:
            label = 'Neutral'
        
        return {
            'polarity': polarity,
            'subjectivity': subjectivity,
            'label': label
        }
    
    def analyze_sentiment_ensemble(self, text: str) -> Dict:
        """Combine VADER and TextBlob for more robust sentiment analysis"""
        vader_result = self.analyze_sentiment_vader(text)
        textblob_result = self.analyze_sentiment_textblob(text)
        
        # Combine scores
        compound_score = (vader_result['compound'] + textblob_result['polarity']) / 2
        
        # Determine final label
        if compound_score >= 0.05:
            final_label = 'Positive'
        elif compound_score <= -0.05:
            final_label = 'Negative'
        else:
            final_label = 'Neutral'
        
        return {
            'compound_score': compound_score,
            'vader_compound': vader_result['compound'],
            'textblob_polarity': textblob_result['polarity'],
            'vader_label': vader_result['label'],
            'textblob_label': textblob_result['label'],
            'final_label': final_label,
            'confidence': abs(compound_score)
        }
    
    def analyze_caption_sentiment(self, df: pd.DataFrame) -> pd.DataFrame:
        """Analyze sentiment for all captions in DataFrame"""
        if 'caption' not in df.columns:
            raise ValueError("DataFrame must have 'caption' column")
        
        df_result = df.copy()
        
        # Analyze sentiment for each caption
        sentiments = []
        for caption in df_result['caption']:
            sentiment = self.analyze_sentiment_ensemble(caption)
            sentiments.append(sentiment)
        
        # Extract sentiment metrics
        df_result['sentiment_score'] = [s['compound_score'] for s in sentiments]
        df_result['sentiment_label'] = [s['final_label'] for s in sentiments]
        df_result['sentiment_confidence'] = [s['confidence'] for s in sentiments]
        df_result['vader_score'] = [s['vader_compound'] for s in sentiments]
        df_result['textblob_polarity'] = [s['textblob_polarity'] for s in sentiments]
        
        logger.info(f"Analyzed sentiment for {len(df_result)} captions")
        return df_result
    
    def sentiment_distribution(self, df: pd.DataFrame) -> Dict:
        """Calculate sentiment distribution"""
        if 'sentiment_label' not in df.columns:
            raise ValueError("DataFrame must have 'sentiment_label' column")
        
        distribution = df['sentiment_label'].value_counts().to_dict()
        total = len(df)
        
        sentiment_stats = {
            'distribution': distribution,
            'percentages': {label: (count / total) * 100 for label, count in distribution.items()},
            'total_analyzed': total,
            'most_common': max(distribution, key=distribution.get),
            'least_common': min(distribution, key=distribution.get)
        }
        
        # Average sentiment scores
        if 'sentiment_score' in df.columns:
            sentiment_stats['average_sentiment_score'] = float(df['sentiment_score'].mean())
            sentiment_stats['median_sentiment_score'] = float(df['sentiment_score'].median())
        
        return sentiment_stats
    
    def sentiment_vs_engagement(self, df: pd.DataFrame) -> Dict:
        """Analyze relationship between sentiment and engagement"""
        required_columns = ['sentiment_label', 'engagement_rate']
        missing_cols = [col for col in required_columns if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        analysis = {}
        
        # Engagement by sentiment
        sentiment_engagement = df.groupby('sentiment_label')['engagement_rate'].agg([
            'mean', 'median', 'std', 'count'
        ]).to_dict()
        
        analysis['engagement_by_sentiment'] = sentiment_engagement
        
        # Statistical tests
        sentiments = df['sentiment_label'].unique()
        if len(sentiments) > 1:
            # Compare positive vs negative engagement
            if 'Positive' in sentiments and 'Negative' in sentiments:
                positive_engagement = df[df['sentiment_label'] == 'Positive']['engagement_rate']
                negative_engagement = df[df['sentiment_label'] == 'Negative']['engagement_rate']
                
                from scipy import stats
                t_stat, p_value = stats.ttest_ind(positive_engagement, negative_engagement)
                
                analysis['positive_vs_negative'] = {
                    't_statistic': float(t_stat),
                    'p_value': float(p_value),
                    'significant_difference': p_value < 0.05,
                    'positive_mean': float(positive_engagement.mean()),
                    'negative_mean': float(negative_engagement.mean())
                }
        
        # Sentiment score correlation with engagement
        if 'sentiment_score' in df.columns:
            correlation = df['sentiment_score'].corr(df['engagement_rate'])
            analysis['sentiment_engagement_correlation'] = float(correlation)
        
        return analysis
    
    def extract_sentiment_keywords(self, df: pd.DataFrame, sentiment: str = 'Positive', top_n: int = 20) -> Dict:
        """Extract keywords associated with specific sentiment"""
        if 'caption' not in df.columns or 'sentiment_label' not in df.columns:
            raise ValueError("DataFrame must have 'caption' and 'sentiment_label' columns")
        
        # Filter captions by sentiment
        sentiment_captions = df[df['sentiment_label'] == sentiment]['caption']
        
        if len(sentiment_captions) == 0:
            return {"error": f"No captions found with {sentiment} sentiment"}
        
        # Preprocess text
        def preprocess_text(text):
            if pd.isna(text):
                return ""
            # Remove hashtags, mentions, URLs
            text = re.sub(r'#\w+', '', str(text))
            text = re.sub(r'@\w+', '', text)
            text = re.sub(r'http\S+', '', text)
            # Remove special characters and numbers
            text = re.sub(r'[^a-zA-Z\s]', '', text)
            return text.lower()
        
        processed_texts = sentiment_captions.apply(preprocess_text)
        
        # TF-IDF analysis
        vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2
        )
        
        try:
            tfidf_matrix = vectorizer.fit_transform(processed_texts)
            feature_names = vectorizer.get_feature_names_out()
            
            # Get average TF-IDF scores
            mean_scores = np.mean(tfidf_matrix.toarray(), axis=0)
            
            # Create keyword ranking
            keyword_scores = list(zip(feature_names, mean_scores))
            keyword_scores.sort(key=lambda x: x[1], reverse=True)
            
            return {
                'sentiment': sentiment,
                'top_keywords': keyword_scores[:top_n],
                'total_captions_analyzed': len(sentiment_captions),
                'sample_captions': sentiment_captions.head(3).tolist()
            }
            
        except Exception as e:
            logger.error(f"Error extracting keywords: {str(e)}")
            return {"error": f"Error extracting keywords: {str(e)}"}
    
    def sentiment_trend_analysis(self, df: pd.DataFrame) -> Dict:
        """Analyze sentiment trends over time"""
        required_columns = ['date', 'sentiment_label']
        missing_cols = [col for col in required_columns if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Ensure date is datetime
        df_time = df.copy()
        df_time['date'] = pd.to_datetime(df_time['date'])
        df_time = df_time.sort_values('date')
        
        trend_analysis = {}
        
        # Daily sentiment trends
        daily_sentiment = df_time.groupby([df_time['date'].dt.date, 'sentiment_label']).size().unstack(fill_value=0)
        daily_sentiment_pct = daily_sentiment.div(daily_sentiment.sum(axis=1), axis=0) * 100
        
        trend_analysis['daily_sentiment_percentages'] = daily_sentiment_pct.to_dict()
        
        # Weekly sentiment trends
        df_time['week'] = df_time['date'].dt.to_period('W')
        weekly_sentiment = df_time.groupby(['week', 'sentiment_label']).size().unstack(fill_value=0)
        weekly_sentiment_pct = weekly_sentiment.div(weekly_sentiment.sum(axis=1), axis=0) * 100
        
        trend_analysis['weekly_sentiment_percentages'] = weekly_sentiment_pct.to_dict()
        
        # Monthly sentiment trends
        df_time['month'] = df_time['date'].dt.to_period('M')
        monthly_sentiment = df_time.groupby(['month', 'sentiment_label']).size().unstack(fill_value=0)
        monthly_sentiment_pct = monthly_sentiment.div(monthly_sentiment.sum(axis=1), axis=0) * 100
        
        trend_analysis['monthly_sentiment_percentages'] = monthly_sentiment_pct.to_dict()
        
        # Average sentiment score over time
        if 'sentiment_score' in df_time.columns:
            monthly_avg_sentiment = df_time.groupby('month')['sentiment_score'].mean()
            trend_analysis['monthly_average_sentiment'] = monthly_avg_sentiment.to_dict()
        
        return trend_analysis
    
    def generate_sentiment_report(self, df: pd.DataFrame) -> Dict:
        """Generate comprehensive sentiment analysis report"""
        if 'sentiment_label' not in df.columns:
            df = self.analyze_caption_sentiment(df)
        
        report = {
            'sentiment_distribution': self.sentiment_distribution(df),
            'sentiment_vs_engagement': self.sentiment_vs_engagement(df),
            'sentiment_trends': self.sentiment_trend_analysis(df),
            'positive_keywords': self.extract_sentiment_keywords(df, 'Positive'),
            'negative_keywords': self.extract_sentiment_keywords(df, 'Negative'),
            'neutral_keywords': self.extract_sentiment_keywords(df, 'Neutral')
        }
        
        return report
    
    def create_sentiment_wordcloud_data(self, df: pd.DataFrame, sentiment: str = 'Positive') -> Optional[str]:
        """Generate text data for word cloud"""
        if 'caption' not in df.columns or 'sentiment_label' not in df.columns:
            return None
        
        # Filter by sentiment
        sentiment_captions = df[df['sentiment_label'] == sentiment]['caption']
        
        if len(sentiment_captions) == 0:
            return None
        
        # Combine and preprocess text
        all_text = ' '.join([
            str(caption) for caption in sentiment_captions 
            if pd.notna(caption) and caption != ""
        ])
        
        # Clean text
        all_text = re.sub(r'#\w+', '', all_text)  # Remove hashtags
        all_text = re.sub(r'@\w+', '', all_text)  # Remove mentions
        all_text = re.sub(r'http\S+', '', all_text)  # Remove URLs
        all_text = re.sub(r'[^a-zA-Z\s]', '', all_text)  # Keep only letters and spaces
        
        return all_text.lower()

# Convenience functions
def analyze_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze sentiment for Instagram data"""
    analyzer = InstagramSentimentAnalyzer()
    return analyzer.analyze_caption_sentiment(df)

def get_sentiment_distribution(df: pd.DataFrame) -> Dict:
    """Get sentiment distribution"""
    analyzer = InstagramSentimentAnalyzer()
    return analyzer.sentiment_distribution(df)

def sentiment_vs_engagement_analysis(df: pd.DataFrame) -> Dict:
    """Analyze sentiment vs engagement relationship"""
    analyzer = InstagramSentimentAnalyzer()
    return analyzer.sentiment_vs_engagement(df)

def generate_sentiment_report(df: pd.DataFrame) -> Dict:
    """Generate comprehensive sentiment report"""
    analyzer = InstagramSentimentAnalyzer()
    return analyzer.generate_sentiment_report(df)