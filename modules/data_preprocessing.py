"""
Data preprocessing utilities for Instagram analytics
"""
import pandas as pd
import numpy as np
import re
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class InstagramDataPreprocessor:
    """Handles preprocessing of Instagram data for analytics"""
    
    REQUIRED_COLUMNS = [
        'post_id', 'caption', 'hashtags', 'likes', 'comments', 
        'shares', 'saves', 'reach', 'impressions', 'followers', 
        'date', 'type'
    ]
    
    NUMERIC_COLUMNS = [
        'likes', 'comments', 'shares', 'saves', 'reach', 
        'impressions', 'followers'
    ]
    
    def __init__(self):
        self.data = None
        self.preprocessing_log = []
    
    def load_data(self, file_path: str = None, df: pd.DataFrame = None) -> pd.DataFrame:
        """Load data from file or accept DataFrame"""
        try:
            if df is not None:
                self.data = df.copy()
            elif file_path:
                if file_path.endswith('.csv'):
                    self.data = pd.read_csv(file_path)
                elif file_path.endswith(('.xlsx', '.xls')):
                    self.data = pd.read_excel(file_path)
                else:
                    raise ValueError("Unsupported file format. Use CSV or Excel files.")
            else:
                raise ValueError("Either file_path or df must be provided")
            
            logger.info(f"Loaded {len(self.data)} records")
            self.preprocessing_log.append(f"✅ Loaded {len(self.data)} records")
            return self.data
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            self.preprocessing_log.append(f"❌ Error loading data: {str(e)}")
            raise
    
    def validate_columns(self) -> bool:
        """Validate that required columns are present"""
        if self.data is None:
            raise ValueError("No data loaded")
        
        missing_columns = [col for col in self.REQUIRED_COLUMNS if col not in self.data.columns]
        
        if missing_columns:
            logger.warning(f"Missing columns: {missing_columns}")
            self.preprocessing_log.append(f"⚠️ Missing columns: {missing_columns}")
            
            # Try to create missing columns if possible
            for col in missing_columns:
                if col == 'hashtags' and 'caption' in self.data.columns:
                    self.data['hashtags'] = self.data['caption'].apply(self._extract_hashtags)
                    self.preprocessing_log.append(f"✅ Created 'hashtags' from caption")
                elif col in ['shares', 'saves']:
                    self.data[col] = 0
                    self.preprocessing_log.append(f"✅ Created '{col}' with default value 0")
                else:
                    logger.error(f"Cannot create column: {col}")
                    return False
        
        self.preprocessing_log.append("✅ Column validation completed")
        return True
    
    def clean_data(self) -> pd.DataFrame:
        """Clean and preprocess the data"""
        if self.data is None:
            raise ValueError("No data loaded")
        
        original_count = len(self.data)
        
        # Remove duplicates
        self.data = self.data.drop_duplicates(subset=['post_id'], keep='first')
        duplicates_removed = original_count - len(self.data)
        if duplicates_removed > 0:
            self.preprocessing_log.append(f"✅ Removed {duplicates_removed} duplicate posts")
        
        # Handle missing values in numeric columns
        for col in self.NUMERIC_COLUMNS:
            if col in self.data.columns:
                null_count = self.data[col].isnull().sum()
                if null_count > 0:
                    self.data[col] = pd.to_numeric(self.data[col], errors='coerce').fillna(0)
                    self.preprocessing_log.append(f"✅ Fixed {null_count} null values in {col}")
        
        # Clean text columns
        text_columns = ['caption', 'hashtags']
        for col in text_columns:
            if col in self.data.columns:
                self.data[col] = self.data[col].fillna('').astype(str)
                self.preprocessing_log.append(f"✅ Cleaned {col} column")
        
        # Normalize date format
        if 'date' in self.data.columns:
            self.data['date'] = pd.to_datetime(self.data['date'], errors='coerce')
            invalid_dates = self.data['date'].isnull().sum()
            if invalid_dates > 0:
                # Remove rows with invalid dates
                self.data = self.data[self.data['date'].notna()]
                self.preprocessing_log.append(f"⚠️ Removed {invalid_dates} rows with invalid dates")
            # Convert Timestamp to string for SQLite compatibility
            self.data['date'] = self.data['date'].astype(str)
        
        # Extract hashtags if not present
        if 'hashtags' in self.data.columns:
            empty_hashtags = self.data['hashtags'].eq('').sum()
            if empty_hashtags > 0 and 'caption' in self.data.columns:
                mask = self.data['hashtags'] == ''
                self.data.loc[mask, 'hashtags'] = self.data.loc[mask, 'caption'].apply(self._extract_hashtags)
                self.preprocessing_log.append(f"✅ Extracted hashtags for {empty_hashtags} posts")
        
        # Calculate engagement rate
        self._calculate_engagement_rate()
        
        # Add derived columns
        self._add_derived_columns()
        
        logger.info(f"Data cleaning completed. Final count: {len(self.data)} records")
        self.preprocessing_log.append(f"✅ Data cleaning completed. Final count: {len(self.data)} records")
        
        return self.data
    
    def _extract_hashtags(self, text: str) -> str:
        """Extract hashtags from text"""
        if pd.isna(text) or text == "":
            return ""
        
        hashtags = re.findall(r'#(\w+)', str(text))
        return ", ".join(hashtags)
    
    def _calculate_engagement_rate(self) -> None:
        """Calculate engagement rate for each post"""
        if all(col in self.data.columns for col in ['likes', 'comments', 'saves', 'reach']):
            # Avoid division by zero
            self.data['reach'] = self.data['reach'].replace(0, 1)
            self.data['engagement_rate'] = (
                (self.data['likes'] + self.data['comments'] + self.data['saves']) / 
                self.data['reach']
            ) * 100
            self.preprocessing_log.append("✅ Calculated engagement rate")
    
    def _add_derived_columns(self) -> None:
        """Add derived columns for analysis"""
        if 'date' in self.data.columns:
            # Ensure date is datetime before using .dt accessor
            self.data['date'] = pd.to_datetime(self.data['date'], errors='coerce')
            # Time-based columns
            self.data['hour'] = self.data['date'].dt.hour
            self.data['day_of_week'] = self.data['date'].dt.day_name()
            self.data['month'] = self.data['date'].dt.month_name()
            self.data['year'] = self.data['date'].dt.year
            self.data['week'] = self.data['date'].dt.isocalendar().week

            self.preprocessing_log.append("✅ Added time-based columns")

        if 'caption' in self.data.columns:
            # Text-based columns
            self.data['caption_length'] = self.data['caption'].str.len()
            self.data['word_count'] = self.data['caption'].str.split().str.len()

            self.preprocessing_log.append("✅ Added text-based columns")

        if 'hashtags' in self.data.columns:
            # Hashtag-based columns
            self.data['hashtag_count'] = self.data['hashtags'].apply(
                lambda x: len(x.split(',')) if x and x != '' else 0
            )

            self.preprocessing_log.append("✅ Added hashtag-based columns")
    
    def get_data_quality_report(self) -> Dict:
        """Generate data quality report"""
        if self.data is None:
            return {"error": "No data loaded"}
        
        report = {
            "total_records": len(self.data),
            "columns": list(self.data.columns),
            "data_types": self.data.dtypes.to_dict(),
            "missing_values": self.data.isnull().sum().to_dict(),
            "numeric_summary": self.data[self.NUMERIC_COLUMNS].describe().to_dict() if any(col in self.data.columns for col in self.NUMERIC_COLUMNS) else {},
            "date_range": {
                "start": self.data['date'].min().strftime('%Y-%m-%d') if 'date' in self.data.columns else None,
                "end": self.data['date'].max().strftime('%Y-%m-%d') if 'date' in self.data.columns else None
            },
            "preprocessing_log": self.preprocessing_log
        }
        
        return report
    
    def export_cleaned_data(self, output_path: str, format: str = 'csv') -> None:
        """Export cleaned data"""
        if self.data is None:
            raise ValueError("No data to export")
        
        try:
            if format.lower() == 'csv':
                self.data.to_csv(output_path, index=False)
            elif format.lower() == 'excel':
                self.data.to_excel(output_path, index=False)
            else:
                raise ValueError("Format must be 'csv' or 'excel'")
            
            logger.info(f"Data exported to {output_path}")
            self.preprocessing_log.append(f"✅ Data exported to {output_path}")
            
        except Exception as e:
            logger.error(f"Error exporting data: {str(e)}")
            self.preprocessing_log.append(f"❌ Error exporting data: {str(e)}")
            raise

def preprocess_instagram_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """
    Convenience function to preprocess Instagram data
    
    Args:
        df: Raw Instagram data DataFrame
        
    Returns:
        Tuple of (cleaned DataFrame, preprocessing report)
    """
    preprocessor = InstagramDataPreprocessor()
    
    try:
        # Load and process data
        preprocessor.load_data(df=df)
        
        # Validate columns
        if not preprocessor.validate_columns():
            raise ValueError("Column validation failed")
        
        # Clean data
        cleaned_data = preprocessor.clean_data()
        
        # Generate report
        report = preprocessor.get_data_quality_report()
        
        return cleaned_data, report
        
    except Exception as e:
        logger.error(f"Preprocessing failed: {str(e)}")
        raise

# Sample data generator for testing
def generate_sample_data(num_posts: int = 100) -> pd.DataFrame:
    """Generate realistic sample Instagram data for testing"""
    np.random.seed(42)
    
    # Date range
    start_date = datetime(2024, 1, 1)
    end_date = datetime(2024, 12, 31)
    dates = pd.date_range(start=start_date, end=end_date, periods=num_posts)
    
    # Content types
    content_types = ['photo', 'reel', 'carousel']
    type_weights = [0.5, 0.3, 0.2]
    
    # Sample captions and hashtags
    caption_templates = [
        "Check out our latest {product} collection! Perfect for {season}. #{hashtags}",
        "New arrival alert! {product} now available. Limited stock! #{hashtags}",
        "Streetwear inspiration: {product} for the modern {style}. #{hashtags}",
        "Weekend vibes with our {product} collection. #{hashtags}",
        "Customer love! {product} is our bestseller for a reason. #{hashtags}"
    ]
    
    products = ['streetwear', 'fashion', 'apparel', 'clothing', 'outfit', 'style']
    seasons = ['summer', 'winter', 'fall', 'spring', 'allseason']
    styles = ['urban', 'casual', 'trendy', 'classic', 'modern']
    hashtag_sets = [
        "streetwear,fashion,ootd,style,hamcoapparel",
        "urban,clothing,streetstyle,trendy,apparel",
        "menswear,fashionista,streetfashion,ootdinspiration",
        "fashionblogger,streetstyle,urbanfashion,clothingbrand"
    ]
    
    data = []
    for i, date in enumerate(dates):
        # Generate realistic metrics with some correlation
        base_reach = np.random.randint(1000, 20000)
        reach_multiplier = np.random.uniform(0.8, 1.5)
        reach = int(base_reach * reach_multiplier)
        
        # Engagement metrics (correlated with reach)
        engagement_rate = np.random.uniform(1.0, 8.0)
        likes = int(reach * engagement_rate / 100 * np.random.uniform(0.6, 0.8))
        comments = int(likes * np.random.uniform(0.02, 0.15))
        shares = int(likes * np.random.uniform(0.01, 0.05))
        saves = int(likes * np.random.uniform(0.05, 0.25))
        
        # Impressions (higher than reach)
        impressions = int(reach * np.random.uniform(1.5, 3.0))
        
        # Followers (growing over time)
        base_followers = 1000
        follower_growth = i * 5
        followers = base_followers + follower_growth + np.random.randint(-50, 200)
        
        # Generate caption
        template = np.random.choice(caption_templates)
        caption = template.format(
            product=np.random.choice(products),
            season=np.random.choice(seasons),
            style=np.random.choice(styles),
            hashtags=np.random.choice(hashtag_sets)
        )
        
        data.append({
            'post_id': f'post_{i+1:04d}',
            'caption': caption,
            'hashtags': np.random.choice(hashtag_sets),
            'likes': likes,
            'comments': comments,
            'shares': shares,
            'saves': saves,
            'reach': reach,
            'impressions': impressions,
            'followers': followers,
            'date': date,
            'type': np.random.choice(content_types, p=type_weights)
        })
    
    df = pd.DataFrame(data)
    
    # Preprocess the generated data
    cleaned_df, _ = preprocess_instagram_data(df)
    
    return cleaned_df