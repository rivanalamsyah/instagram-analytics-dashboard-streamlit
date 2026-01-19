"""
Database utilities for Instagram analytics
"""
import sqlite3
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

class InstagramDatabase:
    """Handles database operations for Instagram analytics"""
    
    def __init__(self, db_path: str = "data/instagram_data.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self) -> None:
        """Initialize database tables"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Posts table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS instagram_posts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    post_id TEXT UNIQUE,
                    caption TEXT,
                    hashtags TEXT,
                    likes INTEGER,
                    comments INTEGER,
                    shares INTEGER,
                    saves INTEGER,
                    reach INTEGER,
                    impressions INTEGER,
                    followers INTEGER,
                    date TEXT,
                    type TEXT,
                    engagement_rate REAL,
                    sentiment_score REAL,
                    caption_length INTEGER,
                    word_count INTEGER,
                    hashtag_count INTEGER,
                    hour INTEGER,
                    day_of_week TEXT,
                    month TEXT,
                    year INTEGER,
                    week INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Comments table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS comments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    post_id TEXT,
                    comment_text TEXT,
                    sentiment TEXT,
                    sentiment_score REAL,
                    likes INTEGER DEFAULT 0,
                    replies INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (post_id) REFERENCES instagram_posts (post_id)
                )
            ''')
            
            # Hashtag performance table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS hashtag_performance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    hashtag TEXT,
                    post_id TEXT,
                    engagement_rate REAL,
                    reach INTEGER,
                    likes INTEGER,
                    comments INTEGER,
                    shares INTEGER,
                    saves INTEGER,
                    date TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (post_id) REFERENCES instagram_posts (post_id)
                )
            ''')
            
            # KPI snapshots table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS kpi_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    snapshot_date TEXT,
                    total_posts INTEGER,
                    total_likes INTEGER,
                    total_comments INTEGER,
                    total_shares INTEGER,
                    total_saves INTEGER,
                    total_reach INTEGER,
                    total_impressions INTEGER,
                    avg_engagement_rate REAL,
                    avg_likes_per_post REAL,
                    avg_comments_per_post REAL,
                    avg_reach_per_post REAL,
                    content_performance_index REAL,
                    follower_growth_rate REAL,
                    top_hashtag TEXT,
                    best_posting_hour INTEGER,
                    best_content_type TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Analytics logs table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS analytics_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    log_type TEXT,
                    message TEXT,
                    details TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Create indexes for better performance
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_posts_date ON instagram_posts(date)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_posts_type ON instagram_posts(type)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_posts_engagement ON instagram_posts(engagement_rate)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_comments_post_id ON comments(post_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_hashtag_performance_hashtag ON hashtag_performance(hashtag)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_kpi_snapshots_date ON kpi_snapshots(snapshot_date)')
            
            conn.commit()
            conn.close()
            
            logger.info("Database initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing database: {str(e)}")
            raise
    
    def save_posts(self, df: pd.DataFrame) -> int:
        """Save posts data to database"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            # Convert DataFrame to records
            posts_data = df.to_dict('records')
            
            # Use REPLACE OR IGNORE to handle duplicates
            # Helper to convert pandas.Timestamp or datetime to string for sqlite
            def _format_date(val):
                if val is None:
                    return None
                # pandas Timestamp -> ISO string
                try:
                    import pandas as _pd
                    if isinstance(val, _pd.Timestamp):
                        return val.isoformat()
                except Exception:
                    pass
                if isinstance(val, datetime):
                    return val.isoformat()
                return str(val)
            for post in posts_data:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT OR REPLACE INTO instagram_posts (
                        post_id, caption, hashtags, likes, comments, shares, saves,
                        reach, impressions, followers, date, type, engagement_rate,
                        sentiment_score, caption_length, word_count, hashtag_count,
                        hour, day_of_week, month, year, week, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    post.get('post_id'),
                    post.get('caption'),
                    post.get('hashtags'),
                    post.get('likes'),
                    post.get('comments'),
                    post.get('shares'),
                    post.get('saves'),
                    post.get('reach'),
                    post.get('impressions'),
                    post.get('followers'),
                        _format_date(post.get('date')),
                    post.get('type'),
                    post.get('engagement_rate'),
                    post.get('sentiment_score'),
                    post.get('caption_length'),
                    post.get('word_count'),
                    post.get('hashtag_count'),
                    post.get('hour'),
                    post.get('day_of_week'),
                    post.get('month'),
                    post.get('year'),
                    post.get('week'),
                    datetime.now().isoformat()
                ))
            
            conn.commit()
            conn.close()
            
            logger.info(f"Saved {len(posts_data)} posts to database")
            return len(posts_data)
            
        except Exception as e:
            logger.error(f"Error saving posts: {str(e)}")
            raise
    
    def load_posts(self, limit: Optional[int] = None, 
                   start_date: Optional[str] = None,
                   end_date: Optional[str] = None,
                   content_type: Optional[str] = None) -> pd.DataFrame:
        """Load posts from database with optional filters"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            query = "SELECT * FROM instagram_posts WHERE 1=1"
            params = []
            
            if start_date:
                query += " AND date >= ?"
                params.append(start_date)
            
            if end_date:
                query += " AND date <= ?"
                params.append(end_date)
            
            if content_type:
                query += " AND type = ?"
                params.append(content_type)
            
            query += " ORDER BY date DESC"
            
            if limit:
                query += f" LIMIT {limit}"
            
            df = pd.read_sql(query, conn, params=params)
            conn.close()
            
            logger.info(f"Loaded {len(df)} posts from database")
            return df
            
        except Exception as e:
            logger.error(f"Error loading posts: {str(e)}")
            raise
    
    def save_hashtag_performance(self, hashtag_data: List[Dict]) -> int:
        """Save hashtag performance data"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            for data in hashtag_data:
                # Ensure date is serializable (pandas.Timestamp -> str)
                date_val = data.get('date')
                try:
                    import pandas as _pd
                    if isinstance(date_val, _pd.Timestamp):
                        date_val = date_val.isoformat()
                except Exception:
                    pass

                cursor.execute('''
                    INSERT INTO hashtag_performance (
                        hashtag, post_id, engagement_rate, reach, likes, comments, shares, saves, date
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    data.get('hashtag'),
                    data.get('post_id'),
                    data.get('engagement_rate'),
                    data.get('reach'),
                    data.get('likes'),
                    data.get('comments'),
                    data.get('shares'),
                    data.get('saves'),
                    date_val
                ))
            
            conn.commit()
            conn.close()
            
            logger.info(f"Saved {len(hashtag_data)} hashtag performance records")
            return len(hashtag_data)
            
        except Exception as e:
            logger.error(f"Error saving hashtag performance: {str(e)}")
            raise
    
    def get_hashtag_performance(self, limit: int = 50) -> pd.DataFrame:
        """Get hashtag performance data"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            query = '''
                SELECT 
                    hashtag,
                    AVG(engagement_rate) as avg_engagement_rate,
                    SUM(reach) as total_reach,
                    AVG(likes) as avg_likes,
                    AVG(comments) as avg_comments,
                    COUNT(*) as usage_count,
                    MAX(date) as last_used
                FROM hashtag_performance
                GROUP BY hashtag
                ORDER BY avg_engagement_rate DESC
                LIMIT ?
            '''
            
            df = pd.read_sql(query, conn, params=[limit])
            conn.close()
            
            return df
            
        except Exception as e:
            logger.error(f"Error getting hashtag performance: {str(e)}")
            raise
    
    def save_kpi_snapshot(self, kpi_data: Dict) -> None:
        """Save KPI snapshot"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO kpi_snapshots (
                    snapshot_date, total_posts, total_likes, total_comments, total_shares,
                    total_saves, total_reach, total_impressions, avg_engagement_rate,
                    avg_likes_per_post, avg_comments_per_post, avg_reach_per_post,
                    content_performance_index, follower_growth_rate, top_hashtag,
                    best_posting_hour, best_content_type
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                datetime.now().strftime('%Y-%m-%d'),
                kpi_data.get('total_posts'),
                kpi_data.get('total_likes'),
                kpi_data.get('total_comments'),
                kpi_data.get('total_shares'),
                kpi_data.get('total_saves'),
                kpi_data.get('total_reach'),
                kpi_data.get('total_impressions'),
                kpi_data.get('avg_engagement_rate'),
                kpi_data.get('avg_likes_per_post'),
                kpi_data.get('avg_comments_per_post'),
                kpi_data.get('avg_reach_per_post'),
                kpi_data.get('content_performance_index'),
                kpi_data.get('follower_growth_rate'),
                kpi_data.get('top_hashtag'),
                kpi_data.get('best_posting_hour'),
                kpi_data.get('best_content_type')
            ))
            
            conn.commit()
            conn.close()
            
            logger.info("KPI snapshot saved")
            
        except Exception as e:
            logger.error(f"Error saving KPI snapshot: {str(e)}")
            raise
    
    def get_kpi_history(self, days: int = 30) -> pd.DataFrame:
        """Get KPI history for trend analysis"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            query = '''
                SELECT * FROM kpi_snapshots
                WHERE snapshot_date >= date('now', '-{} days')
                ORDER BY snapshot_date DESC
            '''.format(days)
            
            df = pd.read_sql(query, conn)
            conn.close()
            
            return df
            
        except Exception as e:
            logger.error(f"Error getting KPI history: {str(e)}")
            raise
    
    def log_analytics_event(self, log_type: str, message: str, details: Optional[str] = None) -> None:
        """Log analytics events"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO analytics_logs (log_type, message, details)
                VALUES (?, ?, ?)
            ''', (log_type, message, details))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error logging analytics event: {str(e)}")
    
    def get_database_stats(self) -> Dict:
        """Get database statistics"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            stats = {}
            
            # Posts count
            cursor.execute("SELECT COUNT(*) FROM instagram_posts")
            stats['total_posts'] = cursor.fetchone()[0]
            
            # Date range
            cursor.execute("SELECT MIN(date), MAX(date) FROM instagram_posts")
            date_range = cursor.fetchone()
            stats['date_range'] = {
                'start': date_range[0],
                'end': date_range[1]
            }
            
            # Content types
            cursor.execute("SELECT type, COUNT(*) FROM instagram_posts GROUP BY type")
            stats['content_types'] = dict(cursor.fetchall())
            
            # Hashtag count
            cursor.execute("SELECT COUNT(DISTINCT hashtag) FROM hashtag_performance")
            stats['unique_hashtags'] = cursor.fetchone()[0]
            
            # KPI snapshots
            cursor.execute("SELECT COUNT(*) FROM kpi_snapshots")
            stats['kpi_snapshots'] = cursor.fetchone()[0]
            
            conn.close()
            
            return stats
            
        except Exception as e:
            logger.error(f"Error getting database stats: {str(e)}")
            raise
    
    def clear_data(self, table: Optional[str] = None) -> None:
        """Clear data from database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            if table:
                cursor.execute(f"DELETE FROM {table}")
                logger.info(f"Cleared data from {table}")
            else:
                # Clear all tables
                tables = ['instagram_posts', 'comments', 'hashtag_performance', 'kpi_snapshots', 'analytics_logs']
                for t in tables:
                    cursor.execute(f"DELETE FROM {t}")
                logger.info("Cleared all data from database")
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error clearing data: {str(e)}")
            raise
    
    def backup_database(self, backup_path: str) -> None:
        """Create database backup"""
        try:
            import shutil
            shutil.copy2(self.db_path, backup_path)
            logger.info(f"Database backed up to {backup_path}")
            
        except Exception as e:
            logger.error(f"Error backing up database: {str(e)}")
            raise

# Convenience functions
def get_db_connection(db_path: str = "data/instagram_data.db") -> InstagramDatabase:
    """Get database connection"""
    return InstagramDatabase(db_path)

def save_instagram_data(df: pd.DataFrame, db_path: str = "data/instagram_data.db") -> int:
    """Save Instagram data to database"""
    db = InstagramDatabase(db_path)
    return db.save_posts(df)

def load_instagram_data(db_path: str = "data/instagram_data.db", **kwargs) -> pd.DataFrame:
    """Load Instagram data from database"""
    db = InstagramDatabase(db_path)
    return db.load_posts(**kwargs)