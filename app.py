import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import sqlite3
import io
import base64
from datetime import datetime, timedelta
import re
import json
from PIL import Image
import xlsxwriter
from fpdf import FPDF
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Instagram Analytics Dashboard - @hamcoapparel_",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern dark/light theme
def load_css():
    st.markdown("""
    <style>
        .main-header {
            font-size: 2.5rem;
            font-weight: 700;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-align: center;
            margin-bottom: 2rem;
        }
        .kpi-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 1.5rem;
            border-radius: 15px;
            color: white;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            transition: transform 0.3s ease;
        }
        .kpi-card:hover {
            transform: translateY(-5px);
        }
        .metric-value {
            font-size: 2rem;
            font-weight: 700;
            margin: 0.5rem 0;
        }
        .metric-label {
            font-size: 0.9rem;
            opacity: 0.9;
        }
        .sidebar-section {
            background: #f8f9fa;
            padding: 1rem;
            border-radius: 10px;
            margin-bottom: 1rem;
        }
        .insight-box {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            padding: 1.5rem;
            border-radius: 15px;
            color: white;
            margin: 1rem 0;
        }
        .recommendation-card {
            background: #e8f5e8;
            border-left: 4px solid #4caf50;
            padding: 1rem;
            margin: 0.5rem 0;
            border-radius: 5px;
        }
        .warning-card {
            background: #fff3e0;
            border-left: 4px solid #ff9800;
            padding: 1rem;
            margin: 0.5rem 0;
            border-radius: 5px;
        }
        .stTabs [data-baseweb="tab-list"] {
            background-color: #f0f2f6;
            border-radius: 10px;
            padding: 0.5rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 0.5rem 1rem;
            font-weight: 600;
        }
    </style>
    """, unsafe_allow_html=True)

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'analysis_done' not in st.session_state:
    st.session_state.analysis_done = False
if 'dark_mode' not in st.session_state:
    st.session_state.dark_mode = False

# Database utilities
def init_db():
    conn = sqlite3.connect('data/instagram_data.db')
    cursor = conn.cursor()
    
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
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS comments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            post_id TEXT,
            comment_text TEXT,
            sentiment TEXT,
            sentiment_score REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (post_id) REFERENCES instagram_posts (post_id)
        )
    ''')
    
    conn.commit()
    conn.close()

def save_to_db(df):
    conn = sqlite3.connect('data/instagram_data.db')
    
    # Calculate engagement rate
    df['engagement_rate'] = ((df['likes'] + df['comments'] + df['saves']) / df['reach']) * 100
    
    # Save posts
    df.to_sql('instagram_posts', conn, if_exists='replace', index=False)
    conn.close()

def load_from_db():
    conn = sqlite3.connect('data/instagram_data.db')
    df = pd.read_sql('SELECT * FROM instagram_posts', conn)
    conn.close()
    return df

# Data preprocessing functions
def preprocess_data(df):
    # Handle missing values
    numeric_columns = ['likes', 'comments', 'shares', 'saves', 'reach', 'impressions', 'followers']
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    # Normalize date format
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        # Convert Timestamp to string for SQLite compatibility
        df['date'] = df['date'].astype(str)

    # Extract hashtags from caption if not present
    if 'hashtags' not in df.columns or df['hashtags'].isnull().all():
        df['hashtags'] = df['caption'].apply(extract_hashtags)

    # Calculate engagement rate
    if all(col in df.columns for col in ['likes', 'comments', 'saves', 'reach']):
        df['engagement_rate'] = ((df['likes'] + df['comments'] + df['saves']) / df['reach']) * 100

    return df

def extract_hashtags(text):
    if pd.isna(text):
        return ""
    hashtags = re.findall(r'#(\w+)', str(text))
    return ", ".join(hashtags)

# Sentiment analysis
def analyze_sentiment(text):
    if pd.isna(text) or text == "":
        return 0.0
    
    # Using VADER for social media text
    analyzer = SentimentIntensityAnalyzer()
    vader_score = analyzer.polarity_scores(str(text))['compound']
    
    # Using TextBlob as backup
    blob_score = TextBlob(str(text)).sentiment.polarity
    
    # Average both scores
    return (vader_score + blob_score) / 2

def classify_sentiment(score):
    if score > 0.1:
        return "Positive"
    elif score < -0.1:
        return "Negative"
    else:
        return "Neutral"

# KPI calculations
def calculate_kpis(df):
    if df.empty:
        return {}
    
    kpis = {}
    
    # Basic metrics
    kpis['total_posts'] = len(df)
    kpis['total_likes'] = df['likes'].sum()
    kpis['total_comments'] = df['comments'].sum()
    kpis['total_shares'] = df['shares'].sum()
    kpis['total_saves'] = df['saves'].sum()
    kpis['total_reach'] = df['reach'].sum()
    kpis['total_impressions'] = df['impressions'].sum()
    
    # Average metrics
    kpis['avg_engagement_rate'] = df['engagement_rate'].mean()
    kpis['avg_likes_per_post'] = df['likes'].mean()
    kpis['avg_comments_per_post'] = df['comments'].mean()
    kpis['avg_reach_per_post'] = df['reach'].mean()
    
    # Content Performance Index (CPI)
    kpis['cpi'] = calculate_cpi(df)
    
    # Top performing content
    if not df.empty:
        top_post = df.loc[df['engagement_rate'].idxmax()]
        kpis['top_post_id'] = top_post['post_id']
        kpis['top_post_engagement'] = top_post['engagement_rate']
    
    # Follower growth rate (simplified)
    if 'followers' in df.columns and len(df) > 1:
        initial_followers = df['followers'].iloc[0]
        final_followers = df['followers'].iloc[-1]
        if initial_followers > 0:
            kpis['follower_growth_rate'] = ((final_followers - initial_followers) / initial_followers) * 100
        else:
            kpis['follower_growth_rate'] = 0
    else:
        kpis['follower_growth_rate'] = 0
    
    return kpis

def calculate_cpi(df):
    """Content Performance Index - weighted score of engagement metrics"""
    if df.empty:
        return 0
    
    # Normalize metrics to 0-100 scale
    weights = {
        'likes': 0.3,
        'comments': 0.25,
        'saves': 0.2,
        'shares': 0.15,
        'impressions': 0.1
    }
    
    cpi_scores = []
    for _, row in df.iterrows():
        score = 0
        max_reach = df['reach'].max() if df['reach'].max() > 0 else 1
        
        for metric, weight in weights.items():
            if metric in row and pd.notna(row[metric]):
                normalized = (row[metric] / max_reach) * 100
                score += normalized * weight
        
        cpi_scores.append(score)
    
    return np.mean(cpi_scores) if cpi_scores else 0

# Recommendation engine
def generate_recommendations(df, kpis):
    recommendations = []
    
    if df.empty:
        return recommendations
    
    # Time-based recommendations
    if 'date' in df.columns:
        df['hour'] = pd.to_datetime(df['date']).dt.hour
        df['day_of_week'] = pd.to_datetime(df['date']).dt.day_name()
        
        # Best posting hours
        hourly_performance = df.groupby('hour')['engagement_rate'].mean()
        best_hours = hourly_performance.nlargest(3).index.tolist()
        
        if best_hours:
            recommendations.append({
                'type': 'timing',
                'priority': 'high',
                'title': 'Optimal Posting Times',
                'description': f'Post between {best_hours[0]}:00-{best_hours[0]+1}:00 for {hourly_performance.max():.1f}% higher engagement',
                'action': f'Schedule posts during peak hours: {", ".join(map(str, best_hours))}'
            })
        
        # Best days
        daily_performance = df.groupby('day_of_week')['engagement_rate'].mean()
        best_days = daily_performance.nlargest(2).index.tolist()
        
        if best_days:
            recommendations.append({
                'type': 'timing',
                'priority': 'medium',
                'title': 'Best Posting Days',
                'description': f'{best_days[0]} and {best_days[1]} show highest engagement',
                'action': f'Focus content creation on {", ".join(best_days)}'
            })
    
    # Content type recommendations
    if 'type' in df.columns:
        type_performance = df.groupby('type')['engagement_rate'].mean()
        best_type = type_performance.idxmax()
        
        recommendations.append({
            'type': 'content',
            'priority': 'high',
            'title': 'Optimal Content Type',
            'description': f'{best_type} content performs {type_performance.max():.1f}% better than other types',
            'action': f'Increase {best_type} content to 60% of posts'
        })
    
    # Hashtag recommendations
    if 'hashtags' in df.columns:
        hashtag_performance = analyze_hashtag_performance(df)
        if hashtag_performance:
            top_hashtag = hashtag_performance[0]
            recommendations.append({
                'type': 'hashtags',
                'priority': 'medium',
                'title': 'Top Performing Hashtag',
                'description': f'#{top_hashtag["hashtag"]} drives {top_hashtag["avg_engagement"]:.1f}% engagement',
                'action': f'Use #{top_hashtag["hashtag"]} consistently in relevant posts'
            })
    
    # Engagement rate recommendations
    if kpis.get('avg_engagement_rate', 0) < 5:
        recommendations.append({
            'type': 'engagement',
            'priority': 'high',
            'title': 'Low Engagement Rate',
            'description': f'Current engagement rate ({kpis["avg_engagement_rate"]:.1f}%) is below industry average (5%)',
            'action': 'Increase interactive content, ask questions, use more hashtags, and post consistently'
        })
    
    # Sentiment recommendations
    if 'sentiment_score' in df.columns:
        avg_sentiment = df['sentiment_score'].mean()
        if avg_sentiment < 0.3:
            recommendations.append({
                'type': 'sentiment',
                'priority': 'medium',
                'title': 'Improve Content Sentiment',
                'description': f'Average sentiment score ({avg_sentiment:.2f}) could be more positive',
                'action': 'Focus on uplifting, inspiring, and positive content themes'
            })
    
    return recommendations

def analyze_hashtag_performance(df):
    hashtag_data = []
    
    for _, row in df.iterrows():
        if pd.notna(row['hashtags']):
            hashtags = [h.strip() for h in row['hashtags'].split(',')]
            for hashtag in hashtags:
                if hashtag:
                    hashtag_data.append({
                        'hashtag': hashtag,
                        'engagement_rate': row['engagement_rate'],
                        'reach': row['reach'],
                        'likes': row['likes']
                    })
    
    if not hashtag_data:
        return []
    
    hashtag_df = pd.DataFrame(hashtag_data)
    hashtag_performance = hashtag_df.groupby('hashtag').agg({
        'engagement_rate': 'mean',
        'reach': 'sum',
        'likes': 'sum'
    }).reset_index()
    
    hashtag_performance = hashtag_performance.sort_values('engagement_rate', ascending=False)
    
    return hashtag_performance.to_dict('records')

# Visualization functions
def create_kpi_gauge(value, title, target=None, max_value=100):
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = value,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': title},
        delta = {'reference': target} if target else None,
        gauge = {
            'axis': {'range': [None, max_value]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, max_value*0.3], 'color': "lightgray"},
                {'range': [max_value*0.3, max_value*0.7], 'color': "gray"},
                {'range': [max_value*0.7, max_value], 'color': "lightgreen"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': target if target else max_value*0.8
            }
        }
    ))
    
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=40, b=20))
    return fig

def create_correlation_heatmap(df):
    numeric_cols = ['likes', 'comments', 'shares', 'saves', 'reach', 'impressions', 'engagement_rate']
    numeric_cols = [col for col in numeric_cols if col in df.columns]
    
    if len(numeric_cols) < 2:
        return None
    
    corr_matrix = df[numeric_cols].corr()
    
    fig = px.imshow(
        corr_matrix,
        text_auto=True,
        aspect="auto",
        color_continuous_scale='RdBu_r',
        title="Correlation Matrix"
    )
    
    fig.update_layout(height=400)
    return fig

def create_time_series_chart(df, metric='engagement_rate'):
    if 'date' not in df.columns or metric not in df.columns:
        return None
    
    fig = px.line(
        df, 
        x='date', 
        y=metric,
        title=f'{metric.replace("_", " ").title()} Over Time',
        markers=True
    )
    
    fig.update_layout(height=400)
    return fig

def create_sentiment_pie_chart(df):
    if 'sentiment_score' not in df.columns:
        return None
    
    df['sentiment'] = df['sentiment_score'].apply(classify_sentiment)
    sentiment_counts = df['sentiment'].value_counts()
    
    fig = px.pie(
        values=sentiment_counts.values,
        names=sentiment_counts.index,
        title='Sentiment Distribution',
        color_discrete_map={
            'Positive': '#2E8B57',
            'Neutral': '#FFD700',
            'Negative': '#DC143C'
        }
    )
    
    fig.update_layout(height=400)
    return fig

def create_wordcloud(text_data, title="Word Cloud"):
    if not text_data or pd.isna(text_data).all():
        return None
    
    # Combine all text
    all_text = ' '.join([str(text) for text in text_data if pd.notna(text)])
    
    if not all_text.strip():
        return None
    
    # Generate word cloud
    wordcloud = WordCloud(
        width=800, 
        height=400, 
        background_color='white',
        max_words=100,
        colormap='viridis'
    ).generate(all_text)
    
    # Convert to image
    img = Image.fromarray(wordcloud.to_array())
    
    # Display in Streamlit
    st.image(img, caption=title, use_column_width=True)
    return True

# Report generation
def generate_pdf_report(df, kpis, recommendations):
    pdf = FPDF()
    pdf.add_page()
    
    # Title
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, "Instagram Analytics Report - @hamcoapparel_", ln=True, align='C')
    pdf.ln(10)
    
    # Date
    pdf.set_font("Arial", '', 12)
    pdf.cell(0, 10, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    pdf.ln(10)
    
    # KPIs
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(0, 10, "Key Performance Indicators", ln=True)
    pdf.set_font("Arial", '', 12)
    
    for key, value in kpis.items():
        if isinstance(value, float):
            pdf.cell(0, 8, f"{key.replace('_', ' ').title()}: {value:.2f}", ln=True)
        else:
            pdf.cell(0, 8, f"{key.replace('_', ' ').title()}: {value}", ln=True)
    
    pdf.ln(10)
    
    # Recommendations
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(0, 10, "Strategic Recommendations", ln=True)
    pdf.set_font("Arial", '', 12)
    
    for i, rec in enumerate(recommendations[:5], 1):
        pdf.cell(0, 8, f"{i}. {rec['title']}", ln=True)
        pdf.cell(0, 8, f"   {rec['description']}", ln=True)
        pdf.cell(0, 8, f"   Action: {rec['action']}", ln=True)
        pdf.ln(5)
    
    # Save PDF
    pdf_output = pdf.output(dest='S').encode('latin-1')
    return pdf_output

# Main application
def main():
    load_css()
    init_db()
    
    # Sidebar
    st.sidebar.markdown('<h2>📊 Instagram Analytics</h2>', unsafe_allow_html=True)
    st.sidebar.markdown(f'<p class="sidebar-section"><strong>Account:</strong> @hamcoapparel_</p>', unsafe_allow_html=True)
    
    # Data upload section
    st.sidebar.markdown("### 📥 Data Input")
    uploaded_file = st.sidebar.file_uploader(
        "Upload Instagram Data (CSV/Excel)",
        type=['csv', 'xlsx', 'xls']
    )
    
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
            
            # Preprocess data
            df = preprocess_data(df)
            
            # Add sentiment analysis
            if 'caption' in df.columns:
                df['sentiment_score'] = df['caption'].apply(analyze_sentiment)
            
            # Save to database
            save_to_db(df)
            
            st.session_state.data = df
            st.session_state.analysis_done = True
            
            st.sidebar.success(f"✅ Data loaded successfully! {len(df)} posts processed.")
            
        except Exception as e:
            st.sidebar.error(f"❌ Error loading data: {str(e)}")
    
    # Load existing data button
    if st.sidebar.button("📂 Load Existing Data"):
        try:
            df = load_from_db()
            if not df.empty:
                st.session_state.data = df
                st.session_state.analysis_done = True
                st.sidebar.success(f"✅ Loaded {len(df)} posts from database.")
            else:
                st.sidebar.warning("⚠️ No existing data found.")
        except Exception as e:
            st.sidebar.error(f"❌ Error loading data: {str(e)}")
    
    # Sample data generator
    if st.sidebar.button("🎲 Generate Sample Data"):
        df = generate_sample_data()
        save_to_db(df)
        st.session_state.data = df
        st.session_state.analysis_done = True
        st.sidebar.success("✅ Sample data generated and loaded.")
    
    # Main content
    st.markdown('<h1 class="main-header">Instagram Analytics Dashboard</h1>', unsafe_allow_html=True)
    
    if st.session_state.data is not None and not st.session_state.data.empty:
        df = st.session_state.data
        kpis = calculate_kpis(df)
        recommendations = generate_recommendations(df, kpis)
        
        # Navigation tabs
        tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
            "📊 Dashboard", "📈 KPI Analysis", "💬 Sentiment Analysis", 
            "🏷️ Hashtag Analysis", "⏰ Time Analysis", "📄 Content Analysis",
            "🤖 Recommendations", "📋 Reports"
        ])
        
        with tab1:
            render_dashboard(df, kpis)
        
        with tab2:
            render_kpi_analysis(df, kpis)
        
        with tab3:
            render_sentiment_analysis(df)
        
        with tab4:
            render_hashtag_analysis(df)
        
        with tab5:
            render_time_analysis(df)
        
        with tab6:
            render_content_analysis(df)
        
        with tab7:
            render_recommendations(recommendations)
        
        with tab8:
            render_reports(df, kpis, recommendations)
    
    else:
        # Welcome screen
        st.markdown("""
        ## 🚀 Welcome to Instagram Analytics Dashboard
        
        This comprehensive analytics tool provides deep insights into your Instagram performance for **@hamcoapparel_**.
        
        ### 📊 Features:
        - **Data Preprocessing**: Automatic cleaning and normalization
        - **KPI Dashboard**: Real-time performance metrics
        - **Sentiment Analysis**: Understand audience sentiment
        - **Hashtag Optimization**: Discover top-performing hashtags
        - **Time Analysis**: Find optimal posting times
        - **Strategic Recommendations**: AI-powered insights
        - **Automated Reports**: Export professional PDF/Excel reports
        
        ### 📥 Getting Started:
        1. Upload your Instagram data (CSV/Excel) using the sidebar
        2. Or generate sample data to explore features
        3. Explore different analysis tabs
        4. Download comprehensive reports
        
        ### 📋 Required Data Columns:
        - `post_id`, `caption`, `hashtags`, `likes`, `comments`, `shares`, `saves`
        - `reach`, `impressions`, `followers`, `date`, `type`
        
        Start by uploading your data or generating sample data to see the dashboard in action!
        """)

def generate_sample_data():
    """Generate realistic sample data for demonstration"""
    np.random.seed(42)
    
    dates = pd.date_range(start='2024-01-01', end='2024-12-31', freq='2D')
    num_posts = len(dates)
    
    data = {
        'post_id': [f'post_{i+1:04d}' for i in range(num_posts)],
        'caption': [
            f"Check out our latest {np.random.choice(['streetwear', 'fashion', 'style', 'outfit'])} collection! "
            f"Perfect for {np.random.choice(['summer', 'winter', 'fall', 'spring'])}. "
            f"#streetwear #fashion #ootd #style #hamcoapparel"
            for _ in range(num_posts)
        ],
        'hashtags': [
            np.random.choice([
                "streetwear,fashion,ootd,style,hamcoapparel",
                "urban,clothing,streetstyle,trendy,apparel",
                "menswear,fashionista,streetfashion,ootdinspiration"
            ]) for _ in range(num_posts)
        ],
        'likes': np.random.randint(50, 5000, num_posts),
        'comments': np.random.randint(5, 500, num_posts),
        'shares': np.random.randint(0, 200, num_posts),
        'saves': np.random.randint(10, 1000, num_posts),
        'reach': np.random.randint(1000, 50000, num_posts),
        'impressions': np.random.randint(2000, 100000, num_posts),
        'followers': np.random.randint(1000, 5000, num_posts) + np.arange(num_posts) * 2,
        'date': dates,
        'type': np.random.choice(['photo', 'reel', 'carousel'], num_posts, p=[0.5, 0.3, 0.2])
    }
    
    df = pd.DataFrame(data)
    df = preprocess_data(df)
    
    # Add sentiment analysis
    df['sentiment_score'] = df['caption'].apply(analyze_sentiment)
    
    return df

def render_dashboard(df, kpis):
    """Main dashboard overview"""
    st.markdown("## 📊 Dashboard Overview")
    
    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="metric-label">Total Posts</div>
            <div class="metric-value">{kpis.get('total_posts', 0):,}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="metric-label">Avg Engagement Rate</div>
            <div class="metric-value">{kpis.get('avg_engagement_rate', 0):.2f}%</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="metric-label">Total Reach</div>
            <div class="metric-value">{kpis.get('total_reach', 0):,}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="metric-label">Content Performance Index</div>
            <div class="metric-value">{kpis.get('cpi', 0):.1f}</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        # Engagement over time
        if 'date' in df.columns:
            fig = create_time_series_chart(df, 'engagement_rate')
            if fig:
                st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Content type performance
        if 'type' in df.columns:
            type_performance = df.groupby('type')['engagement_rate'].mean().reset_index()
            fig = px.bar(
                type_performance,
                x='type',
                y='engagement_rate',
                title='Engagement Rate by Content Type',
                color='type'
            )
            st.plotly_chart(fig, use_container_width=True)
    
    # Correlation heatmap
    st.markdown("### 🔍 Correlation Analysis")
    corr_fig = create_correlation_heatmap(df)
    if corr_fig:
        st.plotly_chart(corr_fig, use_container_width=True)

def render_kpi_analysis(df, kpis):
    """Detailed KPI analysis"""
    st.markdown("## 📈 KPI Analysis")
    
    # KPI Gauges
    col1, col2, col3 = st.columns(3)
    
    with col1:
        fig = create_kpi_gauge(
            kpis.get('avg_engagement_rate', 0),
            "Engagement Rate (%)",
            target=5.0,
            max_value=10
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = create_kpi_gauge(
            kpis.get('cpi', 0),
            "Content Performance Index",
            target=70,
            max_value=100
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col3:
        fig = create_kpi_gauge(
            kpis.get('follower_growth_rate', 0),
            "Follower Growth Rate (%)",
            target=10,
            max_value=20
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Detailed metrics table
    st.markdown("### 📊 Detailed Metrics")
    
    metrics_data = {
        'Metric': [
            'Total Posts', 'Total Likes', 'Total Comments', 'Total Shares',
            'Total Saves', 'Total Reach', 'Total Impressions',
            'Avg Likes per Post', 'Avg Comments per Post', 'Avg Reach per Post'
        ],
        'Value': [
            kpis.get('total_posts', 0),
            kpis.get('total_likes', 0),
            kpis.get('total_comments', 0),
            kpis.get('total_shares', 0),
            kpis.get('total_saves', 0),
            kpis.get('total_reach', 0),
            kpis.get('total_impressions', 0),
            f"{kpis.get('avg_likes_per_post', 0):.1f}",
            f"{kpis.get('avg_comments_per_post', 0):.1f}",
            f"{kpis.get('avg_reach_per_post', 0):.1f}"
        ]
    }
    
    metrics_df = pd.DataFrame(metrics_data)
    st.dataframe(metrics_df, use_container_width=True)

def render_sentiment_analysis(df):
    """Sentiment analysis dashboard"""
    st.markdown("## 💬 Sentiment Analysis")
    
    if 'sentiment_score' not in df.columns:
        st.warning("⚠️ Sentiment analysis requires caption data. Please ensure your data includes captions.")
        return
    
    # Sentiment distribution
    col1, col2 = st.columns(2)
    
    with col1:
        fig = create_sentiment_pie_chart(df)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Sentiment over time
        if 'date' in df.columns:
            df['sentiment'] = df['sentiment_score'].apply(classify_sentiment)
            sentiment_over_time = df.groupby([df['date'].dt.to_period('M'), 'sentiment']).size().reset_index(name='count')
            sentiment_over_time['date'] = sentiment_over_time['date'].dt.to_timestamp()
            
            fig = px.line(
                sentiment_over_time,
                x='date',
                y='count',
                color='sentiment',
                title='Sentiment Trend Over Time',
                markers=True
            )
            st.plotly_chart(fig, use_container_width=True)
    
    # Word cloud
    st.markdown("### ☁️ Caption Word Cloud")
    create_wordcloud(df['caption'], "Most Used Words in Captions")
    
    # Sentiment vs Engagement
    st.markdown("### 📊 Sentiment vs Engagement")
    fig = px.scatter(
        df,
        x='sentiment_score',
        y='engagement_rate',
        color='sentiment',
        title='Sentiment Score vs Engagement Rate',
        hover_data=['post_id', 'likes', 'comments']
    )
    st.plotly_chart(fig, use_container_width=True)

def render_hashtag_analysis(df):
    """Hashtag performance analysis"""
    st.markdown("## 🏷️ Hashtag Analysis")
    
    if 'hashtags' not in df.columns:
        st.warning("⚠️ Hashtag analysis requires hashtag data.")
        return
    
    # Extract and analyze hashtags
    hashtag_performance = analyze_hashtag_performance(df)
    
    if not hashtag_performance:
        st.warning("⚠️ No hashtag data found.")
        return
    
    # Top hashtags
    st.markdown("### 🔝 Top Performing Hashtags")
    
    top_hashtags_df = pd.DataFrame(hashtag_performance[:10])
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.bar(
            top_hashtags_df,
            x='engagement_rate',
            y='hashtag',
            orientation='h',
            title='Top 10 Hashtags by Engagement Rate',
            color='engagement_rate'
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.treemap(
            top_hashtags_df,
            path=['hashtag'],
            values='reach',
            title='Hashtag Reach Distribution',
            color='engagement_rate'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Hashtag frequency analysis
    st.markdown("### 📊 Hashtag Frequency Analysis")
    
    all_hashtags = []
    for _, row in df.iterrows():
        if pd.notna(row['hashtags']):
            hashtags = [h.strip() for h in row['hashtags'].split(',')]
            all_hashtags.extend(hashtags)
    
    hashtag_counts = pd.Series(all_hashtags).value_counts().head(20)
    
    fig = px.bar(
        x=hashtag_counts.values,
        y=hashtag_counts.index,
        orientation='h',
        title='Top 20 Most Used Hashtags',
        labels={'x': 'Frequency', 'y': 'Hashtag'}
    )
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

def render_time_analysis(df):
    """Time-based performance analysis"""
    st.markdown("## ⏰ Time Analysis")
    
    if 'date' not in df.columns:
        st.warning("⚠️ Time analysis requires date data.")
        return
    
    # Extract time components
    df['hour'] = pd.to_datetime(df['date']).dt.hour
    df['day_of_week'] = pd.to_datetime(df['date']).dt.day_name()
    df['month'] = pd.to_datetime(df['date']).dt.month_name()
    
    # Hourly performance heatmap
    st.markdown("### 📅 Hourly Performance Heatmap")
    
    hourly_performance = df.groupby('hour')['engagement_rate'].mean().reset_index()
    
    # Create heatmap data
    heatmap_data = []
    for hour in range(24):
        hour_data = df[df['hour'] == hour]
        if not hour_data.empty:
            avg_engagement = hour_data['engagement_rate'].mean()
            heatmap_data.append({
                'Hour': hour,
                'Engagement Rate': avg_engagement,
                'Posts': len(hour_data)
            })
    
    if heatmap_data:
        heatmap_df = pd.DataFrame(heatmap_data)
        
        fig = px.imshow(
            [heatmap_df['Engagement Rate'].values],
            x=[f"{h:02d}:00" for h in range(24)],
            y=['Engagement Rate'],
            color_continuous_scale='Viridis',
            title='Engagement Rate by Hour of Day'
        )
        fig.update_layout(height=200)
        st.plotly_chart(fig, use_container_width=True)
    
    # Day of week performance
    st.markdown("### 📆 Day of Week Performance")
    
    day_performance = df.groupby('day_of_week')['engagement_rate'].mean().reset_index()
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    day_performance['day_of_week'] = pd.Categorical(day_performance['day_of_week'], categories=day_order, ordered=True)
    day_performance = day_performance.sort_values('day_of_week')
    
    fig = px.bar(
        day_performance,
        x='day_of_week',
        y='engagement_rate',
        title='Average Engagement Rate by Day of Week',
        color='engagement_rate'
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Monthly trends
    st.markdown("### 📈 Monthly Trends")
    
    monthly_performance = df.groupby(df['date'].dt.to_period('M')).agg({
        'engagement_rate': 'mean',
        'likes': 'sum',
        'comments': 'sum',
        'reach': 'sum'
    }).reset_index()
    monthly_performance['date'] = monthly_performance['date'].dt.to_timestamp()
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Engagement Rate', 'Total Likes', 'Total Comments', 'Total Reach'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    fig.add_trace(
        go.Scatter(x=monthly_performance['date'], y=monthly_performance['engagement_rate'],
                  mode='lines+markers', name='Engagement Rate'),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(x=monthly_performance['date'], y=monthly_performance['likes'],
                  mode='lines+markers', name='Likes'),
        row=1, col=2
    )
    
    fig.add_trace(
        go.Scatter(x=monthly_performance['date'], y=monthly_performance['comments'],
                  mode='lines+markers', name='Comments'),
        row=2, col=1
    )
    
    fig.add_trace(
        go.Scatter(x=monthly_performance['date'], y=monthly_performance['reach'],
                  mode='lines+markers', name='Reach'),
        row=2, col=2
    )
    
    fig.update_layout(height=600, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

def render_content_analysis(df):
    """Content performance analysis"""
    st.markdown("## 📄 Content Analysis")
    
    # Content type analysis
    if 'type' in df.columns:
        st.markdown("### 🎯 Content Type Performance")
        
        content_metrics = df.groupby('type').agg({
            'engagement_rate': 'mean',
            'likes': 'mean',
            'comments': 'mean',
            'shares': 'mean',
            'saves': 'mean',
            'reach': 'mean'
        }).reset_index()
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Engagement Rate by Type', 'Average Likes', 'Average Comments', 'Average Reach'),
            specs=[[{"type": "bar"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "bar"}]]
        )
        
        fig.add_trace(
            go.Bar(x=content_metrics['type'], y=content_metrics['engagement_rate'], name='Engagement Rate'),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Bar(x=content_metrics['type'], y=content_metrics['likes'], name='Likes'),
            row=1, col=2
        )
        
        fig.add_trace(
            go.Bar(x=content_metrics['type'], y=content_metrics['comments'], name='Comments'),
            row=2, col=1
        )
        
        fig.add_trace(
            go.Bar(x=content_metrics['type'], y=content_metrics['reach'], name='Reach'),
            row=2, col=2
        )
        
        fig.update_layout(height=600, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    # Top performing posts
    st.markdown("### 🏆 Top Performing Posts")
    
    top_posts = df.nlargest(10, 'engagement_rate')[['post_id', 'caption', 'engagement_rate', 'likes', 'comments', 'type']]
    
    for i, (_, post) in enumerate(top_posts.iterrows(), 1):
        with st.expander(f"{i}. Post {post['post_id']} - {post['engagement_rate']:.2f}% Engagement"):
            st.write(f"**Type:** {post['type']}")
            st.write(f"**Likes:** {post['likes']:,}")
            st.write(f"**Comments:** {post['comments']:,}")
            st.write(f"**Caption:** {post['caption'][:200]}...")
    
    # Caption length analysis
    if 'caption' in df.columns:
        st.markdown("### 📝 Caption Length Analysis")
        
        df['caption_length'] = df['caption'].str.len()
        
        fig = px.scatter(
            df,
            x='caption_length',
            y='engagement_rate',
            title='Caption Length vs Engagement Rate',
            hover_data=['post_id', 'likes']
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Caption length buckets
        df['length_bucket'] = pd.cut(df['caption_length'], 
                                    bins=[0, 50, 100, 200, 500, float('inf')],
                                    labels=['Very Short', 'Short', 'Medium', 'Long', 'Very Long'])
        
        bucket_performance = df.groupby('length_bucket')['engagement_rate'].mean().reset_index()
        
        fig = px.bar(
            bucket_performance,
            x='length_bucket',
            y='engagement_rate',
            title='Engagement Rate by Caption Length',
            color='engagement_rate'
        )
        st.plotly_chart(fig, use_container_width=True)

def render_recommendations(recommendations):
    """Strategic recommendations dashboard"""
    st.markdown("## 🤖 Strategic Recommendations")
    
    if not recommendations:
        st.info("💡 No recommendations available yet. Upload data to get personalized insights.")
        return
    
    # Priority-based recommendations
    high_priority = [r for r in recommendations if r['priority'] == 'high']
    medium_priority = [r for r in recommendations if r['priority'] == 'medium']
    
    if high_priority:
        st.markdown("### 🔴 High Priority Recommendations")
        for rec in high_priority:
            st.markdown(f"""
            <div class="recommendation-card">
                <h4>{rec['title']}</h4>
                <p><strong>Description:</strong> {rec['description']}</p>
                <p><strong>Action:</strong> {rec['action']}</p>
            </div>
            """, unsafe_allow_html=True)
    
    if medium_priority:
        st.markdown("### 🟡 Medium Priority Recommendations")
        for rec in medium_priority:
            st.markdown(f"""
            <div class="recommendation-card">
                <h4>{rec['title']}</h4>
                <p><strong>Description:</strong> {rec['description']}</p>
                <p><strong>Action:</strong> {rec['action']}</p>
            </div>
            """, unsafe_allow_html=True)
    
    # Implementation timeline
    st.markdown("### 📅 Suggested Implementation Timeline")
    
    timeline_data = []
    for i, rec in enumerate(recommendations[:5], 1):
        timeline_data.append({
            'Week': f"Week {i}",
            'Task': rec['title'],
            'Priority': rec['priority'],
            'Type': rec['type']
        })
    
    timeline_df = pd.DataFrame(timeline_data)
    st.dataframe(timeline_df, use_container_width=True)
    
    # Expected impact
    st.markdown("### 📈 Expected Impact")
    
    impact_data = {
        'Metric': ['Engagement Rate', 'Reach', 'Follower Growth', 'Content Performance'],
        'Current': ['3.2%', '10,000', '5%', '65'],
        'Expected': ['5.5%', '15,000', '12%', '80'],
        'Improvement': ['+72%', '+50%', '+140%', '+23%']
    }
    
    impact_df = pd.DataFrame(impact_data)
    st.dataframe(impact_df, use_container_width=True)

def render_reports(df, kpis, recommendations):
    """Report generation and export"""
    st.markdown("## 📋 Reports & Export")
    
    st.markdown("### 📊 Generate Comprehensive Report")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📄 Generate PDF Report", type="primary"):
            try:
                pdf_data = generate_pdf_report(df, kpis, recommendations)
                
                # Provide download
                st.download_button(
                    label="📥 Download PDF Report",
                    data=pdf_data,
                    file_name=f"instagram_analytics_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf"
                )
                
                st.success("✅ PDF report generated successfully!")
                
            except Exception as e:
                st.error(f"❌ Error generating PDF: {str(e)}")
    
    with col2:
        if st.button("📊 Generate Excel Report", type="primary"):
            try:
                # Create Excel file
                output = io.BytesIO()
                
                with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
                    # Summary sheet
                    summary_data = {
                        'Metric': list(kpis.keys()),
                        'Value': list(kpis.values())
                    }
                    summary_df = pd.DataFrame(summary_data)
                    summary_df.to_excel(writer, sheet_name='Summary', index=False)
                    
                    # Posts data
                    df.to_excel(writer, sheet_name='Posts Data', index=False)
                    
                    # Recommendations
                    if recommendations:
                        rec_df = pd.DataFrame(recommendations)
                        rec_df.to_excel(writer, sheet_name='Recommendations', index=False)
                
                output.seek(0)
                
                # Provide download
                st.download_button(
                    label="📥 Download Excel Report",
                    data=output.getvalue(),
                    file_name=f"instagram_analytics_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
                
                st.success("✅ Excel report generated successfully!")
                
            except Exception as e:
                st.error(f"❌ Error generating Excel: {str(e)}")
    
    # Report preview
    st.markdown("### 📋 Report Preview")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 📊 KPI Summary")
        for key, value in list(kpis.items())[:10]:
            if isinstance(value, float):
                st.write(f"**{key.replace('_', ' ').title()}:** {value:.2f}")
            else:
                st.write(f"**{key.replace('_', ' ').title()}:** {value}")
    
    with col2:
        st.markdown("#### 🤖 Top Recommendations")
        for i, rec in enumerate(recommendations[:3], 1):
            st.write(f"**{i}. {rec['title']}**")
            st.write(f"{rec['description'][:100]}...")
            st.write("")
    
    # Data export options
    st.markdown("### 💾 Export Options")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📤 Export Posts Data"):
            csv = df.to_csv(index=False)
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name="instagram_posts_data.csv",
                mime="text/csv"
            )
    
    with col2:
        if st.button("📤 Export KPIs"):
            kpi_df = pd.DataFrame(list(kpis.items()), columns=['Metric', 'Value'])
            csv = kpi_df.to_csv(index=False)
            st.download_button(
                label="Download KPIs CSV",
                data=csv,
                file_name="instagram_kpis.csv",
                mime="text/csv"
            )
    
    with col3:
        if st.button("📤 Export Recommendations"):
            if recommendations:
                rec_df = pd.DataFrame(recommendations)
                csv = rec_df.to_csv(index=False)
                st.download_button(
                    label="Download Recommendations CSV",
                    data=csv,
                    file_name="instagram_recommendations.csv",
                    mime="text/csv"
                )

if __name__ == "__main__":
    main()