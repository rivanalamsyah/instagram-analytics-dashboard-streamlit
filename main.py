"""
Main Streamlit application for Instagram Analytics Dashboard
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from PIL import Image
import io
import base64
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from modules.data_preprocessing import preprocess_instagram_data, generate_sample_data
from modules.database import InstagramDatabase
from modules.statistical_analysis import analyze_instagram_statistics
from modules.sentiment_analysis import analyze_sentiment, generate_sentiment_report
from modules.content_analysis import analyze_hashtags, analyze_captions
from modules.time_analysis import analyze_posting_times, generate_timing_insights
from modules.kpi_analysis import calculate_instagram_kpis, get_kpi_summary
from modules.recommendation_engine import generate_strategic_recommendations
from modules.report_generator import generate_all_reports

# Configure page
st.set_page_config(
    page_title="Instagram Analytics Dashboard - @hamcoapparel_",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
def load_custom_css():
    theme = st.session_state.theme

    if theme == 'dark':
        css = """
        <style>
            [data-testid="stAppViewContainer"] {
                background-color: #1e1e1e;
                color: #ffffff;
            }
            [data-testid="stSidebar"] {
                background-color: #2d2d2d;
                color: #ffffff;
            }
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
                box-shadow: 0 4px 15px rgba(0,0,0,0.3);
                transition: transform 0.3s ease;
                margin-bottom: 1rem;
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
            .insight-box {
                background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
                padding: 1.5rem;
                border-radius: 15px;
                color: white;
                margin: 1rem 0;
            }
            .recommendation-card {
                background: #2d4a22;
                border-left: 4px solid #4caf50;
                padding: 1rem;
                margin: 0.5rem 0;
                border-radius: 5px;
                color: #ffffff;
            }
            .warning-card {
                background: #4a3c1d;
                border-left: 4px solid #ff9800;
                padding: 1rem;
                margin: 0.5rem 0;
                border-radius: 5px;
                color: #ffffff;
            }
            .high-priority {
                border-left: 4px solid #f44336;
                background: #4a1c1c;
            }
            .medium-priority {
                border-left: 4px solid #ff9800;
                background: #4a3c1d;
            }
            .low-priority {
                border-left: 4px solid #4caf50;
                background: #2d4a22;
            }
            .stTabs [data-baseweb="tab-list"] {
                background-color: #2d2d2d;
                border-radius: 10px;
                padding: 0.5rem;
            }
            .stTabs [data-baseweb="tab"] {
                border-radius: 8px;
                padding: 0.5rem 1rem;
                font-weight: 600;
                color: #ffffff;
            }
            .sidebar-section {
                background: #3d3d3d;
                padding: 1rem;
                border-radius: 10px;
                margin-bottom: 1rem;
                color: #ffffff;
            }
            .stMarkdown, .stText, p, div {
                color: #ffffff !important;
            }
            .stDataFrame {
                background-color: #2d2d2d !important;
            }
            .stDataFrame tbody tr {
                color: #ffffff !important;
            }
            .stDataFrame thead th {
                background-color: #3d3d3d !important;
                color: #ffffff !important;
            }
        </style>
        """
    else:
        css = """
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
                margin-bottom: 1rem;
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
            .high-priority {
                border-left: 4px solid #f44336;
                background: #ffebee;
            }
            .medium-priority {
                border-left: 4px solid #ff9800;
                background: #fff3e0;
            }
            .low-priority {
                border-left: 4px solid #4caf50;
                background: #e8f5e8;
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
            .sidebar-section {
                background: #f8f9fa;
                padding: 1rem;
                border-radius: 10px;
                margin-bottom: 1rem;
            }
        </style>
        """

    st.markdown(css, unsafe_allow_html=True)

# Initialize session state
def init_session_state():
    """Initialize session state variables"""
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'analysis_results' not in st.session_state:
        st.session_state.analysis_results = {}
    if 'kpis' not in st.session_state:
        st.session_state.kpis = {}
    if 'recommendations' not in st.session_state:
        st.session_state.recommendations = {}
    if 'db' not in st.session_state:
        st.session_state.db = InstagramDatabase()
    if 'theme' not in st.session_state:
        st.session_state.theme = 'light'

# Data loading functions
def load_data_from_file(uploaded_file):
    """Load data from uploaded file"""
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(uploaded_file)
        else:
            st.error("❌ Unsupported file format. Please upload CSV or Excel files.")
            return None
        
        # Preprocess data
        cleaned_df, preprocessing_report = preprocess_instagram_data(df)
        
        # Add sentiment analysis
        cleaned_df = analyze_sentiment(cleaned_df)
        
        # Save to database
        st.session_state.db.save_posts(cleaned_df)
        
        st.session_state.data = cleaned_df
        st.success(f"✅ Successfully loaded and processed {len(cleaned_df)} posts!")
        
        # Show preprocessing report
        with st.expander("📋 Data Processing Report"):
            st.json(preprocessing_report)
        
        return cleaned_df
        
    except Exception as e:
        st.error(f"❌ Error loading data: {str(e)}")
        return None

def load_sample_data():
    """Load sample data for demonstration"""
    try:
        sample_df = generate_sample_data(100)
        
        # Add sentiment analysis
        sample_df = analyze_sentiment(sample_df)
        
        # Save to database
        st.session_state.db.save_posts(sample_df)
        
        st.session_state.data = sample_df
        st.success("✅ Sample data generated successfully!")
        return sample_df
        
    except Exception as e:
        st.error(f"❌ Error generating sample data: {str(e)}")
        return None

def load_data_from_database():
    """Load data from database"""
    try:
        df = st.session_state.db.load_posts()
        if not df.empty:
            st.session_state.data = df
            st.success(f"✅ Loaded {len(df)} posts from database!")
            return df
        else:
            st.warning("⚠️ No data found in database.")
            return None
    except Exception as e:
        st.error(f"❌ Error loading from database: {str(e)}")
        return None

# Analysis functions
def run_comprehensive_analysis(df):
    """Run comprehensive analysis on the data"""
    with st.spinner("🔄 Running comprehensive analysis..."):
        try:
            # Statistical analysis
            statistical_results = analyze_instagram_statistics(df)
            
            # Sentiment analysis
            sentiment_results = generate_sentiment_report(df)
            
            # Content analysis
            hashtag_results = analyze_hashtags(df)
            caption_results = analyze_captions(df)
            
            # Time analysis
            time_results = analyze_posting_times(df)
            
            # KPI analysis
            kpis = calculate_instagram_kpis(df)
            
            # Generate recommendations
            recommendations = generate_strategic_recommendations(
                df, kpis, 
                {'hashtag': hashtag_results, 'caption': caption_results}, 
                time_results
            )
            
            # Store results in session state
            st.session_state.analysis_results = {
                'statistical': statistical_results,
                'sentiment': sentiment_results,
                'hashtag': hashtag_results,
                'caption': caption_results,
                'time': time_results
            }
            st.session_state.kpis = kpis
            st.session_state.recommendations = recommendations
            
            st.success("✅ Analysis completed successfully!")
            return True
            
        except Exception as e:
            st.error(f"❌ Error during analysis: {str(e)}")
            return False

# Visualization functions
def create_kpi_gauge(value, title, target=None, max_value=100):
    """Create KPI gauge chart"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title},
        delta={'reference': target} if target else None,
        gauge={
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
    """Create correlation heatmap"""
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

def create_sentiment_pie_chart(df):
    """Create sentiment pie chart"""
    if 'sentiment_label' not in df.columns:
        return None
    
    sentiment_counts = df['sentiment_label'].value_counts()
    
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

def create_wordcloud_text(text_data, title="Word Cloud"):
    """Create word cloud from text data"""
    if text_data.empty or pd.isna(text_data).all():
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
    return img

# Page rendering functions
def render_dashboard():
    """Render main dashboard"""
    st.markdown('<h1 class="main-header">📊 Instagram Analytics Dashboard</h1>', unsafe_allow_html=True)
    
    if st.session_state.data is None or st.session_state.data.empty:
        render_welcome_screen()
        return
    
    df = st.session_state.data
    kpis = st.session_state.kpis
    
    # KPI Cards
    st.markdown("### 🎯 Key Performance Indicators")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if 'basic_metrics' in kpis:
            basic = kpis['basic_metrics']
            st.markdown(f"""
            <div class="kpi-card">
                <div class="metric-label">Total Posts</div>
                <div class="metric-value">{basic.get('total_posts', 0):,}</div>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        if 'basic_metrics' in kpis:
            basic = kpis['basic_metrics']
            st.markdown(f"""
            <div class="kpi-card">
                <div class="metric-label">Avg Engagement Rate</div>
                <div class="metric-value">{basic.get('avg_engagement_rate', 0):.2f}%</div>
            </div>
            """, unsafe_allow_html=True)
    
    with col3:
        if 'basic_metrics' in kpis:
            basic = kpis['basic_metrics']
            st.markdown(f"""
            <div class="kpi-card">
                <div class="metric-label">Total Reach</div>
                <div class="metric-value">{basic.get('total_reach', 0):,}</div>
            </div>
            """, unsafe_allow_html=True)
    
    with col4:
        if 'overall_performance_score' in kpis:
            overall = kpis['overall_performance_score']
            st.markdown(f"""
            <div class="kpi-card">
                <div class="metric-label">Performance Score</div>
                <div class="metric-value">{overall.get('overall_score', 0):.1f}</div>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        # Engagement over time
        if 'date' in df.columns and 'engagement_rate' in df.columns:
            df_time = df.copy()
            df_time['date'] = pd.to_datetime(df_time['date'])
            df_time = df_time.sort_values('date')
            
            fig = px.line(
                df_time, 
                x='date', 
                y='engagement_rate',
                title='Engagement Rate Over Time',
                markers=True
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Content type performance
        if 'type' in df.columns and 'engagement_rate' in df.columns:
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

def render_kpi_analysis():
    """Render KPI analysis page"""
    st.markdown("## 📈 KPI Analysis")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please load data first to view KPI analysis.")
        return
    
    kpis = st.session_state.kpis
    
    # KPI Gauges
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if 'basic_metrics' in kpis:
            engagement_rate = kpis['basic_metrics'].get('avg_engagement_rate', 0)
            fig = create_kpi_gauge(
                engagement_rate,
                "Engagement Rate (%)",
                target=5.0,
                max_value=10
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        if 'content_performance' in kpis:
            cpi = kpis['content_performance'].get('avg_cpi', 0)
            fig = create_kpi_gauge(
                cpi,
                "Content Performance Index",
                target=70,
                max_value=100
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with col3:
        if 'growth_metrics' in kpis:
            growth_rate = kpis['growth_metrics'].get('follower_growth_rate', 0)
            fig = create_kpi_gauge(
                growth_rate,
                "Follower Growth Rate (%)",
                target=10,
                max_value=20
            )
            st.plotly_chart(fig, use_container_width=True)
    
    # Detailed metrics table
    st.markdown("### 📊 Detailed Metrics")
    
    if 'basic_metrics' in kpis:
        basic = kpis['basic_metrics']
        metrics_data = {
            'Metric': [
                'Total Posts', 'Total Likes', 'Total Comments', 'Total Shares',
                'Total Saves', 'Total Reach', 'Total Impressions',
                'Avg Likes per Post', 'Avg Comments per Post', 'Avg Reach per Post'
            ],
            'Value': [
                basic.get('total_posts', 0),
                basic.get('total_likes', 0),
                basic.get('total_comments', 0),
                basic.get('total_shares', 0),
                basic.get('total_saves', 0),
                basic.get('total_reach', 0),
                basic.get('total_impressions', 0),
                f"{basic.get('avg_likes_per_post', 0):.1f}",
                f"{basic.get('avg_comments_per_post', 0):.1f}",
                f"{basic.get('avg_reach_per_post', 0):.1f}"
            ]
        }
        
        metrics_df = pd.DataFrame(metrics_data)
        st.dataframe(metrics_df, use_container_width=True)

def render_sentiment_analysis():
    """Render sentiment analysis page"""
    st.markdown("## 💬 Sentiment Analysis")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please load data first to view sentiment analysis.")
        return
    
    df = st.session_state.data
    sentiment_results = st.session_state.analysis_results.get('sentiment', {})
    
    # Sentiment distribution
    col1, col2 = st.columns(2)
    
    with col1:
        fig = create_sentiment_pie_chart(df)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        if 'sentiment_distribution' in sentiment_results:
            dist = sentiment_results['sentiment_distribution']
            st.markdown("### 📊 Sentiment Distribution")
            
            for sentiment, stats in dist.get('distribution', {}).items():
                percentage = dist.get('percentages', {}).get(sentiment, 0)
                st.metric(sentiment, f"{stats} ({percentage:.1f}%)")
    
    # Word cloud
    st.markdown("### ☁️ Caption Word Cloud")
    wordcloud_img = create_wordcloud_text(df['caption'], "Most Used Words in Captions")
    if wordcloud_img:
        st.image(wordcloud_img, caption="Caption Word Cloud", use_column_width=True)
    
    # Sentiment vs Engagement
    st.markdown("### 📊 Sentiment vs Engagement")
    if 'sentiment_score' in df.columns and 'engagement_rate' in df.columns:
        fig = px.scatter(
            df,
            x='sentiment_score',
            y='engagement_rate',
            color='sentiment_label',
            title='Sentiment Score vs Engagement Rate',
            hover_data=['post_id', 'likes', 'comments']
        )
        st.plotly_chart(fig, use_container_width=True)

def render_hashtag_analysis():
    """Render hashtag analysis page"""
    st.markdown("## 🏷️ Hashtag Analysis")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please load data first to view hashtag analysis.")
        return
    
    hashtag_results = st.session_state.analysis_results.get('hashtag', {})
    
    if 'error' in hashtag_results:
        st.error(f"❌ {hashtag_results['error']}")
        return
    
    # Top hashtags
    st.markdown("### 🔝 Top Performing Hashtags")
    
    if 'top_hashtags' in hashtag_results:
        top_hashtags_df = pd.DataFrame(hashtag_results['top_hashtags'])
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.bar(
                top_hashtags_df.head(10),
                x='engagement_rate_mean',
                y='hashtag',
                orientation='h',
                title='Top 10 Hashtags by Engagement Rate',
                color='engagement_rate_mean'
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            if len(top_hashtags_df) > 0:
                fig = px.treemap(
                    top_hashtags_df.head(15),
                    path=['hashtag'],
                    values='reach_sum',
                    title='Hashtag Reach Distribution',
                    color='engagement_rate_mean'
                )
                st.plotly_chart(fig, use_container_width=True)
    
    # Hashtag combinations
    if 'hashtag_combinations' in hashtag_results:
        st.markdown("### 🔗 Hashtag Combinations")
        combinations = hashtag_results['hashtag_combinations']
        
        if 'top_combinations' in combinations:
            combo_df = pd.DataFrame(combinations['top_combinations'])
            st.dataframe(combo_df, use_container_width=True)

def render_time_analysis():
    """Render time analysis page"""
    st.markdown("## ⏰ Time Analysis")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please load data first to view time analysis.")
        return
    
    df = st.session_state.data
    time_results = st.session_state.analysis_results.get('time', {})
    
    # Hourly performance
    if 'hourly' in time_results:
        st.markdown("### 📅 Hourly Performance")
        
        hourly_stats = pd.DataFrame(time_results['hourly']['hourly_stats'])
        
        fig = px.bar(
            hourly_stats,
            x='hour',
            y='engagement_rate_mean',
            title='Average Engagement Rate by Hour',
            color='engagement_rate_mean'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Best hours
        best_hours = time_results['hourly']['best_hours']
        st.markdown("#### 🌟 Best Posting Hours")
        for hour_info in best_hours:
            st.write(f"• {hour_info['hour']}:00 - {hour_info['engagement_rate_mean']:.2f}% engagement")
    
    # Daily performance
    if 'daily' in time_results:
        st.markdown("### 📆 Daily Performance")
        
        daily_stats = pd.DataFrame(time_results['daily']['daily_stats'])
        
        fig = px.bar(
            daily_stats,
            x='day_of_week',
            y='engagement_rate_mean',
            title='Average Engagement Rate by Day',
            color='engagement_rate_mean'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Best day
        best_day = time_results['daily']['best_day']
        st.markdown(f"#### 🏆 Best Day: {best_day['day']} ({best_day['engagement_rate']:.2f}% engagement)")
    
    # Content timing
    if 'content_timing' in time_results:
        st.markdown("### 📱 Content Type Timing")
        
        content_timing = time_results['content_timing']
        for content_type, timing in content_timing.items():
            if isinstance(timing, dict) and 'best_hours' in timing:
                st.markdown(f"#### {content_type.title()}")
                st.write(f"Best hours: {', '.join([f'{h}:00' for h in timing['best_hours']])}")
                st.write(f"Average engagement: {timing['avg_engagement']:.2f}%")

def render_content_analysis():
    """Render content analysis page"""
    st.markdown("## 📄 Content Analysis")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please load data first to view content analysis.")
        return
    
    df = st.session_state.data
    caption_results = st.session_state.analysis_results.get('caption', {})
    
    # Content type performance
    if 'type' in df.columns:
        st.markdown("### 🎯 Content Type Performance")
        
        content_metrics = df.groupby('type').agg({
            'engagement_rate': ['mean', 'median', 'count'],
            'likes': 'mean',
            'comments': 'mean',
            'reach': 'mean'
        }).round(2)
        
        content_metrics.columns = ['_'.join(col).strip() for col in content_metrics.columns]
        st.dataframe(content_metrics, use_container_width=True)
    
    # Caption length analysis
    if 'length_analysis' in caption_results:
        st.markdown("### 📝 Caption Length Analysis")
        
        length_analysis = caption_results['length_analysis']
        optimal_length = length_analysis.get('optimal_length_range', 'N/A')
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Optimal Length Range", optimal_length)
            st.metric("Mean Length", f"{length_analysis.get('length_statistics', {}).get('mean_length', 0):.1f} chars")
        
        with col2:
            st.metric("Median Length", f"{length_analysis.get('length_statistics', {}).get('median_length', 0):.1f} chars")
            st.metric("Std Dev", f"{length_analysis.get('length_statistics', {}).get('std_length', 0):.1f}")
    
    # Top performing posts
    st.markdown("### 🏆 Top Performing Posts")
    
    if 'engagement_rate' in df.columns:
        top_posts = df.nlargest(10, 'engagement_rate')[['post_id', 'caption', 'engagement_rate', 'likes', 'comments', 'type']]
        
        for i, (_, post) in enumerate(top_posts.iterrows(), 1):
            with st.expander(f"{i}. Post {post['post_id']} - {post['engagement_rate']:.2f}% Engagement"):
                st.write(f"**Type:** {post['type']}")
                st.write(f"**Likes:** {post['likes']:,}")
                st.write(f"**Comments:** {post['comments']:,}")
                st.write(f"**Caption:** {post['caption'][:200]}...")

def render_recommendations():
    """Render recommendations page"""
    st.markdown("## 🤖 Strategic Recommendations")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please load data first to view recommendations.")
        return
    
    recommendations = st.session_state.recommendations
    
    if not recommendations or 'recommendations' not in recommendations:
        st.info("💡 No recommendations available. Run analysis to get personalized insights.")
        return
    
    recs = recommendations['recommendations']
    
    # Summary
    if 'summary' in recommendations:
        summary = recommendations['summary']
        st.markdown("### 📊 Recommendations Summary")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Recommendations", summary['total_recommendations'])
        
        with col2:
            st.metric("High Priority", summary['high_priority_count'])
        
        with col3:
            st.metric("Medium Priority", summary['medium_priority_count'])
        
        with col4:
            st.metric("Low Priority", summary['low_priority_count'])
    
    # High priority recommendations
    if recs.get('high_priority'):
        st.markdown("### 🔴 High Priority Recommendations")
        
        for rec in recs['high_priority']:
            st.markdown(f"""
            <div class="recommendation-card high-priority">
                <h4>{rec['title']}</h4>
                <p><strong>Description:</strong> {rec['description']}</p>
                <p><strong>Action:</strong> {rec['action']}</p>
                <p><strong>Expected Impact:</strong> {rec['expected_impact']}</p>
                <p><strong>Time to Results:</strong> {rec['time_to_results']}</p>
            </div>
            """, unsafe_allow_html=True)
    
    # Medium priority recommendations
    if recs.get('medium_priority'):
        st.markdown("### 🟡 Medium Priority Recommendations")
        
        for rec in recs['medium_priority']:
            st.markdown(f"""
            <div class="recommendation-card medium-priority">
                <h4>{rec['title']}</h4>
                <p><strong>Description:</strong> {rec['description']}</p>
                <p><strong>Action:</strong> {rec['action']}</p>
                <p><strong>Expected Impact:</strong> {rec['expected_impact']}</p>
                <p><strong>Time to Results:</strong> {rec['time_to_results']}</p>
            </div>
            """, unsafe_allow_html=True)
    
    # Implementation plan
    if 'implementation_plan' in recommendations:
        st.markdown("### 📅 Implementation Plan")
        
        plan = recommendations['implementation_plan']
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("#### 🚀 Immediate Actions")
            for action in plan.get('immediate_actions', []):
                st.write(f"• {action['title']}")
        
        with col2:
            st.markdown("#### 📈 Short-term Goals")
            for goal in plan.get('short_term_goals', []):
                st.write(f"• {goal['title']}")
        
        with col3:
            st.markdown("#### 🎯 Long-term Strategy")
            for strategy in plan.get('long_term_strategy', []):
                st.write(f"• {strategy['title']}")

def render_reports():
    """Render reports page"""
    st.markdown("## 📋 Reports & Export")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please load data first to generate reports.")
        return
    
    df = st.session_state.data
    kpis = st.session_state.kpis
    recommendations = st.session_state.recommendations
    analysis_results = st.session_state.analysis_results
    
    st.markdown("### 📊 Generate Comprehensive Report")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📄 Generate PDF Report", type="primary"):
            with st.spinner("Generating PDF report..."):
                try:
                    from modules.report_generator import generate_pdf_report
                    pdf_data = generate_pdf_report(df, kpis, recommendations, analysis_results)
                    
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
            with st.spinner("Generating Excel report..."):
                try:
                    from modules.report_generator import generate_excel_report
                    excel_data = generate_excel_report(df, kpis, recommendations, analysis_results)
                    
                    st.download_button(
                        label="📥 Download Excel Report",
                        data=excel_data,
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
        if 'basic_metrics' in kpis:
            basic = kpis['basic_metrics']
            for key, value in list(basic.items())[:8]:
                if isinstance(value, float):
                    st.write(f"**{key.replace('_', ' ').title()}:** {value:.2f}")
                else:
                    st.write(f"**{key.replace('_', ' ').title()}:** {value}")
    
    with col2:
        st.markdown("#### 🤖 Top Recommendations")
        if 'recommendations' in recommendations and 'all_recommendations' in recommendations['recommendations']:
            top_recs = recommendations['recommendations']['all_recommendations'][:3]
            for i, rec in enumerate(top_recs, 1):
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
            if 'basic_metrics' in kpis:
                kpi_df = pd.DataFrame(list(kpis['basic_metrics'].items()), columns=['Metric', 'Value'])
                csv = kpi_df.to_csv(index=False)
                st.download_button(
                    label="Download KPIs CSV",
                    data=csv,
                    file_name="instagram_kpis.csv",
                    mime="text/csv"
                )
    
    with col3:
        if st.button("📤 Export Recommendations"):
            if 'recommendations' in recommendations and 'all_recommendations' in recommendations['recommendations']:
                rec_df = pd.DataFrame(recommendations['recommendations']['all_recommendations'])
                csv = rec_df.to_csv(index=False)
                st.download_button(
                    label="Download Recommendations CSV",
                    data=csv,
                    file_name="instagram_recommendations.csv",
                    mime="text/csv"
                )

def render_welcome_screen():
    """Render welcome screen"""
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
    3. Click "Run Analysis" to process your data
    4. Explore different analysis tabs
    5. Download comprehensive reports
    
    ### 📋 Required Data Columns:
    - `post_id`, `caption`, `hashtags`, `likes`, `comments`, `shares`, `saves`
    - `reach`, `impressions`, `followers`, `date`, `type`
    
    Start by uploading your data or generating sample data to see the dashboard in action!
    """)

def main():
    """Main application function"""
    init_session_state()
    load_custom_css()

    # Sidebar
    st.sidebar.markdown('<h2>📊 Instagram Analytics</h2>', unsafe_allow_html=True)
    st.sidebar.markdown(f'<p class="sidebar-section"><strong>Account:</strong> @hamcoapparel_</p>', unsafe_allow_html=True)

    # Theme is set to default light mode
    st.session_state.theme = 'light'
    
    # Data upload section
    st.sidebar.markdown("### 📥 Data Input")
    uploaded_file = st.sidebar.file_uploader(
        "Upload Instagram Data (CSV/Excel)",
        type=['csv', 'xlsx', 'xls']
    )
    
    if uploaded_file is not None:
        load_data_from_file(uploaded_file)
    
    # Data loading options
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        if st.button("📂 Load Existing Data"):
            load_data_from_database()
    
    with col2:
        if st.button("🎲 Sample Data"):
            load_sample_data()
    
    # Analysis button
    if st.session_state.data is not None:
        if st.sidebar.button("🔄 Run Analysis", type="primary"):
            run_comprehensive_analysis(st.session_state.data)
    
    # Database info
    if st.session_state.data is not None:
        db_stats = st.session_state.db.get_database_stats()
        st.sidebar.markdown("### 📊 Database Info")
        st.sidebar.write(f"**Total Posts:** {db_stats.get('total_posts', 0)}")
        st.sidebar.write(f"**Unique Hashtags:** {db_stats.get('unique_hashtags', 0)}")
    
    # Main content
    if st.session_state.data is not None and not st.session_state.data.empty:
        # Navigation tabs
        tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
            "📊 Dashboard", "📈 KPI Analysis", "💬 Sentiment Analysis", 
            "🏷️ Hashtag Analysis", "⏰ Time Analysis", "📄 Content Analysis",
            "🤖 Recommendations", "📋 Reports"
        ])
        
        with tab1:
            render_dashboard()
        
        with tab2:
            render_kpi_analysis()
        
        with tab3:
            render_sentiment_analysis()
        
        with tab4:
            render_hashtag_analysis()
        
        with tab5:
            render_time_analysis()
        
        with tab6:
            render_content_analysis()
        
        with tab7:
            render_recommendations()
        
        with tab8:
            render_reports()
    
    else:
        render_welcome_screen()

if __name__ == "__main__":
    main()