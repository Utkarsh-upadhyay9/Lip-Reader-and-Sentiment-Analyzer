"""
Streamlit web application for Lip Reader and Sentiment Analyzer
"""

import streamlit as st
import tempfile
import shutil
import sys
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any, List, Optional
import time
import logging

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lip_reader_sentiment import LipReaderSentimentAnalyzer
from lip_reader_sentiment.utils.config_utils import load_config_with_defaults
from lip_reader_sentiment.utils.logger import setup_logging

# Setup logging
setup_logging(level="INFO")
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Lip Reader & Sentiment Analyzer",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
        border-bottom: 2px solid #1f77b4;
        margin-bottom: 2rem;
    }
    .result-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .metric-container {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #e0e0e0;
        margin: 0.5rem 0;
    }
    .sidebar-header {
        color: #1f77b4;
        font-size: 1.2rem;
        font-weight: bold;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_analyzer():
    """Load and cache the analyzer"""
    try:
        config_path = Path(__file__).parent.parent / "config.yaml"
        config = load_config_with_defaults(config_path)
        analyzer = LipReaderSentimentAnalyzer(config)
        return analyzer
    except Exception as e:
        st.error(f"Failed to load analyzer: {str(e)}")
        return None


def display_video_info(video_file):
    """Display video information"""
    if video_file is not None:
        file_details = {
            "Filename": video_file.name,
            "File size": f"{video_file.size / (1024*1024):.2f} MB",
            "File type": video_file.type
        }
        
        with st.expander("📁 Video Information", expanded=False):
            for key, value in file_details.items():
                st.write(f"**{key}:** {value}")


def create_sentiment_visualization(sentiment_data: Dict[str, Any]):
    """Create visualizations for sentiment analysis results"""
    if not sentiment_data:
        return None
    
    # Create tabs for different visualizations
    tab1, tab2, tab3 = st.tabs(["📊 Sentiment Score", "📈 Confidence", "🎯 Details"])
    
    with tab1:
        # Sentiment gauge chart
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = sentiment_data.get('score', 0),
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Sentiment Score"},
            delta = {'reference': 0},
            gauge = {
                'axis': {'range': [-1, 1]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [-1, -0.5], 'color': "lightgray"},
                    {'range': [-0.5, 0.5], 'color': "gray"},
                    {'range': [0.5, 1], 'color': "lightgreen"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 0.9
                }
            }
        ))
        
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        # Confidence bar chart
        confidence = sentiment_data.get('confidence', 0)
        fig = px.bar(
            x=['Confidence'],
            y=[confidence],
            title="Prediction Confidence",
            color_discrete_sequence=['#1f77b4']
        )
        fig.update_layout(height=300, showlegend=False)
        fig.update_yaxis(range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        # Detailed metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                label="Polarity",
                value=f"{sentiment_data.get('polarity', 0):.3f}",
                delta=None
            )
        
        with col2:
            st.metric(
                label="Subjectivity",
                value=f"{sentiment_data.get('subjectivity', 0):.3f}",
                delta=None
            )
        
        with col3:
            st.metric(
                label="Label",
                value=sentiment_data.get('label', 'Unknown'),
                delta=None
            )


def create_lip_reading_visualization(lip_reading_data: Dict[str, Any]):
    """Create visualizations for lip reading results"""
    if not lip_reading_data:
        return None
    
    # Display predicted text
    predicted_text = lip_reading_data.get('predicted_text', '')
    confidence = lip_reading_data.get('confidence', 0)
    
    st.subheader("🗣️ Lip Reading Results")
    
    # Text result with confidence
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.markdown(f"### Predicted Text:")
        st.markdown(f"_{predicted_text}_")
    
    with col2:
        st.metric(
            label="Confidence",
            value=f"{confidence:.2%}",
            delta=None
        )
    
    # Word-level confidence if available
    if 'word_confidences' in lip_reading_data:
        st.subheader("📝 Word-level Confidence")
        
        word_conf = lip_reading_data['word_confidences']
        if word_conf:
            df = pd.DataFrame(word_conf)
            
            fig = px.bar(
                df,
                x='word',
                y='confidence',
                title="Confidence per Word",
                color='confidence',
                color_continuous_scale='Viridis'
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)


def main():
    """Main application"""
    
    # Header
    st.markdown('<h1 class="main-header">🎬 Lip Reader & Sentiment Analyzer</h1>', 
                unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown('<div class="sidebar-header">⚙️ Configuration</div>', 
                    unsafe_allow_html=True)
        
        # Analysis options
        st.subheader("Analysis Options")
        enable_lip_reading = st.checkbox("Enable Lip Reading", value=True)
        enable_sentiment = st.checkbox("Enable Sentiment Analysis", value=True)
        
        if not enable_lip_reading and not enable_sentiment:
            st.warning("Please enable at least one analysis type!")
        
        # Advanced options
        with st.expander("🔧 Advanced Options"):
            confidence_threshold = st.slider(
                "Confidence Threshold",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.05
            )
            
            max_frames = st.number_input(
                "Max Frames to Process",
                min_value=30,
                max_value=1000,
                value=300,
                step=30
            )
        
        # Model information
        with st.expander("ℹ️ Model Information"):
            st.info("""
            **Lip Reading Model:**
            - CNN-LSTM architecture
            - Trained on visual speech data
            
            **Sentiment Analysis:**
            - RoBERTa-based model
            - Multi-aspect sentiment detection
            """)
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Upload Video")
        
        uploaded_file = st.file_uploader(
            "Choose a video file",
            type=['mp4', 'avi', 'mov', 'mkv'],
            help="Upload a video file for lip reading and sentiment analysis"
        )
        
        display_video_info(uploaded_file)
        
        if uploaded_file is not None:
            # Display video
            st.video(uploaded_file)
    
    with col2:
        st.subheader("🎯 Quick Actions")
        
        # Process button
        process_btn = st.button(
            "🚀 Process Video",
            type="primary",
            disabled=uploaded_file is None,
            use_container_width=True
        )
        
        # Example videos
        st.subheader("📺 Try Example Videos")
        example_videos = {
            "Demo Video 1": "demo1.mp4",
            "Demo Video 2": "demo2.mp4"
        }
        
        for name, path in example_videos.items():
            if st.button(f"Load {name}", use_container_width=True):
                st.info(f"Loading {name}...")
    
    # Processing section
    if process_btn and uploaded_file is not None:
        # Load analyzer
        analyzer = load_analyzer()
        
        if analyzer is None:
            st.error("Failed to load the analyzer. Please check the configuration.")
            return
        
        # Create temporary file
        temp_dir = Path(tempfile.mkdtemp())
        temp_file = temp_dir / uploaded_file.name
        
        try:
            # Save uploaded file
            with open(temp_file, "wb") as f:
                f.write(uploaded_file.getvalue())
            
            # Progress tracking
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Processing
            status_text.text("🔄 Processing video...")
            progress_bar.progress(25)
            
            # Process video
            result = analyzer.process_video(str(temp_file))
            progress_bar.progress(100)
            status_text.text("✅ Processing complete!")
            
            # Display results
            st.markdown("---")
            st.header("📊 Analysis Results")
            
            # Lip reading results
            if enable_lip_reading and 'lip_reading' in result:
                create_lip_reading_visualization(result['lip_reading'])
            
            # Sentiment analysis results
            if enable_sentiment and 'sentiment' in result:
                st.subheader("💭 Sentiment Analysis")
                create_sentiment_visualization(result['sentiment'])
            
            # Raw results
            with st.expander("🔍 Raw Results", expanded=False):
                st.json(result)
            
            # Download results
            st.download_button(
                label="📥 Download Results",
                data=json.dumps(result, indent=2),
                file_name=f"analysis_results_{uploaded_file.name}.json",
                mime="application/json"
            )
            
        except Exception as e:
            st.error(f"Error processing video: {str(e)}")
            logger.error(f"Processing error: {str(e)}")
        
        finally:
            # Cleanup
            if temp_dir.exists():
                shutil.rmtree(temp_dir)
    
    # Additional features
    st.markdown("---")
    
    # Text-only sentiment analysis
    with st.expander("📝 Text-Only Sentiment Analysis", expanded=False):
        text_input = st.text_area(
            "Enter text for sentiment analysis:",
            placeholder="Type your text here...",
            height=100
        )
        
        if st.button("Analyze Text Sentiment"):
            if text_input.strip():
                analyzer = load_analyzer()
                if analyzer:
                    try:
                        sentiment_result = analyzer.sentiment_analyzer.analyze(text_input)
                        create_sentiment_visualization(sentiment_result)
                    except Exception as e:
                        st.error(f"Error analyzing text: {str(e)}")
                else:
                    st.error("Analyzer not available")
            else:
                st.warning("Please enter some text to analyze")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666666; padding: 1rem;'>
        🎬 Lip Reader & Sentiment Analyzer | Built with Streamlit
        <br>
        Created by Utkarsh Upadhyay | GitHub: @Utkarsh-upadhyay9
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
