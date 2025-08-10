"""
Streamlit web application for Lip Reader and Sentiment Analyzer
"""

import streamlit as st
import tempfile
import json
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lip_reader_sentiment import LipReaderSentimentAnalyzer
from lip_reader_sentiment.utils.config_utils import load_config_with_defaults
from lip_reader_sentiment.utils.logger import setup_logging


@st.cache_resource
def load_analyzer():
    """Load and cache the analyzer"""
    config = load_config_with_defaults()
    return LipReaderSentimentAnalyzer(config)


def main():
    st.set_page_config(
        page_title="Lip Reader & Sentiment Analyzer",
        page_icon="🎥",
        layout="wide"
    )
    
    st.title("🎥 Lip Reader & Sentiment Analyzer")
    st.markdown("Upload a video to extract speech from lip movements and analyze sentiment")
    
    # Sidebar for configuration
    st.sidebar.header("⚙️ Configuration")
    
    # Model selection
    model_type = st.sidebar.selectbox(
        "Model Type",
        ["CNN-LSTM", "Transformer"],
        help="Choose the lip reading model architecture"
    )
    
    # Confidence threshold
    confidence_threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.1,
        help="Minimum confidence for displaying results"
    )
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📤 Upload Video")
        
        uploaded_file = st.file_uploader(
            "Choose a video file",
            type=['mp4', 'avi', 'mov', 'mkv'],
            help="Upload a video file containing a person speaking"
        )
        
        if uploaded_file is not None:
            # Display video
            st.video(uploaded_file)
            
            # Process button
            if st.button("🚀 Process Video", type="primary"):
                process_video(uploaded_file, confidence_threshold)
    
    with col2:
        st.header("📊 Results")
        
        # Show example or instructions when no video is uploaded
        if uploaded_file is None:
            st.info("👆 Upload a video file to get started")
            
            st.markdown("### 📋 Instructions:")
            st.markdown("""
            1. **Upload a video** containing a person speaking
            2. **Ensure good quality**: Clear lighting, face visible, minimal background noise
            3. **Click Process** to extract speech and analyze sentiment
            4. **View results** including extracted text and emotional analysis
            """)
            
            st.markdown("### 🎯 Best Results Tips:")
            st.markdown("""
            - Face should be clearly visible and well-lit
            - Speaker should face the camera directly
            - Avoid extreme close-ups or distant shots
            - Good contrast between lips and face
            - Minimal camera shake or motion blur
            """)


def process_video(uploaded_file, confidence_threshold):
    """Process the uploaded video"""
    
    with st.spinner("🔄 Processing video... This may take a while."):
        try:
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                tmp_file.write(uploaded_file.read())
                tmp_path = tmp_file.name
            
            # Load analyzer
            analyzer = load_analyzer()
            
            # Process video
            results = analyzer.process_video(tmp_path)
            
            # Clean up temp file
            Path(tmp_path).unlink()
            
            # Display results
            display_results(results, confidence_threshold)
            
        except Exception as e:
            st.error(f"❌ Error processing video: {str(e)}")


def display_results(results, confidence_threshold):
    """Display processing results"""
    
    if not results.get("processing_successful", False):
        st.error("❌ Processing failed!")
        if "error" in results:
            st.error(f"Error details: {results['error']}")
        return
    
    # Success message
    st.success("✅ Processing completed successfully!")
    
    # Extracted text
    st.subheader("💬 Extracted Speech")
    extracted_text = results.get('extracted_text', '')
    
    if extracted_text.strip():
        st.write(f"**Detected speech:** *\"{extracted_text}\"*")
    else:
        st.warning("No speech could be extracted from the video")
        return
    
    # Sentiment analysis
    sentiment = results.get('sentiment', {})
    overall_sentiment = sentiment.get('overall_sentiment', 'unknown')
    confidence = sentiment.get('confidence', 0.0)
    
    st.subheader("😊 Sentiment Analysis")
    
    # Only show if confidence is above threshold
    if confidence >= confidence_threshold:
        # Sentiment display with emoji
        sentiment_colors = {
            'positive': 'green',
            'negative': 'red',
            'neutral': 'gray'
        }
        
        sentiment_emojis = {
            'positive': '😊',
            'negative': '😞',
            'neutral': '😐'
        }
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "Overall Sentiment",
                f"{sentiment_emojis.get(overall_sentiment, '🤔')} {overall_sentiment.title()}"
            )
        
        with col2:
            st.metric("Confidence", f"{confidence:.2f}")
        
        with col3:
            # Sentiment strength
            detailed = sentiment.get('detailed_analysis', {})
            strength = detailed.get('sentiment_strength', 'unknown')
            st.metric("Strength", strength.title())
        
        # Emotion breakdown
        emotions = sentiment.get('emotions', {})
        if emotions:
            st.subheader("🎭 Emotion Analysis")
            
            # Filter emotions with significant scores
            significant_emotions = {k: v for k, v in emotions.items() if v > 0.1}
            
            if significant_emotions:
                # Create columns for emotions
                emotion_cols = st.columns(len(significant_emotions))
                
                for i, (emotion, score) in enumerate(significant_emotions.items()):
                    with emotion_cols[i]:
                        st.metric(emotion.title(), f"{score:.2f}")
            else:
                st.info("No significant emotions detected")
        
        # Text metrics
        detailed = sentiment.get('detailed_analysis', {})
        if detailed:
            st.subheader("📊 Text Analysis")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Word Count", detailed.get('word_count', 0))
                st.metric("Character Count", detailed.get('character_count', 0))
            
            with col2:
                dominant_emotion = detailed.get('dominant_emotion', 'unknown')
                st.metric("Dominant Emotion", dominant_emotion.title())
    
    else:
        st.warning(f"Sentiment confidence ({confidence:.2f}) is below threshold ({confidence_threshold})")
    
    # Raw results (expandable)
    with st.expander("🔍 View Raw Results"):
        st.json(results)
    
    # Download results
    st.subheader("💾 Download Results")
    
    # Convert results to JSON
    results_json = json.dumps(results, indent=2, default=str)
    
    st.download_button(
        label="📥 Download Results (JSON)",
        data=results_json,
        file_name=f"lip_reader_results_{uploaded_file.name}.json",
        mime="application/json"
    )


if __name__ == "__main__":
    # Setup logging (suppress for Streamlit)
    setup_logging(level="WARNING")
    
    main()
