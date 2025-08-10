"""
Example script for real-time video processing
"""

import sys
import cv2
from pathlib import Path

# Add src to path to import the package
sys.path.insert(0, str(Path(__file__).parent / "src"))

from lip_reader_sentiment import LipReaderSentimentAnalyzer
from lip_reader_sentiment.utils.config_utils import load_config_with_defaults
from lip_reader_sentiment.utils.logger import setup_logging


def main():
    # Setup logging
    setup_logging(level="INFO")
    
    # Get camera index (default to 0)
    camera_index = 0
    if len(sys.argv) > 1:
        try:
            camera_index = int(sys.argv[1])
        except ValueError:
            print("Usage: python example_realtime.py [camera_index]")
            print("Example: python example_realtime.py 0")
            sys.exit(1)
    
    print(f"Starting real-time processing with camera {camera_index}")
    print("Press 'q' to quit")
    
    # Load configuration
    config_path = Path("config.yaml")
    config = load_config_with_defaults(config_path if config_path.exists() else None)
    
    # Modify config for real-time processing
    config['stream'] = {
        'buffer_size': 15,  # Smaller buffer for faster response
        'display_results': True
    }
    
    # Initialize the analyzer
    analyzer = LipReaderSentimentAnalyzer(config)
    
    # Test camera access
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Error: Could not open camera {camera_index}")
        sys.exit(1)
    
    cap.release()
    
    # Process real-time stream
    print("Starting real-time lip reading and sentiment analysis...")
    print("The system will analyze lip movements and display results.")
    print("Note: This is a demo with limited accuracy without proper training data.")
    
    try:
        result_count = 0
        
        for result in analyzer.process_video_stream(camera_index):
            if "error" in result:
                print(f"❌ Error: {result['error']}")
                break
            
            result_count += 1
            
            # Clear screen and display results
            print("\033[2J\033[H")  # Clear screen
            print("="*60)
            print("🎥 REAL-TIME LIP READING & SENTIMENT ANALYSIS")
            print("="*60)
            print(f"Results processed: {result_count}")
            print(f"Press Ctrl+C to stop")
            print("-"*60)
            
            # Display extracted text
            text = result.get('text', '').strip()
            if text:
                print(f"💬 Detected Speech: '{text}'")
            else:
                print("💬 Detected Speech: [No speech detected]")
            
            # Display sentiment analysis
            sentiment = result.get('sentiment', {})
            overall_sentiment = sentiment.get('overall_sentiment', 'neutral')
            confidence = sentiment.get('confidence', 0.0)
            
            # Sentiment emoji
            sentiment_emoji = {
                'positive': '😊',
                'negative': '😞', 
                'neutral': '😐'
            }.get(overall_sentiment, '🤔')
            
            print(f"{sentiment_emoji} Sentiment: {overall_sentiment.title()} (confidence: {confidence:.2f})")
            
            # Show emotions if available
            emotions = sentiment.get('emotions', {})
            if emotions:
                top_emotion = max(emotions.items(), key=lambda x: x[1])
                if top_emotion[1] > 0.1:
                    print(f"🎭 Primary Emotion: {top_emotion[0]} ({top_emotion[1]:.2f})")
            
            print("-"*60)
            print("📝 Tips:")
            print("- Ensure good lighting on your face")
            print("- Face the camera directly")
            print("- Speak clearly and at normal pace")
            print("- Model accuracy improves with training data")
    
    except KeyboardInterrupt:
        print("\n\n👋 Real-time processing stopped by user")
    except Exception as e:
        print(f"\n❌ Error during processing: {str(e)}")
    
    print("Real-time processing completed.")


if __name__ == "__main__":
    main()
