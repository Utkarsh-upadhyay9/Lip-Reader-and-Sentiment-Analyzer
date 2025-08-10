#!/usr/bin/env python3
"""
Real-time lip reading and sentiment analysis demo
"""

import sys
import cv2
from pathlib import Path

# Add the src directory to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lip_reader_sentiment import LipReaderSentimentAnalyzer
from lip_reader_sentiment.utils.config_utils import load_config_with_defaults
from lip_reader_sentiment.utils.logger import setup_logging


def main():
    """Real-time processing demo"""
    
    # Setup logging
    setup_logging(level="INFO")
    
    # Get camera index from command line or use default
    camera_index = 0
    if len(sys.argv) > 1:
        try:
            camera_index = int(sys.argv[1])
        except ValueError:
            print("Invalid camera index. Using default (0)")
    
    try:
        # Load configuration
        config_path = Path(__file__).parent.parent / "config.yaml"
        config = load_config_with_defaults(config_path)
        
        # Initialize analyzer
        print("Initializing Lip Reader and Sentiment Analyzer...")
        analyzer = LipReaderSentimentAnalyzer(config)
        
        # Start real-time processing
        print(f"Starting real-time processing from camera {camera_index}")
        print("Press 'q' to quit, 'p' to pause/resume")
        
        paused = False
        frame_count = 0
        
        for result in analyzer.process_video_stream(camera_index):
            if "error" in result:
                print(f"Error: {result['error']}")
                break
            
            frame_count += 1
            
            if not paused:
                # Clear previous output
                print("\033[2J\033[H", end="")  # Clear screen
                
                print("="*60)
                print("REAL-TIME LIP READING & SENTIMENT ANALYSIS")
                print("="*60)
                print(f"Frame: {frame_count}")
                print(f"Text: {result.get('text', 'No text detected')}")
                
                sentiment = result.get('sentiment', {})
                if sentiment:
                    print(f"Sentiment: {sentiment.get('overall_sentiment', 'Unknown')}")
                    print(f"Confidence: {sentiment.get('confidence', 0):.3f}")
                
                print(f"Timestamp: {result.get('timestamp', 0):.2f} ms")
                print("\nPress 'q' to quit, 'p' to pause/resume")
                print("="*60)
            
            # Check for key presses (simplified version)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                paused = not paused
                if paused:
                    print("PAUSED - Press 'p' to resume")
                else:
                    print("RESUMED")
    
    except KeyboardInterrupt:
        print("\nReal-time processing stopped by user")
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
