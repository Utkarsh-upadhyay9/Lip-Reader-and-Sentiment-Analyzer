#!/usr/bin/env python3
"""
Real-time lip reading and sentiment analysis example
"""

import sys
import cv2
import time
from pathlib import Path

# Add the src directory to the path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lip_reader_sentiment import LipReaderSentimentAnalyzer
from lip_reader_sentiment.utils.config_utils import get_default_config
from lip_reader_sentiment.utils.logger import setup_logging


def main():
    """Real-time processing example"""
    
    # Setup logging
    setup_logging(level="INFO")
    
    # Get configuration optimized for real-time processing
    config = get_default_config()
    
    # Optimize for real-time (smaller sequences, faster processing)
    config['video']['target_fps'] = 15  # Lower FPS for real-time
    config['video']['sequence_length'] = 8  # Shorter sequences
    config['lip_reader']['sequence_length'] = 8
    config['stream_buffer_size'] = 20  # Smaller buffer
    
    # Initialize the analyzer
    print("Initializing Lip Reader and Sentiment Analyzer for real-time processing...")
    analyzer = LipReaderSentimentAnalyzer(config)
    
    # Use webcam (camera index 0) or specify a video file path
    video_source = 0  # Change to video file path if needed
    
    print(f"Starting real-time processing from source: {video_source}")
    print("Press 'q' to quit, 's' to save current results")
    
    # Store results for saving
    all_results = []
    
    try:
        # Initialize display window
        cv2.namedWindow('Lip Reading - Press q to quit', cv2.WINDOW_AUTOSIZE)
        
        # Start real-time processing
        for result in analyzer.process_video_stream(video_source):
            if "error" in result:
                print(f"Stream error: {result['error']}")
                break
            
            # Extract information
            timestamp = result.get("timestamp", 0)
            text = result.get("text", "")
            sentiment_info = result.get("sentiment", {})
            sentiment = sentiment_info.get("overall_sentiment", "neutral")
            confidence = sentiment_info.get("confidence", 0.0)
            
            # Display results
            if text.strip():  # Only show non-empty text
                print(f"[{timestamp/1000:.1f}s] '{text}' -> {sentiment} ({confidence:.2f})")
                all_results.append(result)
            
            # Create a simple display frame
            display_frame = create_display_frame(text, sentiment, confidence, timestamp)
            cv2.imshow('Lip Reading - Press q to quit', display_frame)
            
            # Check for user input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("Quitting real-time processing...")
                break
            elif key == ord('s'):
                save_results(all_results)
    
    except KeyboardInterrupt:
        print("\nReal-time processing interrupted by user")
    
    finally:
        cv2.destroyAllWindows()
        
        # Save final results
        if all_results:
            save_results(all_results)
            print(f"Processed {len(all_results)} text segments")


def create_display_frame(text, sentiment, confidence, timestamp):
    """
    Create a display frame showing current results
    
    Args:
        text: Detected text
        sentiment: Detected sentiment
        confidence: Confidence score
        timestamp: Current timestamp
        
    Returns:
        Display frame
    """
    # Create a black frame
    frame = np.zeros((400, 800, 3), dtype=np.uint8)
    
    # Add text information
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Title
    cv2.putText(frame, "Lip Reader & Sentiment Analyzer", (20, 40), 
                font, 1, (255, 255, 255), 2)
    
    # Timestamp
    time_text = f"Time: {timestamp/1000:.1f}s"
    cv2.putText(frame, time_text, (20, 80), font, 0.7, (200, 200, 200), 1)
    
    # Detected text
    if text.strip():
        # Wrap long text
        words = text.split()
        lines = []
        current_line = ""
        
        for word in words:
            if len(current_line + " " + word) < 50:
                current_line += " " + word if current_line else word
            else:
                lines.append(current_line)
                current_line = word
        
        if current_line:
            lines.append(current_line)
        
        # Display text lines
        y_offset = 140
        for line in lines[:3]:  # Show max 3 lines
            cv2.putText(frame, f"Text: {line}", (20, y_offset), 
                        font, 0.8, (0, 255, 0), 2)
            y_offset += 40
    else:
        cv2.putText(frame, "Text: (detecting...)", (20, 140), 
                    font, 0.8, (100, 100, 100), 2)
    
    # Sentiment information
    if sentiment != "neutral" or confidence > 0.5:
        # Color based on sentiment
        if sentiment == "positive":
            color = (0, 255, 0)  # Green
        elif sentiment == "negative":
            color = (0, 0, 255)  # Red
        else:
            color = (0, 255, 255)  # Yellow
        
        sentiment_text = f"Sentiment: {sentiment.upper()} ({confidence:.2f})"
        cv2.putText(frame, sentiment_text, (20, 280), font, 0.8, color, 2)
        
        # Confidence bar
        bar_width = int(300 * confidence)
        cv2.rectangle(frame, (20, 300), (20 + bar_width, 320), color, -1)
        cv2.rectangle(frame, (20, 300), (320, 320), (255, 255, 255), 2)
    else:
        cv2.putText(frame, "Sentiment: (analyzing...)", (20, 280), 
                    font, 0.8, (100, 100, 100), 2)
    
    # Instructions
    cv2.putText(frame, "Press 'q' to quit, 's' to save", (20, 360), 
                font, 0.6, (200, 200, 200), 1)
    
    return frame


def save_results(results):
    """Save results to file"""
    import json
    from datetime import datetime
    
    if not results:
        return
    
    # Create results directory
    results_dir = Path("realtime_results")
    results_dir.mkdir(exist_ok=True)
    
    # Generate filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"realtime_results_{timestamp}.json"
    filepath = results_dir / filename
    
    # Save results
    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to: {filepath}")


if __name__ == "__main__":
    import numpy as np
    main()
