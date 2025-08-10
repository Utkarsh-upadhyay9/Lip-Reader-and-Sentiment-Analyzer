"""
Example script for processing a single video file
"""

import sys
import json
from pathlib import Path

# Add src to path to import the package
sys.path.insert(0, str(Path(__file__).parent / "src"))

from lip_reader_sentiment import LipReaderSentimentAnalyzer
from lip_reader_sentiment.utils.config_utils import load_config_with_defaults
from lip_reader_sentiment.utils.logger import setup_logging


def main():
    # Setup logging
    setup_logging(level="INFO")
    
    # Check if video path is provided
    if len(sys.argv) < 2:
        print("Usage: python example_single_video.py <video_path>")
        print("Example: python example_single_video.py sample_video.mp4")
        sys.exit(1)
    
    video_path = sys.argv[1]
    
    # Check if video file exists
    if not Path(video_path).exists():
        print(f"Error: Video file not found: {video_path}")
        sys.exit(1)
    
    print(f"Processing video: {video_path}")
    
    # Load configuration
    config_path = Path("config.yaml")
    config = load_config_with_defaults(config_path if config_path.exists() else None)
    
    # Initialize the analyzer
    analyzer = LipReaderSentimentAnalyzer(config)
    
    # Process the video
    print("Starting video processing...")
    results = analyzer.process_video(video_path)
    
    # Display results
    print("\n" + "="*50)
    print("PROCESSING RESULTS")
    print("="*50)
    
    if results.get("processing_successful", False):
        print(f"✅ Processing successful!")
        print(f"📹 Video: {results['video_path']}")
        print(f"💬 Extracted Text: '{results['extracted_text']}'")
        
        sentiment = results.get('sentiment', {})
        print(f"😊 Overall Sentiment: {sentiment.get('overall_sentiment', 'unknown')}")
        print(f"🎯 Confidence: {sentiment.get('confidence', 0.0):.2f}")
        
        # Show emotion analysis if available
        emotions = sentiment.get('emotions', {})
        if emotions:
            print("\n🎭 Emotion Analysis:")
            for emotion, score in emotions.items():
                if score > 0.1:  # Only show emotions with significant scores
                    print(f"   {emotion}: {score:.2f}")
        
        # Show detailed analysis
        detailed = sentiment.get('detailed_analysis', {})
        if detailed:
            print(f"\n📊 Text Metrics:")
            print(f"   Word count: {detailed.get('word_count', 0)}")
            print(f"   Sentiment strength: {detailed.get('sentiment_strength', 'unknown')}")
    
    else:
        print("❌ Processing failed!")
        if "error" in results:
            print(f"Error: {results['error']}")
    
    # Save results to file
    output_file = Path(video_path).stem + "_results.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n💾 Results saved to: {output_file}")


if __name__ == "__main__":
    main()
