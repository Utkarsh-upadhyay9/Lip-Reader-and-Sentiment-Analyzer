#!/usr/bin/env python3
"""
Example script for processing a single video file
"""

import sys
import json
from pathlib import Path

# Add the src directory to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lip_reader_sentiment import LipReaderSentimentAnalyzer
from lip_reader_sentiment.utils.config_utils import load_config_with_defaults
from lip_reader_sentiment.utils.logger import setup_logging


def main():
    """Process a video file and analyze sentiment"""
    
    # Setup logging
    setup_logging(level="INFO")
    
    # Check command line arguments
    if len(sys.argv) != 2:
        print("Usage: python process_video.py <video_file>")
        sys.exit(1)
    
    video_path = sys.argv[1]
    
    if not Path(video_path).exists():
        print(f"Error: Video file not found: {video_path}")
        sys.exit(1)
    
    try:
        # Load configuration
        config_path = Path(__file__).parent.parent / "config.yaml"
        config = load_config_with_defaults(config_path)
        
        # Initialize analyzer
        print("Initializing Lip Reader and Sentiment Analyzer...")
        analyzer = LipReaderSentimentAnalyzer(config)
        
        # Process video
        print(f"Processing video: {video_path}")
        result = analyzer.process_video(video_path)
        
        # Display results
        if result.get("processing_successful"):
            print("\n" + "="*60)
            print("PROCESSING RESULTS")
            print("="*60)
            print(f"Video: {result['video_path']}")
            print(f"Extracted Text: {result['extracted_text']}")
            print(f"Overall Sentiment: {result['sentiment']['overall_sentiment']}")
            print(f"Confidence: {result['sentiment']['confidence']:.3f}")
            
            if result['sentiment'].get('emotions'):
                print("\nEmotion Analysis:")
                for emotion, score in result['sentiment']['emotions'].items():
                    if score > 0.1:  # Only show significant emotions
                        print(f"  {emotion.title()}: {score:.3f}")
            
            print(f"\nTotal Frames Processed: {result['metadata']['total_frames']}")
            
            # Save results
            output_file = Path(video_path).stem + "_results.json"
            with open(output_file, 'w') as f:
                json.dump(result, f, indent=2)
            print(f"\nResults saved to: {output_file}")
            
        else:
            print(f"❌ Processing failed: {result.get('error', 'Unknown error')}")
            sys.exit(1)
    
    except KeyboardInterrupt:
        print("\nProcessing interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
