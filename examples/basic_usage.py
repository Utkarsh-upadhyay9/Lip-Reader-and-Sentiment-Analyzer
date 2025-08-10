#!/usr/bin/env python3
"""
Basic example of using the Lip Reader and Sentiment Analyzer
"""

import sys
import json
from pathlib import Path

# Add the src directory to the path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lip_reader_sentiment import LipReaderSentimentAnalyzer
from lip_reader_sentiment.utils.config_utils import get_default_config
from lip_reader_sentiment.utils.logger import setup_logging


def main():
    """Basic usage example"""
    
    # Setup logging
    setup_logging(level="INFO")
    
    # Get default configuration
    config = get_default_config()
    
    # You can modify configuration as needed
    config['video']['target_fps'] = 25
    config['lip_reader']['sequence_length'] = 16
    
    # Initialize the analyzer
    print("Initializing Lip Reader and Sentiment Analyzer...")
    analyzer = LipReaderSentimentAnalyzer(config)
    
    # Example 1: Process a video file
    video_path = "path/to/your/video.mp4"  # Replace with actual video path
    
    if Path(video_path).exists():
        print(f"Processing video: {video_path}")
        
        results = analyzer.process_video(video_path)
        
        if "error" not in results:
            print("Processing completed successfully!")
            print(f"Extracted text: {results.get('extracted_text', 'N/A')}")
            
            sentiment = results.get('sentiment', {})
            print(f"Overall sentiment: {sentiment.get('overall_sentiment', 'N/A')}")
            print(f"Confidence: {sentiment.get('confidence', 0.0):.2f}")
            
            # Save results
            output_path = Path("results") / f"{Path(video_path).stem}_results.json"
            output_path.parent.mkdir(exist_ok=True)
            
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2)
            
            print(f"Results saved to: {output_path}")
        else:
            print(f"Error processing video: {results['error']}")
    else:
        print(f"Video file not found: {video_path}")
        print("Please update the video_path variable with a valid video file")
    
    # Example 2: Get model information
    print("\n=== Model Information ===")
    model_info = analyzer.get_model_info()
    print(json.dumps(model_info, indent=2))
    
    # Example 3: Process multiple videos (if you have them)
    video_list = [
        "path/to/video1.mp4",
        "path/to/video2.mp4",
        "path/to/video3.mp4"
    ]
    
    # Filter to only existing videos
    existing_videos = [v for v in video_list if Path(v).exists()]
    
    if existing_videos:
        print(f"\n=== Batch Processing {len(existing_videos)} videos ===")
        batch_results = analyzer.batch_process_videos(existing_videos)
        
        for video_path, result in zip(existing_videos, batch_results):
            video_name = Path(video_path).name
            if "error" not in result:
                print(f"{video_name}: SUCCESS - '{result.get('extracted_text', 'N/A')}'")
            else:
                print(f"{video_name}: ERROR - {result['error']}")


if __name__ == "__main__":
    main()
