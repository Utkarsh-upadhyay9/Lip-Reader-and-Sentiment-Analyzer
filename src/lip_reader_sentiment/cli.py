"""
Command line interface for the Lip Reader and Sentiment Analyzer
"""

import argparse
import sys
from pathlib import Path
import json

from ..core import LipReaderSentimentAnalyzer
from ..utils.config_utils import load_config_with_defaults, create_config_template
from ..utils.logger import setup_logging, get_logger

logger = get_logger(__name__)


def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description="Lip Reader and Sentiment Analyzer CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a single video
  lip-reader process video.mp4

  # Process video with custom config
  lip-reader process video.mp4 --config config.yaml

  # Process multiple videos
  lip-reader batch video1.mp4 video2.mp4 video3.mp4

  # Create config template
  lip-reader create-config config_template.yaml

  # Real-time processing from webcam
  lip-reader realtime --source 0
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Process single video command
    process_parser = subparsers.add_parser('process', help='Process a single video file')
    process_parser.add_argument('video_path', help='Path to video file')
    process_parser.add_argument('--config', '-c', help='Path to configuration file')
    process_parser.add_argument('--output', '-o', help='Output file path (JSON)')
    process_parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    # Batch processing command
    batch_parser = subparsers.add_parser('batch', help='Process multiple video files')
    batch_parser.add_argument('video_paths', nargs='+', help='Paths to video files')
    batch_parser.add_argument('--config', '-c', help='Path to configuration file')
    batch_parser.add_argument('--output-dir', '-o', help='Output directory for results')
    batch_parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    # Real-time processing command
    realtime_parser = subparsers.add_parser('realtime', help='Real-time video processing')
    realtime_parser.add_argument('--source', '-s', default=0, help='Video source (camera index or URL)')
    realtime_parser.add_argument('--config', '-c', help='Path to configuration file')
    realtime_parser.add_argument('--output', '-o', help='Output file for results')
    realtime_parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    # Create config template command
    config_parser = subparsers.add_parser('create-config', help='Create configuration template')
    config_parser.add_argument('config_path', help='Path for the configuration template')
    
    # Model info command
    info_parser = subparsers.add_parser('info', help='Show model information')
    info_parser.add_argument('--config', '-c', help='Path to configuration file')
    
    # Training command
    train_parser = subparsers.add_parser('train', help='Train lip reading model')
    train_parser.add_argument('data_dir', help='Directory containing training data')
    train_parser.add_argument('--config', '-c', help='Path to configuration file')
    train_parser.add_argument('--epochs', '-e', type=int, default=10, help='Number of training epochs')
    train_parser.add_argument('--output-model', '-o', help='Path to save trained model')
    
    # Parse arguments
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        sys.exit(1)
    
    # Setup logging
    log_level = "DEBUG" if getattr(args, 'verbose', False) else "INFO"
    setup_logging(level=log_level)
    
    try:
        # Execute command
        if args.command == 'process':
            process_video(args)
        elif args.command == 'batch':
            batch_process(args)
        elif args.command == 'realtime':
            realtime_process(args)
        elif args.command == 'create-config':
            create_config(args)
        elif args.command == 'info':
            show_info(args)
        elif args.command == 'train':
            train_model(args)
        else:
            logger.error(f"Unknown command: {args.command}")
            sys.exit(1)
    
    except KeyboardInterrupt:
        logger.info("Operation cancelled by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Error: {str(e)}")
        sys.exit(1)


def process_video(args):
    """Process a single video file"""
    logger.info(f"Processing video: {args.video_path}")
    
    # Load configuration
    config = load_config_with_defaults(args.config)
    
    # Initialize analyzer
    analyzer = LipReaderSentimentAnalyzer(config)
    
    # Process video
    results = analyzer.process_video(args.video_path)
    
    # Save results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved to {output_path}")
    else:
        # Print results to console
        print(json.dumps(results, indent=2, ensure_ascii=False))


def batch_process(args):
    """Process multiple video files"""
    logger.info(f"Batch processing {len(args.video_paths)} videos")
    
    # Load configuration
    config = load_config_with_defaults(args.config)
    
    # Initialize analyzer
    analyzer = LipReaderSentimentAnalyzer(config)
    
    # Process videos
    results = analyzer.batch_process_videos(args.video_paths)
    
    # Save results
    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for i, (video_path, result) in enumerate(zip(args.video_paths, results)):
            video_name = Path(video_path).stem
            output_file = output_dir / f"{video_name}_results.json"
            
            with open(output_file, 'w') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Results for {video_name} saved to {output_file}")
        
        # Save summary
        summary_file = output_dir / "batch_summary.json"
        summary = {
            "total_videos": len(args.video_paths),
            "successful": sum(1 for r in results if r.get("processing_successful", False)),
            "failed": sum(1 for r in results if not r.get("processing_successful", False)),
            "results": results
        }
        
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Batch summary saved to {summary_file}")
    else:
        # Print results to console
        print(json.dumps(results, indent=2, ensure_ascii=False))


def realtime_process(args):
    """Process real-time video stream"""
    logger.info(f"Starting real-time processing from source: {args.source}")
    
    # Load configuration
    config = load_config_with_defaults(args.config)
    
    # Initialize analyzer
    analyzer = LipReaderSentimentAnalyzer(config)
    
    # Convert source to appropriate type
    if str(args.source).isdigit():
        source = int(args.source)
    else:
        source = args.source
    
    # Process stream
    results = []
    
    try:
        for result in analyzer.process_video_stream(source):
            if "error" in result:
                logger.error(f"Stream processing error: {result['error']}")
                break
            
            # Print real-time results
            timestamp = result.get("timestamp", 0)
            text = result.get("text", "")
            sentiment = result.get("sentiment", {}).get("overall_sentiment", "neutral")
            confidence = result.get("sentiment", {}).get("confidence", 0.0)
            
            print(f"[{timestamp:.2f}s] Text: '{text}' | Sentiment: {sentiment} ({confidence:.2f})")
            
            results.append(result)
    
    except KeyboardInterrupt:
        logger.info("Real-time processing stopped by user")
    
    # Save results if output specified
    if args.output and results:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Real-time results saved to {output_path}")


def create_config(args):
    """Create configuration template"""
    logger.info(f"Creating configuration template: {args.config_path}")
    
    if create_config_template(args.config_path):
        logger.info("Configuration template created successfully")
    else:
        logger.error("Failed to create configuration template")
        sys.exit(1)


def show_info(args):
    """Show model information"""
    logger.info("Loading model information...")
    
    # Load configuration
    config = load_config_with_defaults(args.config)
    
    # Initialize analyzer
    analyzer = LipReaderSentimentAnalyzer(config)
    
    # Get model info
    info = analyzer.get_model_info()
    
    print("=== Lip Reader and Sentiment Analyzer Information ===")
    print(json.dumps(info, indent=2, ensure_ascii=False))


def train_model(args):
    """Train lip reading model"""
    logger.info(f"Training model with data from: {args.data_dir}")
    
    # This would require implementing training data loading and training loop
    # For now, just show a placeholder
    logger.warning("Training functionality not yet implemented")
    logger.info("To implement training:")
    logger.info("1. Create training data loader")
    logger.info("2. Implement training loop in lip_reader.py")
    logger.info("3. Add model saving and loading")
    logger.info("4. Implement evaluation metrics")


if __name__ == '__main__':
    main()
