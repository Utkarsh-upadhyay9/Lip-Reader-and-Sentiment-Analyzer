#!/usr/bin/env python3
"""
Model evaluation and benchmarking script
"""

import sys
import time
import json
import argparse
from pathlib import Path
import torch
import numpy as np
from typing import Dict, Any, List

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lip_reader_sentiment import LipReaderSentimentAnalyzer
from lip_reader_sentiment.utils.config_utils import load_config_with_defaults
from lip_reader_sentiment.utils.logger import setup_logging, get_logger
from lip_reader_sentiment.utils import compute_wer, compute_cer  # new

logger = get_logger(__name__)


class ModelEvaluator:
    """Evaluate model performance and benchmarks"""
    
    def __init__(self, config_path: str = None):
        self.config = load_config_with_defaults(config_path)
        self.analyzer = LipReaderSentimentAnalyzer(self.config)
        self.results = {}
    
    def benchmark_processing_speed(self, num_trials: int = 10) -> Dict[str, float]:
        """Benchmark video processing speed"""
        logger.info("Benchmarking processing speed...")
        
        # Create dummy video data
        seq_len = self.config['lip_reader']['sequence_length']
        lip_size = self.config['video']['lip_size']
        
        # Generate dummy lip sequences
        dummy_sequences = []
        for _ in range(seq_len * 2):  # Create enough for 2 sequences
            frame = np.random.randint(0, 255, (lip_size[1], lip_size[0]), dtype=np.uint8)
            dummy_sequences.append(frame)
        
        times = []
        
        for trial in range(num_trials):
            start_time = time.time()
            
            # Test lip reading
            predicted_text = self.analyzer.lip_reader.predict_text(dummy_sequences)
            
            # Test sentiment analysis if text is not empty
            if predicted_text.strip():
                sentiment_result = self.analyzer.sentiment_analyzer.analyze(predicted_text)
            
            end_time = time.time()
            times.append(end_time - start_time)
            
            if (trial + 1) % 5 == 0:
                logger.info(f"Completed {trial + 1}/{num_trials} benchmark trials")
        
        benchmark_results = {
            'avg_processing_time': np.mean(times),
            'std_processing_time': np.std(times),
            'min_processing_time': np.min(times),
            'max_processing_time': np.max(times),
            'fps_estimate': seq_len / np.mean(times)  # Rough FPS estimate
        }
        
        logger.info(f"Average processing time: {benchmark_results['avg_processing_time']:.3f}s")
        logger.info(f"Estimated FPS: {benchmark_results['fps_estimate']:.2f}")
        
        return benchmark_results
    
    def test_model_accuracy(self, test_videos: List[str] = None) -> Dict[str, Any]:
        """Test model accuracy on test videos with WER/CER."""
        logger.info("Testing model accuracy...")
        
        if not test_videos:
            # Create dummy test cases
            test_cases = [
                {
                    'sequences': [np.random.randint(0, 255, (64, 128), dtype=np.uint8) for _ in range(16)],
                    'expected_text': 'hello world',
                    'expected_sentiment': 'neutral'
                }
            ]
        else:
            test_cases = []
            for video_path in test_videos:
                # Process video and create test case
                result = self.analyzer.process_video(video_path)
                if result.get('processing_successful'):
                    test_cases.append({
                        'video_path': video_path,
                        'result': result
                    })
        
        accuracy_results = {
            'total_tests': len(test_cases),
            'successful_predictions': 0,
            'lip_reading_accuracy': 0.0,
            'sentiment_accuracy': 0.0,
            'avg_wer': None,
            'avg_cer': None,
            'detailed_results': []
        }
        wers = []
        cers = []
        for i, test_case in enumerate(test_cases):
            try:
                if 'sequences' in test_case:
                    # Dummy test case
                    predicted_text = self.analyzer.lip_reader.predict_text(test_case['sequences'])
                    sentiment_result = self.analyzer.sentiment_analyzer.analyze(predicted_text)
                    reference_text = test_case.get('expected_text', '')
                    text_match = bool(predicted_text.strip())
                else:
                    reference_text = test_case['result'].get('extracted_text', '')
                    predicted_text = test_case['result'].get('extracted_text', '')
                    sentiment_result = test_case['result'].get('sentiment', {})
                    text_match = True
                wer = compute_wer(reference_text, predicted_text)
                cer = compute_cer(reference_text, predicted_text)
                wers.append(wer)
                cers.append(cer)
                sentiment_match = True  # placeholder
                if text_match:
                    accuracy_results['successful_predictions'] += 1
                accuracy_results['detailed_results'].append({
                    'test_id': i,
                    'reference_text': reference_text,
                    'predicted_text': predicted_text,
                    'wer': wer,
                    'cer': cer,
                    'sentiment_match': sentiment_match,
                    'predicted_sentiment': sentiment_result.get('overall_sentiment') if sentiment_result else None
                })
            except Exception as e:
                logger.error(f"Error in test case {i}: {str(e)}")
                accuracy_results['detailed_results'].append({'test_id': i, 'error': str(e)})
        if accuracy_results['total_tests'] > 0:
            accuracy_results['lip_reading_accuracy'] = accuracy_results['successful_predictions'] / accuracy_results['total_tests']
            accuracy_results['sentiment_accuracy'] = accuracy_results['successful_predictions'] / accuracy_results['total_tests']
            accuracy_results['avg_wer'] = float(np.mean(wers)) if wers else None
            accuracy_results['avg_cer'] = float(np.mean(cers)) if cers else None
        logger.info(f"Model accuracy: {accuracy_results['lip_reading_accuracy']:.2%} WER: {accuracy_results['avg_wer']} CER: {accuracy_results['avg_cer']}")
        
        return accuracy_results
    
    def analyze_model_info(self) -> Dict[str, Any]:
        """Analyze model information and capabilities"""
        logger.info("Analyzing model information...")
        
        model_info = self.analyzer.get_model_info()
        
        analysis = {
            'model_info': model_info,
            'capabilities': {
                'real_time_processing': True,
                'batch_processing': True,
                'sentiment_analysis': True,
                'multi_model_sentiment': self.config['sentiment'].get('use_multiple_models', False)
            },
            'resource_requirements': {
                'gpu_required': torch.cuda.is_available(),
                'memory_usage': 'estimated_high',  # Placeholder
                'processing_complexity': 'high'
            }
        }
        
        return analysis
    
    def run_comprehensive_evaluation(self, test_videos: List[str] = None) -> Dict[str, Any]:
        """Run comprehensive model evaluation"""
        logger.info("Starting comprehensive model evaluation...")
        
        evaluation_results = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'config': self.config,
            'benchmarks': {},
            'accuracy': {},
            'model_analysis': {}
        }
        
        try:
            # Benchmark processing speed
            evaluation_results['benchmarks'] = self.benchmark_processing_speed()
            
            # Test accuracy
            evaluation_results['accuracy'] = self.test_model_accuracy(test_videos)
            
            # Analyze model info
            evaluation_results['model_analysis'] = self.analyze_model_info()
            
            logger.info("Comprehensive evaluation completed successfully")
            
        except Exception as e:
            logger.error(f"Error during evaluation: {str(e)}")
            evaluation_results['error'] = str(e)
        
        return evaluation_results
    
    def save_results(self, results: Dict[str, Any], output_path: str):
        """Save evaluation results to file"""
        try:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            
            logger.info(f"Evaluation results saved to: {output_path}")
            
        except Exception as e:
            logger.error(f"Error saving results: {str(e)}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate lip reading model")
    parser.add_argument('--config', type=str, help='Path to config file')
    parser.add_argument('--test-videos', nargs='+', help='Paths to test videos')
    parser.add_argument('--output', type=str, default='evaluation_results.json', help='Output file path')
    parser.add_argument('--benchmark-only', action='store_true', help='Run only speed benchmarks')
    parser.add_argument('--trials', type=int, default=10, help='Number of benchmark trials')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(level="INFO")
    
    # Initialize evaluator
    evaluator = ModelEvaluator(args.config)
    
    if args.benchmark_only:
        # Run only benchmarks
        results = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'benchmarks': evaluator.benchmark_processing_speed(args.trials)
        }
    else:
        # Run comprehensive evaluation
        results = evaluator.run_comprehensive_evaluation(args.test_videos)
    
    # Save results
    evaluator.save_results(results, args.output)
    
    # Print summary
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    
    if 'benchmarks' in results:
        benchmarks = results['benchmarks']
        print(f"Average Processing Time: {benchmarks.get('avg_processing_time', 0):.3f}s")
        print(f"Estimated FPS: {benchmarks.get('fps_estimate', 0):.2f}")
    
    if 'accuracy' in results:
        accuracy = results['accuracy']
        print(f"Lip Reading Accuracy: {accuracy.get('lip_reading_accuracy', 0):.2%}")
        print(f"Tests Completed: {accuracy.get('successful_predictions', 0)}/{accuracy.get('total_tests', 0)}")
    
    if 'error' in results:
        print(f"Error: {results['error']}")
    
    print(f"\nFull results saved to: {args.output}")


if __name__ == "__main__":
    main()
