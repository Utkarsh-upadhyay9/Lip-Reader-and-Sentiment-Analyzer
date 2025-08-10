"""
Core class that integrates lip reading and sentiment analysis
"""

import logging
import numpy as np
from typing import Optional, Dict, Any, List, Tuple
import cv2

from .video_processor import VideoProcessor
from .lip_reader import LipReader
from .sentiment_analyzer import SentimentAnalyzer
from .utils.logger import get_logger

logger = get_logger(__name__)


class LipReaderSentimentAnalyzer:
    """
    Main class that combines lip reading and sentiment analysis capabilities
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Lip Reader and Sentiment Analyzer
        
        Args:
            config: Configuration dictionary for model settings
        """
        self.config = config or {}
        
        # Initialize components
        self.video_processor = VideoProcessor(self.config.get('video', {}))
        self.lip_reader = LipReader(self.config.get('lip_reader', {}))
        self.sentiment_analyzer = SentimentAnalyzer(self.config.get('sentiment', {}))
        
        logger.info("LipReaderSentimentAnalyzer initialized successfully")
    
    def process_video(self, video_path: str) -> Dict[str, Any]:
        """
        Process a video file to extract text and analyze sentiment
        
        Args:
            video_path: Path to the video file
            
        Returns:
            Dictionary containing extracted text, sentiment analysis, and metadata
        """
        try:
            logger.info(f"Processing video: {video_path}")
            
            # Step 1: Process video and extract lip sequences
            lip_sequences = self.video_processor.extract_lip_sequences(video_path)
            
            if not lip_sequences:
                logger.warning("No lip sequences extracted from video")
                return {"error": "No lip sequences found in video"}
            
            # Step 2: Perform lip reading
            extracted_text = self.lip_reader.predict_text(lip_sequences)
            
            if not extracted_text.strip():
                logger.warning("No text extracted from lip reading")
                return {"error": "No text could be extracted from lip movements"}
            
            # Step 3: Analyze sentiment
            sentiment_results = self.sentiment_analyzer.analyze(extracted_text)
            
            # Compile results
            results = {
                "video_path": video_path,
                "extracted_text": extracted_text,
                "sentiment": sentiment_results,
                "metadata": {
                    "total_frames": len(lip_sequences),
                    "processing_successful": True
                }
            }
            
            logger.info("Video processing completed successfully")
            return results
            
        except Exception as e:
            logger.error(f"Error processing video {video_path}: {str(e)}")
            return {
                "error": str(e),
                "video_path": video_path,
                "processing_successful": False
            }
    
    def process_video_stream(self, video_source: Any) -> Dict[str, Any]:
        """
        Process a real-time video stream
        
        Args:
            video_source: Video source (camera index, stream URL, etc.)
            
        Returns:
            Generator yielding real-time results
        """
        try:
            logger.info("Starting real-time video stream processing")
            
            cap = cv2.VideoCapture(video_source)
            
            if not cap.isOpened():
                raise ValueError(f"Could not open video source: {video_source}")
            
            frame_buffer = []
            buffer_size = self.config.get('stream_buffer_size', 30)  # 30 frames buffer
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame and add to buffer
                processed_frame = self.video_processor.preprocess_frame(frame)
                frame_buffer.append(processed_frame)
                
                # Process when buffer is full
                if len(frame_buffer) >= buffer_size:
                    try:
                        # Extract text from current buffer
                        text = self.lip_reader.predict_text(frame_buffer)
                        
                        if text.strip():
                            # Analyze sentiment
                            sentiment = self.sentiment_analyzer.analyze(text)
                            
                            yield {
                                "text": text,
                                "sentiment": sentiment,
                                "timestamp": cap.get(cv2.CAP_PROP_POS_MSEC)
                            }
                    
                    except Exception as e:
                        logger.warning(f"Error processing frame buffer: {str(e)}")
                    
                    # Clear buffer (keep some overlap)
                    frame_buffer = frame_buffer[buffer_size // 2:]
            
            cap.release()
            logger.info("Real-time processing completed")
            
        except Exception as e:
            logger.error(f"Error in real-time processing: {str(e)}")
            yield {"error": str(e)}
    
    def batch_process_videos(self, video_paths: List[str]) -> List[Dict[str, Any]]:
        """
        Process multiple videos in batch
        
        Args:
            video_paths: List of video file paths
            
        Returns:
            List of processing results for each video
        """
        results = []
        
        logger.info(f"Starting batch processing of {len(video_paths)} videos")
        
        for i, video_path in enumerate(video_paths):
            logger.info(f"Processing video {i+1}/{len(video_paths)}: {video_path}")
            result = self.process_video(video_path)
            results.append(result)
        
        logger.info("Batch processing completed")
        return results
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about loaded models
        
        Returns:
            Dictionary containing model information
        """
        return {
            "lip_reader": self.lip_reader.get_model_info(),
            "sentiment_analyzer": self.sentiment_analyzer.get_model_info(),
            "video_processor": self.video_processor.get_processor_info()
        }
