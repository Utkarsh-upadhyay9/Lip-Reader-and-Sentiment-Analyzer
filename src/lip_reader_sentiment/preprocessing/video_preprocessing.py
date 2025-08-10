"""
Video preprocessing for lip reading
"""

import cv2
import numpy as np
import dlib
import mediapipe as mp
from typing import List, Tuple, Optional, Dict, Any
import logging
from pathlib import Path
import pickle

from ..utils.logger import get_logger
from ..utils.video_utils import (
    extract_frames, normalize_frame, convert_to_grayscale,
    enhance_contrast, apply_histogram_equalization
)

logger = get_logger(__name__)


class VideoPreprocessor:
    """
    Advanced video preprocessing for lip reading tasks
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize video preprocessor
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # Processing parameters
        self.target_fps = self.config.get('target_fps', 25)
        self.lip_size = tuple(self.config.get('lip_size', (128, 64)))
        self.sequence_length = self.config.get('sequence_length', 16)
        self.lip_padding = self.config.get('lip_padding', 10)
        
        # Quality parameters
        self.apply_histogram_eq = self.config.get('apply_histogram_eq', True)
        self.enhance_contrast_flag = self.config.get('enhance_contrast', True)
        self.denoise = self.config.get('denoise', True)
        
        # Initialize face detection
        self._init_face_detection()
        
        # Cache for processed data
        self.cache = {}
        
        logger.info("VideoPreprocessor initialized")
    
    def _init_face_detection(self):
        """Initialize face detection and landmark models"""
        try:
            # dlib face detector
            self.face_detector = dlib.get_frontal_face_detector()
            
            # Shape predictor (68 facial landmarks)
            predictor_path = self.config.get('shape_predictor_path', 
                                           'models/shape_predictor_68_face_landmarks.dat')
            
            if Path(predictor_path).exists():
                self.landmark_predictor = dlib.shape_predictor(predictor_path)
                logger.info("dlib shape predictor loaded")
            else:
                logger.warning(f"Shape predictor not found: {predictor_path}")
                self.landmark_predictor = None
            
            # MediaPipe Face Mesh
            self.mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            
            # Lip landmark indices for MediaPipe (simplified)
            self.lip_landmarks_indices = [
                61, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318,
                78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308
            ]
            
            logger.info("Face detection models initialized")
            
        except Exception as e:
            logger.error(f"Error initializing face detection: {str(e)}")
    
    def preprocess_video(self, video_path: str) -> Dict[str, Any]:
        """
        Preprocess entire video for lip reading
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary containing preprocessed data
        """
        try:
            logger.info(f"Preprocessing video: {video_path}")
            
            # Extract frames
            frames = extract_frames(video_path, self.target_fps)
            
            if not frames:
                return {"error": "No frames extracted from video"}
            
            # Process each frame
            lip_sequences = []
            face_detected_count = 0
            
            for i, frame in enumerate(frames):
                # Preprocess frame
                processed_frame = self._preprocess_frame(frame)
                
                # Extract lip region
                lip_region = self._extract_lip_region(processed_frame, frame)
                
                if lip_region is not None:
                    lip_sequences.append(lip_region)
                    face_detected_count += 1
                else:
                    # Use previous frame if available, otherwise zero frame
                    if lip_sequences:
                        lip_sequences.append(lip_sequences[-1])
                    else:
                        lip_sequences.append(np.zeros(self.lip_size, dtype=np.float32))
            
            # Create sequences
            sequences = self._create_sequences(lip_sequences)
            
            # Calculate quality metrics
            quality_metrics = self._calculate_video_quality(frames, face_detected_count)
            
            result = {
                "sequences": sequences,
                "original_frame_count": len(frames),
                "processed_frame_count": len(lip_sequences),
                "face_detection_rate": face_detected_count / len(frames),
                "sequence_count": len(sequences),
                "quality_metrics": quality_metrics,
                "preprocessing_successful": True
            }
            
            logger.info(f"Video preprocessing completed: {len(sequences)} sequences created")
            return result
            
        except Exception as e:
            logger.error(f"Error preprocessing video {video_path}: {str(e)}")
            return {"error": str(e), "preprocessing_successful": False}
    
    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply preprocessing to a single frame
        
        Args:
            frame: Input frame
            
        Returns:
            Preprocessed frame
        """
        processed = frame.copy()
        
        # Denoise if enabled
        if self.denoise:
            processed = cv2.bilateralFilter(processed, 9, 75, 75)
        
        # Enhance contrast if enabled
        if self.enhance_contrast_flag:
            processed = enhance_contrast(processed, alpha=1.2, beta=10)
        
        # Apply histogram equalization if enabled
        if self.apply_histogram_eq:
            processed = apply_histogram_equalization(processed)
        
        return processed
    
    def _extract_lip_region(self, processed_frame: np.ndarray, original_frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract lip region from preprocessed frame
        
        Args:
            processed_frame: Preprocessed frame for detection
            original_frame: Original frame for extraction
            
        Returns:
            Extracted lip region or None if not found
        """
        # Try dlib detection first
        lip_region = self._extract_lip_dlib(processed_frame, original_frame)
        
        # Fallback to MediaPipe if dlib fails
        if lip_region is None:
            lip_region = self._extract_lip_mediapipe(processed_frame, original_frame)
        
        return lip_region
    
    def _extract_lip_dlib(self, processed_frame: np.ndarray, original_frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract lip region using dlib
        
        Args:
            processed_frame: Frame for detection
            original_frame: Frame for extraction
            
        Returns:
            Extracted lip region or None
        """
        try:
            if self.landmark_predictor is None:
                return None
            
            # Convert to grayscale for dlib
            gray = convert_to_grayscale(processed_frame)
            
            # Detect faces
            faces = self.face_detector(gray)
            
            if len(faces) == 0:
                return None
            
            # Use the largest face
            face = max(faces, key=lambda f: f.width() * f.height())
            
            # Get facial landmarks
            landmarks = self.landmark_predictor(gray, face)
            
            # Extract lip landmarks (points 48-67)
            lip_points = []
            for i in range(48, 68):
                x = landmarks.part(i).x
                y = landmarks.part(i).y
                lip_points.append((x, y))
            
            # Calculate bounding box
            lip_points = np.array(lip_points)
            x_min, y_min = np.min(lip_points, axis=0)
            x_max, y_max = np.max(lip_points, axis=0)
            
            # Add padding
            x_min = max(0, x_min - self.lip_padding)
            y_min = max(0, y_min - self.lip_padding)
            x_max = min(original_frame.shape[1], x_max + self.lip_padding)
            y_max = min(original_frame.shape[0], y_max + self.lip_padding)
            
            # Extract lip region
            lip_region = original_frame[y_min:y_max, x_min:x_max]
            
            if lip_region.size == 0:
                return None
            
            # Process lip region
            return self._process_lip_region(lip_region)
            
        except Exception as e:
            logger.debug(f"dlib lip extraction failed: {str(e)}")
            return None
    
    def _extract_lip_mediapipe(self, processed_frame: np.ndarray, original_frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract lip region using MediaPipe
        
        Args:
            processed_frame: Frame for detection
            original_frame: Frame for extraction
            
        Returns:
            Extracted lip region or None
        """
        try:
            # Convert BGR to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb_frame)
            
            if not results.multi_face_landmarks:
                return None
            
            face_landmarks = results.multi_face_landmarks[0]
            h, w = processed_frame.shape[:2]
            
            # Extract lip landmarks
            lip_points = []
            for idx in self.lip_landmarks_indices:
                x = int(face_landmarks.landmark[idx].x * w)
                y = int(face_landmarks.landmark[idx].y * h)
                lip_points.append((x, y))
            
            # Calculate bounding box
            lip_points = np.array(lip_points)
            x_min, y_min = np.min(lip_points, axis=0)
            x_max, y_max = np.max(lip_points, axis=0)
            
            # Add padding
            x_min = max(0, x_min - self.lip_padding)
            y_min = max(0, y_min - self.lip_padding)
            x_max = min(w, x_max + self.lip_padding)
            y_max = min(h, y_max + self.lip_padding)
            
            # Extract lip region
            lip_region = original_frame[y_min:y_max, x_min:x_max]
            
            if lip_region.size == 0:
                return None
            
            # Process lip region
            return self._process_lip_region(lip_region)
            
        except Exception as e:
            logger.debug(f"MediaPipe lip extraction failed: {str(e)}")
            return None
    
    def _process_lip_region(self, lip_region: np.ndarray) -> np.ndarray:
        """
        Process extracted lip region
        
        Args:
            lip_region: Raw lip region
            
        Returns:
            Processed lip region
        """
        # Resize to target size
        resized = cv2.resize(lip_region, self.lip_size, interpolation=cv2.INTER_CUBIC)
        
        # Convert to grayscale
        if len(resized.shape) == 3:
            gray = convert_to_grayscale(resized)
        else:
            gray = resized
        
        # Normalize
        normalized = normalize_frame(gray, method="standard")
        
        # Apply additional preprocessing
        if self.apply_histogram_eq:
            # Convert back to uint8 for histogram equalization
            uint8_frame = (normalized * 255).astype(np.uint8)
            equalized = cv2.equalizeHist(uint8_frame)
            normalized = equalized.astype(np.float32) / 255.0
        
        return normalized
    
    def _create_sequences(self, lip_regions: List[np.ndarray]) -> List[np.ndarray]:
        """
        Create overlapping sequences from lip regions
        
        Args:
            lip_regions: List of lip regions
            
        Returns:
            List of sequences
        """
        if len(lip_regions) < self.sequence_length:
            # Pad with last frame if sequence is too short
            while len(lip_regions) < self.sequence_length:
                if lip_regions:
                    lip_regions.append(lip_regions[-1])
                else:
                    lip_regions.append(np.zeros(self.lip_size, dtype=np.float32))
        
        sequences = []
        step_size = self.config.get('sequence_step', self.sequence_length // 2)
        
        for i in range(0, len(lip_regions) - self.sequence_length + 1, step_size):
            sequence = lip_regions[i:i + self.sequence_length]
            sequences.append(np.array(sequence))
        
        return sequences
    
    def _calculate_video_quality(self, frames: List[np.ndarray], face_detected_count: int) -> Dict[str, float]:
        """
        Calculate quality metrics for the video
        
        Args:
            frames: List of video frames
            face_detected_count: Number of frames with detected faces
            
        Returns:
            Dictionary of quality metrics
        """
        if not frames:
            return {}
        
        # Sample frames for quality analysis
        sample_indices = np.linspace(0, len(frames) - 1, min(10, len(frames)), dtype=int)
        sample_frames = [frames[i] for i in sample_indices]
        
        # Calculate metrics
        brightness_scores = []
        contrast_scores = []
        sharpness_scores = []
        
        for frame in sample_frames:
            gray = convert_to_grayscale(frame)
            
            # Brightness (mean intensity)
            brightness = np.mean(gray)
            brightness_scores.append(brightness)
            
            # Contrast (standard deviation)
            contrast = np.std(gray)
            contrast_scores.append(contrast)
            
            # Sharpness (Laplacian variance)
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            sharpness = np.var(laplacian)
            sharpness_scores.append(sharpness)
        
        return {
            "face_detection_rate": face_detected_count / len(frames),
            "avg_brightness": float(np.mean(brightness_scores)),
            "avg_contrast": float(np.mean(contrast_scores)),
            "avg_sharpness": float(np.mean(sharpness_scores)),
            "brightness_std": float(np.std(brightness_scores)),
            "contrast_std": float(np.std(contrast_scores)),
            "frame_count": len(frames)
        }
    
    def preprocess_frame_realtime(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Preprocess single frame for real-time processing
        
        Args:
            frame: Input frame
            
        Returns:
            Processed lip region or None
        """
        try:
            # Quick preprocessing
            processed = self._preprocess_frame(frame)
            
            # Extract lip region
            lip_region = self._extract_lip_region(processed, frame)
            
            return lip_region
            
        except Exception as e:
            logger.debug(f"Real-time preprocessing failed: {str(e)}")
            return None
    
    def save_preprocessing_cache(self, cache_path: str):
        """
        Save preprocessing cache to file
        
        Args:
            cache_path: Path to save cache
        """
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(self.cache, f)
            logger.info(f"Preprocessing cache saved to {cache_path}")
        except Exception as e:
            logger.error(f"Error saving cache: {str(e)}")
    
    def load_preprocessing_cache(self, cache_path: str):
        """
        Load preprocessing cache from file
        
        Args:
            cache_path: Path to cache file
        """
        try:
            if Path(cache_path).exists():
                with open(cache_path, 'rb') as f:
                    self.cache = pickle.load(f)
                logger.info(f"Preprocessing cache loaded from {cache_path}")
        except Exception as e:
            logger.error(f"Error loading cache: {str(e)}")
    
    def get_preprocessing_info(self) -> Dict[str, Any]:
        """
        Get information about preprocessing configuration
        
        Returns:
            Dictionary with preprocessing information
        """
        return {
            "target_fps": self.target_fps,
            "lip_size": self.lip_size,
            "sequence_length": self.sequence_length,
            "lip_padding": self.lip_padding,
            "apply_histogram_eq": self.apply_histogram_eq,
            "enhance_contrast": self.enhance_contrast_flag,
            "denoise": self.denoise,
            "has_dlib_predictor": self.landmark_predictor is not None,
            "cache_size": len(self.cache)
        }
