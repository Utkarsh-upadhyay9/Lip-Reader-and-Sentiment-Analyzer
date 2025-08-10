"""
Video processing module for face detection, lip extraction, and preprocessing
"""

import cv2
import numpy as np
import dlib
import logging
from typing import List, Tuple, Optional, Dict, Any
import mediapipe as mp

from .utils.logger import get_logger

logger = get_logger(__name__)


class VideoProcessor:
    """
    Handles video processing, face detection, and lip region extraction
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize the video processor
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # Initialize face detection models
        self._init_face_detectors()
        
        # Video processing parameters
        self.target_fps = self.config.get('target_fps', 25)
        self.lip_size = self.config.get('lip_size', (128, 64))  # (width, height)
        self.sequence_length = self.config.get('sequence_length', 16)
        
        logger.info("VideoProcessor initialized")
    
    def _init_face_detectors(self):
        """Initialize face and landmark detection models"""
        try:
            # Initialize dlib face detector and landmark predictor
            self.face_detector = dlib.get_frontal_face_detector()
            
            # You'll need to download the shape predictor model
            predictor_path = self.config.get('shape_predictor_path', 
                                           'models/shape_predictor_68_face_landmarks.dat')
            self.landmark_predictor = dlib.shape_predictor(predictor_path)
            
            # Initialize MediaPipe face mesh as backup
            self.mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5
            )
            
            logger.info("Face detection models initialized")
            
        except Exception as e:
            logger.warning(f"Error initializing face detectors: {str(e)}")
            logger.warning("Some face detection features may not work properly")
    
    def extract_lip_sequences(self, video_path: str) -> List[np.ndarray]:
        """
        Extract lip sequences from video file
        
        Args:
            video_path: Path to video file
            
        Returns:
            List of lip image sequences
        """
        try:
            cap = cv2.VideoCapture(video_path)
            
            if not cap.isOpened():
                raise ValueError(f"Could not open video file: {video_path}")
            
            # Get video properties
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            original_fps = cap.get(cv2.CAP_PROP_FPS)
            
            logger.info(f"Processing video: {total_frames} frames at {original_fps} FPS")
            
            lip_sequences = []
            frame_count = 0
            
            # Calculate frame sampling rate
            frame_skip = max(1, int(original_fps / self.target_fps))
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Skip frames to achieve target FPS
                if frame_count % frame_skip == 0:
                    lip_region = self.extract_lip_region(frame)
                    
                    if lip_region is not None:
                        lip_sequences.append(lip_region)
                
                frame_count += 1
            
            cap.release()
            
            logger.info(f"Extracted {len(lip_sequences)} lip regions from video")
            return lip_sequences
            
        except Exception as e:
            logger.error(f"Error extracting lip sequences: {str(e)}")
            return []
    
    def extract_lip_region(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract lip region from a single frame
        
        Args:
            frame: Input frame
            
        Returns:
            Extracted and normalized lip region or None if not found
        """
        try:
            # Convert to grayscale for dlib
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_detector(gray)
            
            if len(faces) == 0:
                # Try with MediaPipe as backup
                return self._extract_lip_mediapipe(frame)
            
            # Use the first detected face
            face = faces[0]
            
            # Get facial landmarks
            landmarks = self.landmark_predictor(gray, face)
            
            # Extract lip landmarks (points 48-67 in 68-point model)
            lip_points = []
            for i in range(48, 68):
                x = landmarks.part(i).x
                y = landmarks.part(i).y
                lip_points.append((x, y))
            
            # Calculate bounding box for lips
            lip_points = np.array(lip_points)
            x_min, y_min = np.min(lip_points, axis=0)
            x_max, y_max = np.max(lip_points, axis=0)
            
            # Add padding
            padding = self.config.get('lip_padding', 10)
            x_min = max(0, x_min - padding)
            y_min = max(0, y_min - padding)
            x_max = min(frame.shape[1], x_max + padding)
            y_max = min(frame.shape[0], y_max + padding)
            
            # Extract and resize lip region
            lip_region = frame[y_min:y_max, x_min:x_max]
            
            if lip_region.size == 0:
                return None
            
            # Resize to target size
            lip_region = cv2.resize(lip_region, self.lip_size)
            
            # Normalize
            lip_region = self._normalize_lip_region(lip_region)
            
            return lip_region
            
        except Exception as e:
            logger.debug(f"Error extracting lip region: {str(e)}")
            return None
    
    def _extract_lip_mediapipe(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract lip region using MediaPipe as backup method
        
        Args:
            frame: Input frame
            
        Returns:
            Extracted lip region or None
        """
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb_frame)
            
            if not results.multi_face_landmarks:
                return None
            
            face_landmarks = results.multi_face_landmarks[0]
            
            # MediaPipe lip landmark indices (simplified)
            lip_indices = [61, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318]
            
            h, w = frame.shape[:2]
            lip_points = []
            
            for idx in lip_indices:
                x = int(face_landmarks.landmark[idx].x * w)
                y = int(face_landmarks.landmark[idx].y * h)
                lip_points.append((x, y))
            
            # Calculate bounding box
            lip_points = np.array(lip_points)
            x_min, y_min = np.min(lip_points, axis=0)
            x_max, y_max = np.max(lip_points, axis=0)
            
            # Add padding and extract
            padding = self.config.get('lip_padding', 10)
            x_min = max(0, x_min - padding)
            y_min = max(0, y_min - padding)
            x_max = min(w, x_max + padding)
            y_max = min(h, y_max + padding)
            
            lip_region = frame[y_min:y_max, x_min:x_max]
            
            if lip_region.size == 0:
                return None
            
            lip_region = cv2.resize(lip_region, self.lip_size)
            lip_region = self._normalize_lip_region(lip_region)
            
            return lip_region
            
        except Exception as e:
            logger.debug(f"MediaPipe lip extraction failed: {str(e)}")
            return None
    
    def _normalize_lip_region(self, lip_region: np.ndarray) -> np.ndarray:
        """
        Normalize lip region for model input
        
        Args:
            lip_region: Raw lip region
            
        Returns:
            Normalized lip region
        """
        # Convert to grayscale if needed
        if len(lip_region.shape) == 3:
            lip_region = cv2.cvtColor(lip_region, cv2.COLOR_BGR2GRAY)
        
        # Normalize pixel values to [0, 1]
        lip_region = lip_region.astype(np.float32) / 255.0
        
        # Apply histogram equalization for better contrast
        if self.config.get('apply_histogram_eq', True):
            lip_region = cv2.equalizeHist((lip_region * 255).astype(np.uint8))
            lip_region = lip_region.astype(np.float32) / 255.0
        
        return lip_region
    
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess a single frame for real-time processing
        
        Args:
            frame: Input frame
            
        Returns:
            Preprocessed frame
        """
        # Extract lip region
        lip_region = self.extract_lip_region(frame)
        
        if lip_region is None:
            # Return empty frame if no lips detected
            return np.zeros(self.lip_size, dtype=np.float32)
        
        return lip_region
    
    def create_sequences(self, lip_regions: List[np.ndarray]) -> List[np.ndarray]:
        """
        Create sequences of lip regions for model input
        
        Args:
            lip_regions: List of individual lip regions
            
        Returns:
            List of sequences ready for model input
        """
        sequences = []
        
        if len(lip_regions) < self.sequence_length:
            # Pad with last frame if sequence is too short
            while len(lip_regions) < self.sequence_length:
                if lip_regions:
                    lip_regions.append(lip_regions[-1])
                else:
                    lip_regions.append(np.zeros(self.lip_size, dtype=np.float32))
        
        # Create overlapping sequences
        step_size = self.config.get('sequence_step', self.sequence_length // 2)
        
        for i in range(0, len(lip_regions) - self.sequence_length + 1, step_size):
            sequence = lip_regions[i:i + self.sequence_length]
            sequences.append(np.array(sequence))
        
        return sequences
    
    def get_processor_info(self) -> Dict[str, Any]:
        """
        Get information about the processor configuration
        
        Returns:
            Dictionary with processor information
        """
        return {
            "target_fps": self.target_fps,
            "lip_size": self.lip_size,
            "sequence_length": self.sequence_length,
            "face_detector": "dlib + MediaPipe",
            "config": self.config
        }
