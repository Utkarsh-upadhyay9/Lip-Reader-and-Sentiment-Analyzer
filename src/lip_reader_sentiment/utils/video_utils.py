"""
Video processing utilities
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Generator
import logging
from pathlib import Path

from .logger import get_logger

logger = get_logger(__name__)


def extract_frames(video_path: str, target_fps: Optional[int] = None) -> List[np.ndarray]:
    """
    Extract frames from video file
    
    Args:
        video_path: Path to video file
        target_fps: Target FPS for extraction (None to use original)
        
    Returns:
        List of video frames
    """
    try:
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        
        logger.info(f"Extracting frames from {video_path}: {total_frames} frames at {original_fps} FPS")
        
        frames = []
        frame_count = 0
        
        # Calculate frame sampling rate
        if target_fps is not None:
            frame_skip = max(1, int(original_fps / target_fps))
        else:
            frame_skip = 1
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Sample frames based on target FPS
            if frame_count % frame_skip == 0:
                frames.append(frame)
            
            frame_count += 1
        
        cap.release()
        
        logger.info(f"Extracted {len(frames)} frames")
        return frames
        
    except Exception as e:
        logger.error(f"Error extracting frames: {str(e)}")
        return []


def extract_frames_generator(
    video_path: str, 
    target_fps: Optional[int] = None
) -> Generator[np.ndarray, None, None]:
    """
    Extract frames from video as a generator (memory efficient)
    
    Args:
        video_path: Path to video file
        target_fps: Target FPS for extraction
        
    Yields:
        Video frames one by one
    """
    try:
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Calculate frame sampling rate
        if target_fps is not None:
            frame_skip = max(1, int(original_fps / target_fps))
        else:
            frame_skip = 1
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Sample frames based on target FPS
            if frame_count % frame_skip == 0:
                yield frame
            
            frame_count += 1
        
        cap.release()
        
    except Exception as e:
        logger.error(f"Error in frame generator: {str(e)}")


def resize_frame(frame: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """
    Resize frame to target size
    
    Args:
        frame: Input frame
        target_size: Target size (width, height)
        
    Returns:
        Resized frame
    """
    return cv2.resize(frame, target_size, interpolation=cv2.INTER_LINEAR)


def normalize_frame(frame: np.ndarray, method: str = "standard") -> np.ndarray:
    """
    Normalize frame pixel values
    
    Args:
        frame: Input frame
        method: Normalization method ("standard", "minmax", "zscore")
        
    Returns:
        Normalized frame
    """
    frame = frame.astype(np.float32)
    
    if method == "standard":
        # Normalize to [0, 1]
        return frame / 255.0
    
    elif method == "minmax":
        # Min-max normalization
        min_val = np.min(frame)
        max_val = np.max(frame)
        if max_val > min_val:
            return (frame - min_val) / (max_val - min_val)
        else:
            return frame
    
    elif method == "zscore":
        # Z-score normalization
        mean = np.mean(frame)
        std = np.std(frame)
        if std > 0:
            return (frame - mean) / std
        else:
            return frame - mean
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def convert_to_grayscale(frame: np.ndarray) -> np.ndarray:
    """
    Convert frame to grayscale
    
    Args:
        frame: Input frame (BGR or RGB)
        
    Returns:
        Grayscale frame
    """
    if len(frame.shape) == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        return frame


def enhance_contrast(frame: np.ndarray, alpha: float = 1.5, beta: int = 0) -> np.ndarray:
    """
    Enhance frame contrast
    
    Args:
        frame: Input frame
        alpha: Contrast control (1.0-3.0)
        beta: Brightness control (0-100)
        
    Returns:
        Enhanced frame
    """
    return cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)


def apply_gaussian_blur(frame: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """
    Apply Gaussian blur to frame
    
    Args:
        frame: Input frame
        kernel_size: Size of Gaussian kernel (odd number)
        
    Returns:
        Blurred frame
    """
    if kernel_size % 2 == 0:
        kernel_size += 1  # Ensure odd kernel size
    
    return cv2.GaussianBlur(frame, (kernel_size, kernel_size), 0)


def detect_motion(prev_frame: np.ndarray, curr_frame: np.ndarray, threshold: float = 30.0) -> np.ndarray:
    """
    Detect motion between two frames
    
    Args:
        prev_frame: Previous frame
        curr_frame: Current frame
        threshold: Motion detection threshold
        
    Returns:
        Motion mask
    """
    # Convert to grayscale if needed
    if len(prev_frame.shape) == 3:
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    else:
        prev_gray = prev_frame
    
    if len(curr_frame.shape) == 3:
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
    else:
        curr_gray = curr_frame
    
    # Calculate absolute difference
    diff = cv2.absdiff(prev_gray, curr_gray)
    
    # Apply threshold
    _, motion_mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
    
    return motion_mask


def stabilize_frame(frame: np.ndarray, prev_frame: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Basic frame stabilization
    
    Args:
        frame: Current frame
        prev_frame: Previous frame for reference
        
    Returns:
        Stabilized frame
    """
    if prev_frame is None:
        return frame
    
    try:
        # Convert to grayscale
        gray1 = convert_to_grayscale(prev_frame)
        gray2 = convert_to_grayscale(frame)
        
        # Detect features
        detector = cv2.ORB_create()
        kp1, des1 = detector.detectAndCompute(gray1, None)
        kp2, des2 = detector.detectAndCompute(gray2, None)
        
        if des1 is None or des2 is None:
            return frame
        
        # Match features
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = matcher.match(des1, des2)
        
        if len(matches) < 10:  # Not enough matches
            return frame
        
        # Extract matched points
        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        
        # Find transformation matrix
        M, _ = cv2.estimateAffinePartial2D(dst_pts, src_pts)
        
        if M is not None:
            # Apply transformation
            h, w = frame.shape[:2]
            stabilized = cv2.warpAffine(frame, M, (w, h))
            return stabilized
        else:
            return frame
    
    except Exception as e:
        logger.debug(f"Frame stabilization failed: {str(e)}")
        return frame


def create_video_from_frames(
    frames: List[np.ndarray], 
    output_path: str, 
    fps: float = 25.0
) -> bool:
    """
    Create video file from list of frames
    
    Args:
        frames: List of frames
        output_path: Output video file path
        fps: Output video FPS
        
    Returns:
        True if successful, False otherwise
    """
    try:
        if not frames:
            logger.error("No frames provided")
            return False
        
        # Get frame dimensions
        height, width = frames[0].shape[:2]
        
        # Define codec and create VideoWriter
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        for frame in frames:
            # Ensure frame is in BGR format
            if len(frame.shape) == 3 and frame.shape[2] == 3:
                out.write(frame)
            else:
                # Convert grayscale to BGR
                bgr_frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                out.write(bgr_frame)
        
        out.release()
        
        logger.info(f"Video saved to {output_path}")
        return True
        
    except Exception as e:
        logger.error(f"Error creating video: {str(e)}")
        return False


def get_video_info(video_path: str) -> dict:
    """
    Get video file information
    
    Args:
        video_path: Path to video file
        
    Returns:
        Dictionary with video information
    """
    try:
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            return {"error": f"Could not open video file: {video_path}"}
        
        info = {
            "file_path": video_path,
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "duration": 0.0,
            "codec": None,
            "file_size": 0
        }
        
        # Calculate duration
        if info["fps"] > 0:
            info["duration"] = info["frame_count"] / info["fps"]
        
        # Get file size
        try:
            file_size = Path(video_path).stat().st_size
            info["file_size"] = file_size
        except:
            pass
        
        cap.release()
        
        return info
        
    except Exception as e:
        return {"error": str(e)}


def crop_frame(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
    """
    Crop frame using bounding box
    
    Args:
        frame: Input frame
        bbox: Bounding box (x, y, width, height)
        
    Returns:
        Cropped frame
    """
    x, y, w, h = bbox
    
    # Ensure coordinates are within frame bounds
    height, width = frame.shape[:2]
    x = max(0, min(x, width))
    y = max(0, min(y, height))
    w = min(w, width - x)
    h = min(h, height - y)
    
    return frame[y:y+h, x:x+w]


def apply_histogram_equalization(frame: np.ndarray) -> np.ndarray:
    """
    Apply histogram equalization to improve contrast
    
    Args:
        frame: Input frame
        
    Returns:
        Equalized frame
    """
    if len(frame.shape) == 3:
        # Convert to LAB color space
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.equalizeHist(lab[:, :, 0])  # Equalize L channel
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    else:
        # Grayscale
        return cv2.equalizeHist(frame)


def denoise_frame(frame: np.ndarray, method: str = "gaussian") -> np.ndarray:
    """
    Denoise frame using various methods
    
    Args:
        frame: Input frame
        method: Denoising method ("gaussian", "bilateral", "nlmeans")
        
    Returns:
        Denoised frame
    """
    if method == "gaussian":
        return cv2.GaussianBlur(frame, (5, 5), 0)
    
    elif method == "bilateral":
        return cv2.bilateralFilter(frame, 9, 75, 75)
    
    elif method == "nlmeans":
        if len(frame.shape) == 3:
            return cv2.fastNlMeansDenoisingColored(frame, None, 10, 10, 7, 21)
        else:
            return cv2.fastNlMeansDenoising(frame, None, 10, 7, 21)
    
    else:
        raise ValueError(f"Unknown denoising method: {method}")


def calculate_frame_quality(frame: np.ndarray) -> dict:
    """
    Calculate various quality metrics for a frame
    
    Args:
        frame: Input frame
        
    Returns:
        Dictionary with quality metrics
    """
    # Convert to grayscale if needed
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    
    # Calculate metrics
    metrics = {}
    
    # Brightness (mean intensity)
    metrics["brightness"] = float(np.mean(gray))
    
    # Contrast (standard deviation)
    metrics["contrast"] = float(np.std(gray))
    
    # Sharpness (Laplacian variance)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    metrics["sharpness"] = float(np.var(laplacian))
    
    # Noise estimation (using median filter)
    median_filtered = cv2.medianBlur(gray, 5)
    noise = np.abs(gray.astype(np.float32) - median_filtered.astype(np.float32))
    metrics["noise_level"] = float(np.mean(noise))
    
    return metrics
