"""
FastAPI server for Lip Reader and Sentiment Analyzer
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import tempfile
import shutil
import sys
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
import logging

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lip_reader_sentiment import LipReaderSentimentAnalyzer
from lip_reader_sentiment.utils.config_utils import load_config_with_defaults
from lip_reader_sentiment.utils.logger import setup_logging

# Setup logging
setup_logging(level="INFO")
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Lip Reader & Sentiment Analyzer API",
    description="API for lip reading and sentiment analysis from video",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global analyzer instance
analyzer: Optional[LipReaderSentimentAnalyzer] = None


@app.on_event("startup")
async def startup_event():
    """Initialize the analyzer on startup"""
    global analyzer
    try:
        logger.info("Initializing Lip Reader and Sentiment Analyzer...")
        config_path = Path(__file__).parent.parent / "config.yaml"
        config = load_config_with_defaults(config_path)
        analyzer = LipReaderSentimentAnalyzer(config)
        logger.info("Analyzer initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize analyzer: {str(e)}")
        raise


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Lip Reader & Sentiment Analyzer API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "process_video": "/process-video",
            "health": "/health",
            "model_info": "/model-info",
            "docs": "/docs"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    global analyzer
    
    status = "healthy" if analyzer is not None else "unhealthy"
    
    return {
        "status": status,
        "analyzer_loaded": analyzer is not None,
        "timestamp": Path(__file__).stat().st_mtime
    }


@app.get("/model-info")
async def get_model_info():
    """Get information about loaded models"""
    global analyzer
    
    if analyzer is None:
        raise HTTPException(status_code=503, detail="Analyzer not initialized")
    
    try:
        model_info = analyzer.get_model_info()
        return JSONResponse(content=model_info)
    except Exception as e:
        logger.error(f"Error getting model info: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/process-video")
async def process_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    skip_sentiment: bool = False
):
    """
    Process uploaded video file for lip reading and sentiment analysis
    """
    global analyzer
    
    if analyzer is None:
        raise HTTPException(status_code=503, detail="Analyzer not initialized")
    
    # Validate file type
    if not file.filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
        raise HTTPException(status_code=400, detail="Unsupported file format")
    
    # Create temporary file
    temp_dir = Path(tempfile.mkdtemp())
    temp_file = temp_dir / file.filename
    
    try:
        # Save uploaded file
        with open(temp_file, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        logger.info(f"Processing video: {file.filename}")
        
        # Process video
        result = analyzer.process_video(str(temp_file))
        
        # Clean up temporary file in background
        background_tasks.add_task(cleanup_temp_file, temp_dir)
        
        # Modify result based on skip_sentiment flag
        if skip_sentiment and 'sentiment' in result:
            del result['sentiment']
        
        # Add processing metadata
        result['api_metadata'] = {
            'filename': file.filename,
            'file_size': file.size,
            'skip_sentiment': skip_sentiment
        }
        
        return JSONResponse(content=result)
        
    except Exception as e:
        logger.error(f"Error processing video: {str(e)}")
        # Clean up on error
        background_tasks.add_task(cleanup_temp_file, temp_dir)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze-text")
async def analyze_text(text_data: Dict[str, str]):
    """
    Analyze sentiment of provided text
    """
    global analyzer
    
    if analyzer is None:
        raise HTTPException(status_code=503, detail="Analyzer not initialized")
    
    text = text_data.get("text", "")
    
    if not text.strip():
        raise HTTPException(status_code=400, detail="Empty text provided")
    
    try:
        logger.info(f"Analyzing text sentiment: {text[:50]}...")
        
        result = analyzer.sentiment_analyzer.analyze(text)
        
        return JSONResponse(content=result)
        
    except Exception as e:
        logger.error(f"Error analyzing text: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch-process")
async def batch_process_videos(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...)
):
    """
    Process multiple video files in batch
    """
    global analyzer
    
    if analyzer is None:
        raise HTTPException(status_code=503, detail="Analyzer not initialized")
    
    if len(files) > 10:  # Limit batch size
        raise HTTPException(status_code=400, detail="Too many files (max 10)")
    
    temp_dir = Path(tempfile.mkdtemp())
    temp_files = []
    
    try:
        # Save all uploaded files
        for file in files:
            if not file.filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                continue  # Skip unsupported files
            
            temp_file = temp_dir / file.filename
            with open(temp_file, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            temp_files.append(str(temp_file))
        
        logger.info(f"Batch processing {len(temp_files)} videos")
        
        # Process videos
        results = analyzer.batch_process_videos(temp_files)
        
        # Clean up temporary files in background
        background_tasks.add_task(cleanup_temp_file, temp_dir)
        
        # Add metadata
        batch_result = {
            "total_files": len(files),
            "processed_files": len(temp_files),
            "results": results,
            "batch_metadata": {
                "skipped_files": len(files) - len(temp_files)
            }
        }
        
        return JSONResponse(content=batch_result)
        
    except Exception as e:
        logger.error(f"Error in batch processing: {str(e)}")
        background_tasks.add_task(cleanup_temp_file, temp_dir)
        raise HTTPException(status_code=500, detail=str(e))


async def cleanup_temp_file(temp_path: Path):
    """Clean up temporary files"""
    try:
        if temp_path.exists():
            if temp_path.is_dir():
                shutil.rmtree(temp_path)
            else:
                temp_path.unlink()
        logger.debug(f"Cleaned up temporary file: {temp_path}")
    except Exception as e:
        logger.warning(f"Failed to clean up {temp_path}: {str(e)}")


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler"""
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )


if __name__ == "__main__":
    # Run the server
    uvicorn.run(
        "fastapi_server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
