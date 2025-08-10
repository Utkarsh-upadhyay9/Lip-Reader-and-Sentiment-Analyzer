"""
Sentiment analysis module using pre-trained models and custom analysis
"""

import logging
import numpy as np
from typing import Dict, Any, List, Optional
import torch
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    pipeline
)
from textblob import TextBlob
import re

from .utils.logger import get_logger

logger = get_logger(__name__)


class SentimentAnalyzer:
    """
    Sentiment analysis engine for analyzing extracted text
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize the sentiment analyzer
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Model selection
        self.model_name = self.config.get('model_name', 'cardiffnlp/twitter-roberta-base-sentiment-latest')
        self.use_multiple_models = self.config.get('use_multiple_models', True)
        
        # Initialize models
        self.models = {}
        self.tokenizers = {}
        self.pipelines = {}
        
        self._initialize_models()
        
        logger.info("SentimentAnalyzer initialized successfully")
    
    def _initialize_models(self):
        """Initialize sentiment analysis models"""
        try:
            # Primary model (RoBERTa)
            self._load_roberta_model()
            
            # Additional models if enabled
            if self.use_multiple_models:
                self._load_additional_models()
            
            logger.info(f"Loaded sentiment models on device: {self.device}")
            
        except Exception as e:
            logger.error(f"Error initializing sentiment models: {str(e)}")
            logger.warning("Falling back to TextBlob-only sentiment analysis")
    
    def _load_roberta_model(self):
        """Load RoBERTa sentiment model"""
        try:
            model_name = self.model_name
            
            # Load tokenizer and model
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSequenceClassification.from_pretrained(model_name)
            model.to(self.device)
            
            # Create pipeline
            sentiment_pipeline = pipeline(
                "sentiment-analysis",
                model=model,
                tokenizer=tokenizer,
                device=0 if self.device.type == 'cuda' else -1
            )
            
            self.tokenizers['roberta'] = tokenizer
            self.models['roberta'] = model
            self.pipelines['roberta'] = sentiment_pipeline
            
            logger.info("RoBERTa sentiment model loaded successfully")
            
        except Exception as e:
            logger.warning(f"Failed to load RoBERTa model: {str(e)}")
    
    def _load_additional_models(self):
        """Load additional sentiment models for ensemble"""
        additional_models = [
            'distilbert-base-uncased-finetuned-sst-2-english',
            'nlptown/bert-base-multilingual-uncased-sentiment'
        ]
        
        for model_name in additional_models:
            try:
                sentiment_pipeline = pipeline(
                    "sentiment-analysis",
                    model=model_name,
                    device=0 if self.device.type == 'cuda' else -1
                )
                
                self.pipelines[model_name.split('/')[-1]] = sentiment_pipeline
                logger.info(f"Loaded additional model: {model_name}")
                
            except Exception as e:
                logger.warning(f"Failed to load {model_name}: {str(e)}")
    
    def analyze(self, text: str) -> Dict[str, Any]:
        """
        Analyze sentiment of input text
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary containing comprehensive sentiment analysis
        """
        if not text or not text.strip():
            return self._empty_result()
        
        try:
            # Clean and preprocess text
            cleaned_text = self._preprocess_text(text)
            
            results = {
                "original_text": text,
                "cleaned_text": cleaned_text,
                "sentiment_scores": {},
                "emotions": {},
                "overall_sentiment": "neutral",
                "confidence": 0.0,
                "detailed_analysis": {}
            }
            
            # Primary model analysis (RoBERTa)
            if 'roberta' in self.pipelines:
                roberta_result = self._analyze_with_roberta(cleaned_text)
                results["sentiment_scores"]["roberta"] = roberta_result
            
            # Additional model analyses
            if self.use_multiple_models:
                for model_name, pipeline in self.pipelines.items():
                    if model_name != 'roberta':
                        try:
                            model_result = self._analyze_with_pipeline(cleaned_text, pipeline)
                            results["sentiment_scores"][model_name] = model_result
                        except Exception as e:
                            logger.warning(f"Error with {model_name}: {str(e)}")
            
            # TextBlob analysis
            textblob_result = self._analyze_with_textblob(cleaned_text)
            results["sentiment_scores"]["textblob"] = textblob_result
            
            # Emotion detection
            results["emotions"] = self._detect_emotions(cleaned_text)
            
            # Aggregate results
            overall = self._aggregate_sentiment_scores(results["sentiment_scores"])
            results["overall_sentiment"] = overall["sentiment"]
            results["confidence"] = overall["confidence"]
            
            # Detailed analysis
            results["detailed_analysis"] = self._generate_detailed_analysis(
                cleaned_text, results
            )
            
            return results
            
        except Exception as e:
            logger.error(f"Error analyzing sentiment: {str(e)}")
            return self._empty_result()
    
    def _preprocess_text(self, text: str) -> str:
        """
        Clean and preprocess text for analysis
        
        Args:
            text: Raw input text
            
        Returns:
            Cleaned text
        """
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s.,!?;:\-\'"]', '', text)
        
        # Ensure text is not too long (model limits)
        max_length = self.config.get('max_text_length', 512)
        if len(text) > max_length:
            text = text[:max_length]
        
        return text
    
    def _analyze_with_roberta(self, text: str) -> Dict[str, Any]:
        """
        Analyze sentiment using RoBERTa model
        
        Args:
            text: Input text
            
        Returns:
            Sentiment analysis result
        """
        try:
            pipeline = self.pipelines['roberta']
            result = pipeline(text)[0]
            
            return {
                "label": result['label'],
                "score": result['score'],
                "model": "roberta"
            }
            
        except Exception as e:
            logger.warning(f"RoBERTa analysis failed: {str(e)}")
            return {"label": "NEUTRAL", "score": 0.0, "model": "roberta", "error": str(e)}
    
    def _analyze_with_pipeline(self, text: str, pipeline) -> Dict[str, Any]:
        """
        Analyze sentiment using a generic pipeline
        
        Args:
            text: Input text
            pipeline: Sentiment analysis pipeline
            
        Returns:
            Sentiment analysis result
        """
        try:
            result = pipeline(text)[0]
            
            return {
                "label": result['label'],
                "score": result['score'],
                "model": "transformer"
            }
            
        except Exception as e:
            return {"label": "NEUTRAL", "score": 0.0, "model": "transformer", "error": str(e)}
    
    def _analyze_with_textblob(self, text: str) -> Dict[str, Any]:
        """
        Analyze sentiment using TextBlob
        
        Args:
            text: Input text
            
        Returns:
            TextBlob sentiment result
        """
        try:
            blob = TextBlob(text)
            polarity = blob.sentiment.polarity
            subjectivity = blob.sentiment.subjectivity
            
            # Convert polarity to label
            if polarity > 0.1:
                label = "POSITIVE"
            elif polarity < -0.1:
                label = "NEGATIVE"
            else:
                label = "NEUTRAL"
            
            return {
                "label": label,
                "polarity": polarity,
                "subjectivity": subjectivity,
                "score": abs(polarity),
                "model": "textblob"
            }
            
        except Exception as e:
            logger.warning(f"TextBlob analysis failed: {str(e)}")
            return {
                "label": "NEUTRAL",
                "polarity": 0.0,
                "subjectivity": 0.0,
                "score": 0.0,
                "model": "textblob"
            }
    
    def _detect_emotions(self, text: str) -> Dict[str, float]:
        """
        Detect specific emotions in text
        
        Args:
            text: Input text
            
        Returns:
            Dictionary of emotion scores
        """
        emotions = {
            "joy": 0.0,
            "anger": 0.0,
            "fear": 0.0,
            "sadness": 0.0,
            "surprise": 0.0,
            "disgust": 0.0
        }
        
        try:
            # Simple keyword-based emotion detection
            emotion_keywords = {
                "joy": ["happy", "joy", "excited", "pleased", "delighted", "cheerful"],
                "anger": ["angry", "mad", "furious", "annoyed", "irritated", "rage"],
                "fear": ["scared", "afraid", "worried", "anxious", "nervous", "terrified"],
                "sadness": ["sad", "unhappy", "depressed", "disappointed", "melancholy"],
                "surprise": ["surprised", "amazed", "astonished", "shocked", "wow"],
                "disgust": ["disgusted", "revolted", "repulsed", "awful", "terrible"]
            }
            
            text_lower = text.lower()
            
            for emotion, keywords in emotion_keywords.items():
                score = sum(1 for keyword in keywords if keyword in text_lower)
                emotions[emotion] = min(score / len(keywords), 1.0)
            
            return emotions
            
        except Exception as e:
            logger.warning(f"Emotion detection failed: {str(e)}")
            return emotions
    
    def _aggregate_sentiment_scores(self, sentiment_scores: Dict[str, Dict]) -> Dict[str, Any]:
        """
        Aggregate sentiment scores from multiple models
        
        Args:
            sentiment_scores: Dictionary of model results
            
        Returns:
            Aggregated sentiment result
        """
        try:
            positive_scores = []
            negative_scores = []
            neutral_scores = []
            
            for model_name, result in sentiment_scores.items():
                if "error" in result:
                    continue
                
                label = result.get("label", "").upper()
                score = result.get("score", 0.0)
                
                if "POSITIVE" in label:
                    positive_scores.append(score)
                elif "NEGATIVE" in label:
                    negative_scores.append(score)
                else:
                    neutral_scores.append(score)
            
            # Calculate averages
            avg_positive = np.mean(positive_scores) if positive_scores else 0.0
            avg_negative = np.mean(negative_scores) if negative_scores else 0.0
            avg_neutral = np.mean(neutral_scores) if neutral_scores else 0.0
            
            # Determine overall sentiment
            max_score = max(avg_positive, avg_negative, avg_neutral)
            
            if max_score == avg_positive and avg_positive > 0.3:
                overall_sentiment = "positive"
                confidence = avg_positive
            elif max_score == avg_negative and avg_negative > 0.3:
                overall_sentiment = "negative"
                confidence = avg_negative
            else:
                overall_sentiment = "neutral"
                confidence = max(avg_neutral, 0.5)
            
            return {
                "sentiment": overall_sentiment,
                "confidence": float(confidence),
                "scores": {
                    "positive": float(avg_positive),
                    "negative": float(avg_negative),
                    "neutral": float(avg_neutral)
                }
            }
            
        except Exception as e:
            logger.error(f"Error aggregating sentiment scores: {str(e)}")
            return {"sentiment": "neutral", "confidence": 0.0, "scores": {}}
    
    def _generate_detailed_analysis(self, text: str, results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate detailed analysis of the sentiment
        
        Args:
            text: Input text
            results: Analysis results
            
        Returns:
            Detailed analysis dictionary
        """
        analysis = {
            "text_length": len(text),
            "word_count": len(text.split()),
            "dominant_emotion": max(results["emotions"], key=results["emotions"].get),
            "sentiment_strength": "weak",
            "key_indicators": []
        }
        
        # Determine sentiment strength
        confidence = results.get("confidence", 0.0)
        if confidence > 0.8:
            analysis["sentiment_strength"] = "very strong"
        elif confidence > 0.6:
            analysis["sentiment_strength"] = "strong"
        elif confidence > 0.4:
            analysis["sentiment_strength"] = "moderate"
        else:
            analysis["sentiment_strength"] = "weak"
        
        # Find key sentiment indicators
        positive_words = ["good", "great", "excellent", "amazing", "wonderful", "fantastic"]
        negative_words = ["bad", "terrible", "awful", "horrible", "disappointing", "poor"]
        
        text_lower = text.lower()
        for word in positive_words:
            if word in text_lower:
                analysis["key_indicators"].append(f"positive: {word}")
        
        for word in negative_words:
            if word in text_lower:
                analysis["key_indicators"].append(f"negative: {word}")
        
        return analysis
    
    def _empty_result(self) -> Dict[str, Any]:
        """
        Return empty result structure
        
        Returns:
            Empty analysis result
        """
        return {
            "original_text": "",
            "cleaned_text": "",
            "sentiment_scores": {},
            "emotions": {},
            "overall_sentiment": "neutral",
            "confidence": 0.0,
            "detailed_analysis": {}
        }
    
    def analyze_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        Analyze sentiment for multiple texts
        
        Args:
            texts: List of text strings
            
        Returns:
            List of analysis results
        """
        results = []
        
        for text in texts:
            result = self.analyze(text)
            results.append(result)
        
        return results
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about loaded sentiment models
        
        Returns:
            Dictionary with model information
        """
        return {
            "device": str(self.device),
            "primary_model": self.model_name,
            "loaded_models": list(self.pipelines.keys()),
            "use_multiple_models": self.use_multiple_models,
            "config": self.config
        }
