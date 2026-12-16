# 👄 Lip Reader and Sentiment Analyzer

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B-red)](https://pytorch.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.9%2B-orange)](https://tensorflow.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.78%2B-green)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.10%2B-red)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue)](https://docker.com/)

**Author:** Utkarsh Upadhyay (utkars95@gmail.com)  
**GitHub:** [Utkarsh-upadhyay9](https://github.com/Utkarsh-upadhyay9)

## 🎯 Project Overview

A comprehensive AI-powered system that combines **lip reading technology** with **sentiment analysis** to extract meaningful insights from video content. This project leverages deep learning models to read lips from video and analyze the emotional sentiment of the interpreted text.

## Trained model: GRID sentences from silent video

**Live demo:** https://utkarsh-upadhyay9.github.io/Lip-Reader-and-Sentiment-Analyzer/

`training/` holds the model that actually runs: a 4.2M-parameter spatiotemporal CNN and Transformer trained with CTC on the
GRID corpus, tested on four speakers it never saw (s1, s2, s20, s22). `demo/` runs it in the browser with ONNX Runtime Web
and MediaPipe, on test clips or your webcam.

```bash
python training/prep_grid.py --src <grid download> --out <data>          # pack mouth crops into frames.npy
python training/train_grid.py --data <data> --out runs/grid --epochs 20   # Apple GPU (MPS) or CPU
python training/evaluate_grid.py --data <data> --ckpt runs/grid/best.pt --out demo/model/metrics.json
python training/export_onnx.py --ckpt runs/grid/best.pt --out demo/model/lipreader.onnx
python -m http.server 8000 --directory demo                                # open http://localhost:8000
```

Data: GRID audiovisual corpus (Cooke, Barker, Cunningham & Shao, 2006, CC BY 4.0), mouth crops from
`luomingshuang/grid_lip_160_80` on Hugging Face. The older modules under `src/` have no trained weights and return no
text until one is loaded.

## 🌟 Features

- **🎬 Lip Reading**: Advanced CNN-LSTM and Transformer-based models for visual speech recognition
- **� Sentiment Analysis**: Multi-model approach using RoBERTa and TextBlob for comprehensive sentiment detection
- **🌐 Web Interface**: Interactive Streamlit dashboard for easy video processing
- **🚀 API Server**: FastAPI-based REST API for programmatic access
- **📱 CLI Tools**: Command-line interface for batch processing
- **🐳 Docker Support**: Containerized deployment for easy scaling
- **📊 Visualization**: Rich charts and metrics for result analysis
- **Video Processing**: FFmpeg for video manipulation

## Research Areas
- Lip reading techniques and datasets (GRID, LRW, LRS)
- Visual speech recognition
- Sentiment analysis from text
- Multi-modal emotion recognition
- Real-time video processing optimization

## Datasets and Training
- GRID Corpus for lip reading
- LRW (Lip Reading in the Wild) dataset
- Custom video data collection
- Sentiment analysis datasets (IMDB, Stanford Sentiment Treebank)

## Challenges to Address
- Lighting variations in videos
- Different speaking speeds and accents
- Partial lip occlusion
- Real-time processing performance
- Accuracy across diverse speakers

## Success Metrics
- Lip reading accuracy (word error rate)
- Sentiment classification accuracy
- Processing speed (frames per second)
- User experience and interface usability

## Getting Started
1. Research existing lip reading and sentiment analysis models
2. Set up development environment and obtain datasets
3. Implement basic face and lip detection
4. Develop initial lip reading model
5. Integrate sentiment analysis component
6. Create user interface for testing
