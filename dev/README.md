# Lip Reader and Sentiment Analyzer Development

This directory contains development tools and scripts for the Lip Reader and Sentiment Analyzer project.

## Scripts

### Data Preparation
- `prepare_dataset.py` - Prepare training data from video files
- `augment_data.py` - Apply data augmentation techniques
- `split_dataset.py` - Split data into train/validation/test sets

### Training
- `train_lip_reader.py` - Train the lip reading model
- `train_sentiment.py` - Fine-tune sentiment analysis models
- `evaluate_model.py` - Evaluate model performance

### Testing
- `test_accuracy.py` - Test model accuracy on test set
- `benchmark.py` - Benchmark processing speed
- `compare_models.py` - Compare different model architectures

### Utilities
- `download_models.py` - Download pre-trained models
- `convert_models.py` - Convert between model formats
- `visualize_results.py` - Visualize training progress and results

## Usage

Run any script with Python:
```bash
python dev/train_lip_reader.py --config config.yaml
```

## Configuration

All scripts use the main `config.yaml` file in the project root. You can override specific parameters using command-line arguments.
