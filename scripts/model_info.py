#!/usr/bin/env python3
"""
Model information and parameter counting script
"""

import sys
import torch
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lip_reader_sentiment.models.lip_reading_model import LipReadingCNN_LSTM
from lip_reader_sentiment.models.large_lip_reading_model import LargeLipReadingModel
from lip_reader_sentiment.utils.config_utils import get_default_config


def count_parameters(model):
    """Count model parameters"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return total_params, trainable_params


def format_number(num):
    """Format large numbers with K/M/B suffixes"""
    if num >= 1e9:
        return f"{num/1e9:.2f}B"
    elif num >= 1e6:
        return f"{num/1e6:.2f}M"
    elif num >= 1e3:
        return f"{num/1e3:.2f}K"
    else:
        return str(num)


def analyze_model_size(model, model_name):
    """Analyze and display model size information"""
    total_params, trainable_params = count_parameters(model)
    
    # Calculate memory usage (4 bytes per float32 parameter)
    memory_mb = total_params * 4 / (1024 * 1024)
    
    print(f"\n📊 {model_name} Analysis:")
    print("-" * 50)
    print(f"Total Parameters:     {total_params:,} ({format_number(total_params)})")
    print(f"Trainable Parameters: {trainable_params:,} ({format_number(trainable_params)})")
    print(f"Memory Usage (FP32):  {memory_mb:.1f} MB")
    print(f"Memory Usage (FP16):  {memory_mb/2:.1f} MB")
    
    # Estimated FLOPS for inference (rough approximation)
    estimated_flops = total_params * 2  # Rough estimate: 2 ops per parameter
    print(f"Estimated FLOPs:      {format_number(estimated_flops)}")
    
    return total_params, trainable_params, memory_mb


def main():
    """Compare different model architectures"""
    print("🤖 Lip Reading Model Architecture Comparison")
    print("=" * 60)
    
    # Standard CNN-LSTM model
    print("\n1️⃣ Standard CNN-LSTM Model")
    standard_model = LipReadingCNN_LSTM(
        sequence_length=16,
        input_channels=1,
        cnn_features=512,
        lstm_hidden=256,
        lstm_layers=2,
        vocab_size=1000,
        max_length=50
    )
    
    std_params, std_trainable, std_memory = analyze_model_size(
        standard_model, "Standard CNN-LSTM"
    )
    
    # Large CNN-LSTM model
    print("\n2️⃣ Large CNN-LSTM Model (5M+ Parameters)")
    large_model = LargeLipReadingModel(
        sequence_length=16,
        input_channels=1,
        vocab_size=1000,
        max_length=50,
        dropout=0.3
    )
    
    large_params, large_trainable, large_memory = analyze_model_size(
        large_model, "Large CNN-LSTM"
    )
    
    # Comparison
    print("\n📈 Model Comparison:")
    print("-" * 50)
    print(f"Parameter Ratio:  {large_params / std_params:.1f}x larger")
    print(f"Memory Ratio:     {large_memory / std_memory:.1f}x more memory")
    
    # Model complexity breakdown
    print("\n🔍 Large Model Architecture Breakdown:")
    print("-" * 50)
    
    # Analyze each component
    components = [
        ("CNN Backbone", large_model.cnn_backbone),
        ("LSTM Layers", large_model.lstm),
        ("Multi-Head Attention", large_model.multi_head_attention),
        ("Feed Forward", large_model.feed_forward),
        ("Decoder", large_model.decoder),
    ]
    
    total_component_params = 0
    for name, component in components:
        if component is not None:
            comp_params = sum(p.numel() for p in component.parameters())
            total_component_params += comp_params
            percentage = (comp_params / large_params) * 100
            print(f"{name:<20}: {format_number(comp_params):>8} ({percentage:5.1f}%)")
    
    # Training recommendations
    print("\n💡 Training Recommendations:")
    print("-" * 50)
    print("Large Model (5M+ params):")
    print("  • Batch Size: 4-8 (depending on GPU memory)")
    print("  • Learning Rate: 1e-4 to 5e-4")
    print("  • Gradient Clipping: 1.0")
    print("  • Mixed Precision: Recommended")
    print("  • GPU Memory: 6GB+ recommended")
    print("  • Training Time: ~2-5x longer than standard model")
    
    print("\nStandard Model:")
    print("  • Batch Size: 16-32")
    print("  • Learning Rate: 1e-3 to 5e-3")
    print("  • GPU Memory: 2GB+ sufficient")
    print("  • Training Time: Baseline")
    
    # Performance expectations
    print("\n🎯 Expected Performance:")
    print("-" * 50)
    print("Large Model:")
    print("  • Higher accuracy on complex lip reading tasks")
    print("  • Better generalization to diverse speakers")
    print("  • More robust to lighting/angle variations")
    print("  • Requires more training data")
    
    print("\nStandard Model:")
    print("  • Good baseline performance")
    print("  • Faster training and inference")
    print("  • Suitable for real-time applications")
    print("  • Works with limited training data")
    
    print(f"\n✅ Large model has {format_number(large_params)} parameters (target: 5M+)")
    if large_params >= 5_000_000:
        print("🎉 Target of 5M+ parameters achieved!")
    else:
        print(f"⚠️  Need {format_number(5_000_000 - large_params)} more parameters")


if __name__ == "__main__":
    main()
