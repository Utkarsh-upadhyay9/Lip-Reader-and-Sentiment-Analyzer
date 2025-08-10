#!/usr/bin/env python3
"""
Training script for the lip reading model
"""

import sys
import argparse
import logging
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lip_reader_sentiment.models.lip_reading_model import LipReadingCNN_LSTM
from lip_reader_sentiment.utils.config_utils import load_config_with_defaults
from lip_reader_sentiment.utils.logger import setup_logging, get_logger
from lip_reader_sentiment.data import LipReadingDataset, collate_fn  # new import

logger = get_logger(__name__)


class LipReadingTrainer:
    """Trainer for lip reading model"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize model
        self.model = self._create_model()
        self.model.to(self.device)
        
        # Initialize optimizer and loss
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training'].get('weight_decay', 1e-4)
        )
        
        # Ignore padding token in loss calculation
        self.criterion = nn.CrossEntropyLoss(ignore_index=0)  # Assuming 0 is PAD token
        
        # Training metrics
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        
        logger.info(f"Trainer initialized on device: {self.device}")
    
    def _create_model(self):
        """Create the lip reading model"""
        model_config = self.config['lip_reader']
        
        model = LipReadingCNN_LSTM(
            sequence_length=model_config['sequence_length'],
            input_channels=model_config['input_channels'],
            cnn_features=model_config['cnn_features'],
            lstm_hidden=model_config['lstm_hidden'],
            lstm_layers=model_config['lstm_layers'],
            vocab_size=model_config['vocab_size'],
            max_length=model_config['max_text_length'],
            dropout=model_config['dropout']
        )
        
        return model
    
    def train_epoch(self, dataloader):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        pbar = tqdm(dataloader, desc="Training")
        
        for batch_idx, (sequences, targets) in enumerate(pbar):
            sequences = sequences.to(self.device)
            targets = targets.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(sequences)
            
            # Calculate loss
            loss = self.criterion(outputs.view(-1, outputs.size(-1)), targets.view(-1))
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({'Loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / num_batches
        self.train_losses.append(avg_loss)
        
        return avg_loss
    
    def validate(self, dataloader):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            pbar = tqdm(dataloader, desc="Validation")
            
            for sequences, targets in pbar:
                sequences = sequences.to(self.device)
                targets = targets.to(self.device)
                
                outputs = self.model(sequences)
                loss = self.criterion(outputs.view(-1, outputs.size(-1)), targets.view(-1))
                
                total_loss += loss.item()
                num_batches += 1
                
                pbar.set_postfix({'Val Loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / num_batches
        self.val_losses.append(avg_loss)
        
        return avg_loss
    
    def save_checkpoint(self, epoch, val_loss, filepath):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'config': self.config,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }
        
        torch.save(checkpoint, filepath)
        logger.info(f"Checkpoint saved: {filepath}")
    
    def train(self, train_dataloader, val_dataloader, epochs):
        """Main training loop"""
        logger.info(f"Starting training for {epochs} epochs")
        
        patience = self.config['training'].get('patience', 10)
        patience_counter = 0
        
        for epoch in range(epochs):
            logger.info(f"Epoch {epoch + 1}/{epochs}")
            
            # Train
            train_loss = self.train_epoch(train_dataloader)
            
            # Validate
            val_loss = self.validate(val_dataloader)
            
            logger.info(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(
                    epoch, 
                    val_loss, 
                    Path(self.config['paths']['checkpoints_dir']) / 'best_model.pth'
                )
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= patience:
                logger.info(f"Early stopping triggered after {patience} epochs without improvement")
                break
        
        logger.info("Training completed")


def create_dummy_dataloader(config, split='train'):
    """Create dummy dataloader for testing"""
    # This is a placeholder - replace with actual data loading
    batch_size = config['training']['batch_size']
    seq_len = config['lip_reader']['sequence_length']
    vocab_size = config['lip_reader']['vocab_size']
    max_text_len = config['lip_reader']['max_text_length']
    
    class DummyDataset:
        def __init__(self, size=100):
            self.size = size
        
        def __len__(self):
            return self.size
        
        def __getitem__(self, idx):
            # Dummy video sequence: (seq_len, channels, height, width)
            sequence = torch.randn(seq_len, 1, 64, 128)
            
            # Dummy target text: (max_text_len,)
            target = torch.randint(1, vocab_size, (max_text_len,))
            
            return sequence, target
    
    dataset = DummyDataset(size=200 if split == 'train' else 50)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=(split == 'train'))
    
    return dataloader


def create_real_dataloaders(config, manifest_train: Path, manifest_val: Path):
    """Create dataloaders from manifests if available."""
    batch_size = config['training']['batch_size']
    train_ds = LipReadingDataset(manifest_train, config)
    val_ds = LipReadingDataset(manifest_val, config)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=2, pin_memory=True)
    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser(description="Train lip reading model")
    parser.add_argument('--config', type=str, help='Path to config file')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--data-dir', type=str, help='Path to training data')
    parser.add_argument('--checkpoint', type=str, help='Path to checkpoint to resume from')
    parser.add_argument('--train-manifest', type=str, help='Path to train manifest (JSONL)')
    parser.add_argument('--val-manifest', type=str, help='Path to validation manifest (JSONL)')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(level="INFO")
    
    # Load configuration
    config = load_config_with_defaults(args.config)
    
    if args.epochs:
        config['training']['epochs'] = args.epochs
    
    # Create directories
    Path(config['paths']['checkpoints_dir']).mkdir(parents=True, exist_ok=True)
    Path(config['paths']['logs_dir']).mkdir(parents=True, exist_ok=True)
    
    # Decide dataloaders
    if args.train_manifest and args.val_manifest and Path(args.train_manifest).exists() and Path(args.val_manifest).exists():
        logger.info("Using real dataset manifests")
        train_dataloader, val_dataloader = create_real_dataloaders(config, Path(args.train_manifest), Path(args.val_manifest))
    else:
        logger.info("Manifests not provided/found; using dummy dataset")
        train_dataloader = create_dummy_dataloader(config, 'train')
        val_dataloader = create_dummy_dataloader(config, 'val')
    
    # Initialize trainer
    trainer = LipReadingTrainer(config)
    
    # Load checkpoint if provided
    if args.checkpoint and Path(args.checkpoint).exists():
        logger.info(f"Loading checkpoint: {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location=trainer.device)
        trainer.model.load_state_dict(checkpoint['model_state_dict'])
        trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        logger.info("Checkpoint loaded successfully")
    
    # Start training
    trainer.train(train_dataloader, val_dataloader, config['training']['epochs'])


if __name__ == "__main__":
    main()
