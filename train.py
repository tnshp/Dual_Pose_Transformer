import torch
import torch.nn as nn
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader, random_split
import pandas as pd
import numpy as np
from pathlib import Path
import argparse
import warnings
from typing import Optional, Tuple
import numpy as np
from tqdm import tqdm
import os 
import datetime

from Dataset.ReadData import split_data, load_data
from Dataset.MultiMiceDataset import MultiMiceDatasetLazy
from Model.DualPoseTransformer_pl import DualPoseTransformerLightning
warnings.filterwarnings('ignore', category=UserWarning)
import pandas as pd

def create_dataloaders(
    df: pd.DataFrame,
    config: dict,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train/validation/test dataloaders.
    """
    # Split data by mouse
    mice_dfs = split_data(df)
    full_dataset = MultiMiceDatasetLazy(
        mice_dfs=mice_dfs,
        sequence_length=config['sequence_length'],
        frame_interval=config['frame_interval'],
        pose_columns=[
            'ear_left_x', 'ear_right_x', 'hip_left_x', 'hip_right_x',
            'neck_x', 'nose_x', 'tail_base_x',
            'ear_left_y', 'ear_right_y', 'hip_left_y', 'hip_right_y',
            'neck_y', 'nose_y', 'tail_base_y'
        ],
        video_size=config['video_size'],
        normalize_mode=config['normalize_mode']
    )

    # Apply sampling technique to balance the dataset
    # sampling = config.get('sampling', 'smote')
    # if sampling == 'smote':
    #     full_dataset.apply_smote()
    # elif sampling == 'oversample':
    #     full_dataset.apply_simple_oversample()


    # Split dataset
    total_size = len(full_dataset)
    train_size = int(train_ratio * total_size)
    val_size = int(val_ratio * total_size)
    test_size = total_size - train_size - val_size


    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=config['pin_memory'],
        persistent_workers=True if config['num_workers'] > 0 else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=config['pin_memory'],
        persistent_workers=True if config['num_workers'] > 0 else False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=config['pin_memory'],
        persistent_workers=True if config['num_workers'] > 0 else False
    )

    # Add debugging checks to log data statistics and detect NaN values in the training data
    if df.isna().any().any():
        print("NaN detected in the dataset")    
    return train_loader, val_loader, test_loader, full_dataset.get_num_classes()

def train_model(config: dict, df: pd.DataFrame):
    """
    Main training function.
    """

    # Check required columns
    required_cols = ['video_frame', 'mouse_id', 'action'] + [
        'ear_left_x', 'ear_right_x', 'hip_left_x', 'hip_right_x',
        'neck_x', 'nose_x', 'tail_base_x',
        'ear_left_y', 'ear_right_y', 'hip_left_y', 'hip_right_y',
        'neck_y', 'nose_y', 'tail_base_y'
    ]

    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Check for both mice
    mice_present = df['mouse_id'].unique()
    if 1 not in mice_present or 2 not in mice_present:
        raise ValueError(f"Both mouse_id=1 and mouse_id=2 required, found: {mice_present}")


    # Create dataloaders
    train_loader, val_loader, test_loader, num_classes = create_dataloaders(df, config)

    # Update config with actual number of classes
    config['num_classes'] = num_classes

    # Initialize model
    model = DualPoseTransformerLightning(
        config
    )


    # Create a unique folder for each run based on date and time
    run_timestamp = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    run_checkpoint_dir = os.path.join(config['checkpoint_dir'], run_timestamp)
    os.makedirs(run_checkpoint_dir, exist_ok=True)

    # Setup callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=run_checkpoint_dir,
        filename='pose-transformer-{epoch:02d}-{val_acc:.3f}',
        monitor='val_acc',
        mode='max',
        save_top_k=3,
        save_last=True
    )

    early_stopping = EarlyStopping(
        monitor='val_acc',
        mode='max',
        patience=config['patience'],
        verbose=True
    )

    lr_monitor = LearningRateMonitor(logging_interval='step')

    # Setup logger
    logger = TensorBoardLogger(
        save_dir=config['log_dir'],
        name='pose_transformer',
        version=config.get('version', None)
    )

    # Save hyperparameters to the folder
    with open(os.path.join(run_checkpoint_dir, 'hyperparameters.json'), 'w') as f:
        import json
        json.dump(config, f, indent=4)

    # Initialize trainer
    trainer = pl.Trainer(
        max_epochs=config['max_epochs'],
        devices=1,
        accelerator= 'gpu' if torch.cuda.is_available() else 0,
        callbacks=[checkpoint_callback, early_stopping, lr_monitor],
        logger=logger,
        gradient_clip_val=config['gradient_clip_val'],
        accumulate_grad_batches=config['accumulate_grad_batches'],
        precision=config['precision'],
        log_every_n_steps=50,
        val_check_interval=config['val_check_interval'],
        enable_model_summary=True,
        enable_progress_bar=True
    )

    # Training
    trainer.fit(model, train_loader, val_loader)

    # Load best model for testing
    best_model_path = checkpoint_callback.best_model_path
    if best_model_path:
        model = DualPoseTransformerLightning.load_from_checkpoint(best_model_path)

    # Test
    test_results = trainer.test(model, test_loader)


    return model, test_results


if __name__ == "__main__":
  
    PATH  = '/mnt/d/ML/Kaggle/MABe/Dataset/MABe-mouse-behavior-detection'
    lab = 'CautiousGiraffe'
    df = load_data(PATH, lab)
    df_list = split_data(df)
   


    config = {
        # Data parameters
        'sequence_length': 32,
        'frame_interval': 2,
        'video_size': (600, 600),  # (width, height) - adjust to your video
        'normalize_mode': 'video',  # 'video', 'dataset', or 'none'
        'min_overlap_frames': 16,
        'sampling': 'oversample',  # 'smote', 'oversample', or 'none'

        # Model parameters
        'label_strategy': 'dual_output',
        'input_dim': 14,
        'd_model': 128,
        'n_heads': 8,
        'n_layers': 4,
        'd_ff': 1024,
        'max_seq_len': 64,
        'dropout': 0.1,
        'num_classes': 7,

        # Training parameters
        'batch_size': 128,
        'learning_rate': 1e-4,
        'warmup_steps': 500,
        'weight_decay': 1e-5,
        'label_smoothing': 0.1,
        'max_epochs': 10,
        'patience': 15,
        'gradient_clip_val': 0.7,
        'accumulate_grad_batches': 1,
        'precision': '32-true',
        'val_check_interval': 1.0,

        # System parameters
        'num_workers': 4,
        'pin_memory': False,
        'checkpoint_dir': './checkpoints',
        'log_dir': './logs',
    }

    train_loader, val_loader, test_loader, num_classes = create_dataloaders(df, config)
    batch = next(iter(train_loader))
    mouse_seqs, labels = batch[0], batch[1]
    for i, seq in enumerate(mouse_seqs):
        print(f"Mouse {i+1} sequence shape: {seq.shape}")
    print(f"Labels shape: {labels.shape}")
    # Create directories
    Path(config['checkpoint_dir']).mkdir(exist_ok=True)
    Path(config['log_dir']).mkdir(exist_ok=True)

    # Print configuration
    for key, value in config.items():
        print(f"{key}: {value}")

    #Train model
    try:
        model, results = train_model(config, df )
    except Exception as e:
        raise RuntimeError(f"Training failed: {e}")
