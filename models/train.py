"""
Model Training Pipeline
=========================
Unified training loop cho các perception models (PyTorch).
Hỗ trợ: Semantic Segmentation, Lane Detection (LaneNet), Traffic Light CNN.
"""

# TODO Phase 3: Implement full training pipeline
# - DataLoader cho CARLA dataset
# - Training loop với mixed precision
# - Validation và early stopping
# - TensorBoard logging
# - Checkpoint saving/loading

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm


def train_one_epoch(model, dataloader, criterion, optimizer, device, scaler=None):
    """Train 1 epoch."""
    model.train()
    total_loss = 0.0

    for batch_idx, (images, targets) in enumerate(tqdm(dataloader, desc="Training")):
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        if scaler is not None:
            # Mixed precision training
            with torch.cuda.amp.autocast():
                outputs = model(images)
                if isinstance(outputs, dict):
                    outputs = outputs['out']
                loss = criterion(outputs, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            if isinstance(outputs, dict):
                outputs = outputs['out']
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def validate(model, dataloader, criterion, device):
    """Validate model."""
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for images, targets in tqdm(dataloader, desc="Validating"):
            images = images.to(device)
            targets = targets.to(device)

            outputs = model(images)
            if isinstance(outputs, dict):
                outputs = outputs['out']
            loss = criterion(outputs, targets)
            total_loss += loss.item()

    return total_loss / len(dataloader)
