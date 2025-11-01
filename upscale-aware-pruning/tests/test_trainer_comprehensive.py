#!/usr/bin/env python3
"""Comprehensive tests for trainer.py to achieve ≥95% coverage.

This test file targets ALL uncovered lines in trainer.py:
- Lines 153-185: _extract_consumer_connections
- Lines 196-202: _collect_gamma_values
- Lines 219-263: _compute_combined_loss
- Lines 285-294: _training_step
- Lines 303-311: _update_temperature
- Lines 319-338: _evaluate_accuracy
- Lines 355-431: train (main training loop)
- Lines 439-461: _validate
- Lines 469-507: apply_pruning
- Lines 521-545: fine_tune
- Lines 554-572: save_checkpoint
- Lines 580-599: load_checkpoint
"""

import pytest
import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import DataLoader, TensorDataset
import tempfile
from pathlib import Path
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.upscale_aware.trainer import UPSCALEAwareTrainer
from src.upscale_aware.scalable_layers import replace_layers_with_scalable


@pytest.fixture
def small_model(device):
    """Create a small model for testing."""
    model = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(32, 10)
    ).to(device)
    return model


@pytest.fixture
def train_val_loaders(device):
    """Create train and validation dataloaders."""
    # Training data
    X_train = torch.randn(40, 3, 32, 32)
    y_train = torch.randint(0, 10, (40,))
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)

    # Validation data
    X_val = torch.randn(20, 3, 32, 32)
    y_val = torch.randint(0, 10, (20,))
    val_dataset = TensorDataset(X_val, y_val)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

    return train_loader, val_loader


class TestTrainerInitialization:
    """Test trainer initialization and setup."""

    def test_init_with_all_parameters(self, small_model, train_val_loaders, device):
        """Test initialization with all config parameters."""
        train_loader, val_loader = train_val_loaders

        # Replace with scalable layers
        scalable_model = replace_layers_with_scalable(small_model)

        config = {
            'learning_rate': 0.01,
            'lambda_proxy': 0.1,
            'lambda_saliency': 0.05,
            'temperature': 1.0,
            'pruning_ratio': 0.5,
            'num_epochs': 2,
            'fine_tune_epochs': 1,
            'device': device,
            'temperature_annealing': True,
            'temperature_min': 0.1,
            'temperature_max': 2.0,
            'log_metrics': True,
            'validate_every': 1
        }

        trainer = UPSCALEAwareTrainer(
            model=scalable_model,
            train_loader=train_loader,
            config=config,
            val_loader=val_loader
        )

        # Verify initialization
        assert trainer.model is not None
        assert trainer.train_loader is not None
        assert trainer.val_loader is not None
        assert trainer.optimizer is not None
        assert trainer.current_temperature == config['temperature']

    def test_extract_consumer_connections(self, small_model, train_val_loaders, device):
        """Test _extract_consumer_connections method (lines 153-185)."""
        train_loader, val_loader = train_val_loaders
        scalable_model = replace_layers_with_scalable(small_model)

        config = {
            'learning_rate': 0.01,
            'lambda_proxy': 0.1,
            'temperature': 1.0,
            'pruning_ratio': 0.5,
            'num_epochs': 1,
            'device': device
        }

        trainer = UPSCALEAwareTrainer(
            model=scalable_model,
            train_loader=train_loader,
            config=config
        )

        # Call the private method
        trainer._extract_consumer_connections()

        # Verify connections were created
        assert hasattr(trainer, 'layer_connections')
        assert len(trainer.layer_connections) > 0

        # Verify each scalable layer has connections
        for name, module in trainer.model.named_modules():
            if hasattr(module, 'gamma_raw'):
                assert name in trainer.layer_connections
                connections = trainer.layer_connections[name]
                assert connections.shape[1] == module.gamma_raw.shape[0]

    def test_collect_gamma_values(self, small_model, train_val_loaders, device):
        """Test _collect_gamma_values method (lines 196-202)."""
        train_loader, val_loader = train_val_loaders
        scalable_model = replace_layers_with_scalable(small_model)

        config = {'learning_rate': 0.01, 'device': device, 'num_epochs': 1}

        trainer = UPSCALEAwareTrainer(
            model=scalable_model,
            train_loader=train_loader,
            config=config
        )

        gamma_dict = trainer._collect_gamma_values()

        # Verify gamma values collected
        assert isinstance(gamma_dict, dict)
        assert len(gamma_dict) > 0

        # Verify each entry is a tensor
        for name, gamma in gamma_dict.items():
            assert isinstance(gamma, torch.Tensor)
            assert gamma.ndim == 1  # Should be 1D


class TestTrainingLoop:
    """Test training loop components."""

    def test_compute_combined_loss(self, small_model, train_val_loaders, device):
        """Test _compute_combined_loss method (lines 219-263)."""
        train_loader, val_loader = train_val_loaders
        scalable_model = replace_layers_with_scalable(small_model)

        config = {
            'learning_rate': 0.01,
            'lambda_proxy': 0.5,
            'lambda_saliency': 0.2,
            'temperature': 1.0,
            'device': device,
            'num_epochs': 1
        }

        trainer = UPSCALEAwareTrainer(
            model=scalable_model,
            train_loader=train_loader,
            config=config
        )

        # Get a batch
        images, targets = next(iter(train_loader))
        images, targets = images.to(device), targets.to(device)

        # Compute combined loss
        total_loss, loss_dict = trainer._compute_combined_loss(images, targets)

        # Verify loss components
        assert isinstance(total_loss, torch.Tensor)
        assert total_loss.item() > 0
        assert 'task_loss' in loss_dict
        assert 'proxy_loss' in loss_dict
        assert 'saliency_loss' in loss_dict

    def test_training_step(self, small_model, train_val_loaders, device):
        """Test _training_step method (lines 285-294)."""
        train_loader, val_loader = train_val_loaders
        scalable_model = replace_layers_with_scalable(small_model)

        config = {
            'learning_rate': 0.01,
            'lambda_proxy': 0.1,
            'device': device,
            'num_epochs': 1
        }

        trainer = UPSCALEAwareTrainer(
            model=scalable_model,
            train_loader=train_loader,
            config=config
        )

        # Get a batch
        images, targets = next(iter(train_loader))
        images, targets = images.to(device), targets.to(device)

        # Perform training step
        loss_value, loss_dict = trainer._training_step(images, targets)

        # Verify step executed
        assert isinstance(loss_value, float)
        assert loss_value > 0
        assert isinstance(loss_dict, dict)

    def test_update_temperature(self, small_model, train_val_loaders, device):
        """Test _update_temperature method (lines 303-311)."""
        train_loader, val_loader = train_val_loaders
        scalable_model = replace_layers_with_scalable(small_model)

        config = {
            'learning_rate': 0.01,
            'temperature': 2.0,
            'temperature_annealing': True,
            'temperature_min': 0.5,
            'temperature_max': 2.0,
            'device': device,
            'num_epochs': 10
        }

        trainer = UPSCALEAwareTrainer(
            model=scalable_model,
            train_loader=train_loader,
            config=config
        )

        initial_temp = trainer.current_temperature

        # Update temperature at different epochs
        trainer._update_temperature(epoch=0, total_epochs=10)
        assert trainer.current_temperature <= initial_temp

        trainer._update_temperature(epoch=5, total_epochs=10)
        mid_temp = trainer.current_temperature

        trainer._update_temperature(epoch=9, total_epochs=10)
        final_temp = trainer.current_temperature

        # Temperature should decrease (annealing)
        assert final_temp <= mid_temp <= initial_temp

    def test_evaluate_accuracy(self, small_model, train_val_loaders, device):
        """Test _evaluate_accuracy method (lines 319-338)."""
        train_loader, val_loader = train_val_loaders
        scalable_model = replace_layers_with_scalable(small_model)

        config = {
            'learning_rate': 0.01,
            'device': device,
            'num_epochs': 1
        }

        trainer = UPSCALEAwareTrainer(
            model=scalable_model,
            train_loader=train_loader,
            config=config
        )

        # Evaluate accuracy
        accuracy = trainer._evaluate_accuracy()

        # Verify accuracy is reasonable
        assert isinstance(accuracy, float)
        assert 0.0 <= accuracy <= 1.0


class TestFullTrainingPipeline:
    """Test complete training pipeline."""

    def test_train_full_pipeline(self, small_model, train_val_loaders, device):
        """Test full train method (lines 355-431)."""
        train_loader, val_loader = train_val_loaders
        scalable_model = replace_layers_with_scalable(small_model)

        config = {
            'learning_rate': 0.01,
            'lambda_proxy': 0.1,
            'temperature': 1.0,
            'temperature_annealing': True,
            'device': device,
            'num_epochs': 2,
            'validate_every': 1,
            'log_metrics': True
        }

        trainer = UPSCALEAwareTrainer(
            model=scalable_model,
            train_loader=train_loader,
            config=config,
            val_loader=val_loader
        )

        # Run training
        metrics = trainer.train()

        # Verify metrics returned
        assert isinstance(metrics, dict)
        assert 'train_loss' in metrics or 'final_train_loss' in metrics

    def test_validate(self, small_model, train_val_loaders, device):
        """Test _validate method (lines 439-461)."""
        train_loader, val_loader = train_val_loaders
        scalable_model = replace_layers_with_scalable(small_model)

        config = {
            'learning_rate': 0.01,
            'device': device,
            'num_epochs': 1
        }

        trainer = UPSCALEAwareTrainer(
            model=scalable_model,
            train_loader=train_loader,
            config=config,
            val_loader=val_loader
        )

        # Run validation
        val_loss, val_accuracy = trainer._validate()

        # Verify validation metrics
        assert isinstance(val_loss, float)
        assert isinstance(val_accuracy, float)
        assert val_loss >= 0
        assert 0.0 <= val_accuracy <= 1.0


class TestPruningAndFineTuning:
    """Test pruning and fine-tuning."""

    def test_apply_pruning(self, small_model, train_val_loaders, device):
        """Test apply_pruning method (lines 469-507)."""
        train_loader, val_loader = train_val_loaders
        scalable_model = replace_layers_with_scalable(small_model)

        config = {
            'learning_rate': 0.01,
            'pruning_ratio': 0.5,
            'device': device,
            'num_epochs': 1
        }

        trainer = UPSCALEAwareTrainer(
            model=scalable_model,
            train_loader=train_loader,
            config=config
        )

        # Apply pruning
        masks = trainer.apply_pruning()

        # Verify masks created
        assert isinstance(masks, dict)
        assert len(masks) > 0

        # Verify masks are binary tensors
        for name, mask in masks.items():
            assert isinstance(mask, torch.Tensor)
            assert mask.dtype == torch.bool or mask.dtype == torch.uint8

    def test_fine_tune(self, small_model, train_val_loaders, device):
        """Test fine_tune method (lines 521-545)."""
        train_loader, val_loader = train_val_loaders
        scalable_model = replace_layers_with_scalable(small_model)

        config = {
            'learning_rate': 0.01,
            'fine_tune_epochs': 2,
            'pruning_ratio': 0.5,
            'device': device,
            'num_epochs': 1
        }

        trainer = UPSCALEAwareTrainer(
            model=scalable_model,
            train_loader=train_loader,
            config=config
        )

        # Apply pruning first
        masks = trainer.apply_pruning()

        # Fine-tune
        metrics = trainer.fine_tune(masks)

        # Verify fine-tuning executed
        assert isinstance(metrics, dict)


class TestCheckpointing:
    """Test checkpoint saving and loading."""

    def test_save_checkpoint(self, small_model, train_val_loaders, device):
        """Test save_checkpoint method (lines 554-572)."""
        train_loader, val_loader = train_val_loaders
        scalable_model = replace_layers_with_scalable(small_model)

        config = {
            'learning_rate': 0.01,
            'device': device,
            'num_epochs': 1
        }

        trainer = UPSCALEAwareTrainer(
            model=scalable_model,
            train_loader=train_loader,
            config=config
        )

        # Save checkpoint
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "checkpoint.pt"
            trainer.save_checkpoint(str(checkpoint_path))

            # Verify file created
            assert checkpoint_path.exists()

            # Verify can load
            checkpoint = torch.load(checkpoint_path)
            assert 'model_state_dict' in checkpoint
            assert 'optimizer_state_dict' in checkpoint

    def test_load_checkpoint(self, small_model, train_val_loaders, device):
        """Test load_checkpoint method (lines 580-599)."""
        train_loader, val_loader = train_val_loaders
        scalable_model = replace_layers_with_scalable(small_model)

        config = {
            'learning_rate': 0.01,
            'device': device,
            'num_epochs': 1
        }

        trainer = UPSCALEAwareTrainer(
            model=scalable_model,
            train_loader=train_loader,
            config=config
        )

        # Save then load
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "checkpoint.pt"
            trainer.save_checkpoint(str(checkpoint_path))

            # Load checkpoint
            trainer.load_checkpoint(str(checkpoint_path))

            # Verify loaded successfully (no exceptions)
            assert True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])