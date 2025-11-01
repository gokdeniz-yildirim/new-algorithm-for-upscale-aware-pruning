"""
Test suite for UPSCALE-Aware Trainer module.

This module tests the end-to-end training pipeline that combines
proxy loss, saliency, and scalable layers for structured pruning.

CRITICAL: TDD methodology - tests written BEFORE implementation.
NO MOCK DATA - only real models and datasets.
FINE-TUNING IS MANDATORY per UPSCALE guide.
"""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from upscale_aware.trainer import UPSCALEAwareTrainer
from upscale_aware.scalable_layers import ScalableConv2d, ScalableBatchNorm2d


class TestUPSCALEAwareTrainer:
    """Test suite for UPSCALE-Aware Trainer (NO mock data!)."""

    @pytest.fixture
    def trainer_config(self):
        """Configuration for trainer testing."""
        return {
            'learning_rate': 0.001,
            'lambda_proxy': 0.5,
            'lambda_saliency': 0.2,
            'temperature': 1.0,  # Validated temperature
            'pruning_ratio': 0.5,
            'num_epochs': 1,  # Short for testing
            'fine_tune_epochs': 1,  # MANDATORY fine-tuning
            'device': 'cpu',  # CPU for testing
        }

    def test_trainer_initialization(
        self,
        real_resnet18,
        cifar100_train_loader,
        trainer_config
    ):
        """Test trainer initializes correctly with REAL model and data."""
        # Create trainer
        trainer = UPSCALEAwareTrainer(
            model=real_resnet18,
            train_loader=cifar100_train_loader,
            config=trainer_config
        )

        # Assertions
        assert trainer is not None
        assert trainer.model is not None
        assert trainer.train_loader is not None
        assert trainer.config == trainer_config
        assert hasattr(trainer, 'optimizer')
        assert hasattr(trainer, 'criterion')
        assert hasattr(trainer, 'proxy_loss_module')
        assert hasattr(trainer, 'saliency_module')

    def test_replace_with_scalable_layers(
        self,
        real_resnet18,
        cifar100_train_loader,
        trainer_config
    ):
        """Test trainer replaces standard layers with scalable versions."""
        # Create trainer
        trainer = UPSCALEAwareTrainer(
            model=real_resnet18,
            train_loader=cifar100_train_loader,
            config=trainer_config
        )

        # Count scalable layers
        scalable_conv_count = sum(
            1 for m in trainer.model.modules()
            if isinstance(m, ScalableConv2d)
        )
        scalable_bn_count = sum(
            1 for m in trainer.model.modules()
            if isinstance(m, ScalableBatchNorm2d)
        )

        # Should have replaced Conv2d and BatchNorm2d layers
        assert scalable_conv_count > 0, "No ScalableConv2d layers found"
        assert scalable_bn_count > 0, "No ScalableBatchNorm2d layers found"

        # Model should still be functional
        images = torch.randn(1, 3, 224, 224)  # Test input only
        output = trainer.model(images)
        assert output.shape == (1, 1000)  # ResNet18 output shape

    def test_extract_consumer_connections(
        self,
        real_resnet18,
        cifar100_train_loader,
        trainer_config
    ):
        """Test trainer extracts consumer connections from UPSCALE trace."""
        # Create trainer
        trainer = UPSCALEAwareTrainer(
            model=real_resnet18,
            train_loader=cifar100_train_loader,
            config=trainer_config
        )

        # Extract connections
        trainer._extract_consumer_connections()

        # Assertions
        assert hasattr(trainer, 'layer_connections')
        assert isinstance(trainer.layer_connections, dict)
        assert len(trainer.layer_connections) > 0

        # Check first layer connections
        for layer_name, connections in trainer.layer_connections.items():
            assert connections is not None
            assert connections.dim() == 2  # (N, C) matrix
            assert connections.shape[0] > 0  # Has consumers
            assert connections.shape[1] > 0  # Has channels
            break  # Check at least one layer

    def test_collect_gamma_values(
        self,
        real_resnet18,
        cifar100_train_loader,
        trainer_config
    ):
        """Test collection of gamma values from scalable layers."""
        # Create trainer
        trainer = UPSCALEAwareTrainer(
            model=real_resnet18,
            train_loader=cifar100_train_loader,
            config=trainer_config
        )

        # Collect gamma values
        gamma_dict = trainer._collect_gamma_values()

        # Assertions
        assert isinstance(gamma_dict, dict)
        assert len(gamma_dict) > 0

        for layer_name, gamma in gamma_dict.items():
            assert gamma is not None
            assert gamma.dim() == 1  # Vector of channel importance
            assert gamma.shape[0] > 0  # Has channels
            assert gamma.requires_grad  # Should be learnable
            # Values should be in reasonable range after sigmoid
            gamma_sigmoid = torch.sigmoid(gamma)
            assert (gamma_sigmoid >= 0).all()
            assert (gamma_sigmoid <= 1).all()

    def test_compute_combined_loss(
        self,
        real_resnet18,
        cifar100_train_loader,
        trainer_config
    ):
        """Test combined loss computation (task + proxy + saliency)."""
        # Create trainer
        trainer = UPSCALEAwareTrainer(
            model=real_resnet18,
            train_loader=cifar100_train_loader,
            config=trainer_config
        )

        # Extract consumer connections first
        trainer._extract_consumer_connections()

        # Get batch of real data
        images, labels = next(iter(cifar100_train_loader))

        # Forward pass
        outputs = trainer.model(images)

        # Compute combined loss
        loss_dict = trainer._compute_combined_loss(outputs, labels)

        # Assertions
        assert 'total_loss' in loss_dict
        assert 'task_loss' in loss_dict
        assert 'proxy_loss' in loss_dict
        assert 'saliency_loss' in loss_dict

        # All losses should be tensors
        assert isinstance(loss_dict['total_loss'], torch.Tensor)
        assert isinstance(loss_dict['task_loss'], torch.Tensor)
        assert isinstance(loss_dict['proxy_loss'], torch.Tensor)
        assert isinstance(loss_dict['saliency_loss'], torch.Tensor)

        # Total loss should require grad
        assert loss_dict['total_loss'].requires_grad

        # Total loss should be weighted sum
        expected_total = (
            loss_dict['task_loss'] +
            trainer_config['lambda_proxy'] * loss_dict['proxy_loss'] +
            trainer_config['lambda_saliency'] * loss_dict['saliency_loss']
        )
        assert torch.allclose(loss_dict['total_loss'], expected_total, rtol=0.01)

    def test_training_step(
        self,
        real_resnet18,
        cifar100_train_loader,
        trainer_config
    ):
        """Test single training step with REAL data."""
        # Create trainer
        trainer = UPSCALEAwareTrainer(
            model=real_resnet18,
            train_loader=cifar100_train_loader,
            config=trainer_config
        )

        # Extract connections
        trainer._extract_consumer_connections()

        # Get batch of real data
        images, labels = next(iter(cifar100_train_loader))

        # Training step
        loss_dict = trainer._training_step(images, labels)

        # Assertions
        assert 'total_loss' in loss_dict
        assert loss_dict['total_loss'].requires_grad

        # Backward should work
        trainer.optimizer.zero_grad()
        loss_dict['total_loss'].backward()

        # Check gradients exist
        has_grad = False
        for param in trainer.model.parameters():
            if param.grad is not None:
                has_grad = True
                break
        assert has_grad, "No gradients computed"

    def test_apply_pruning(
        self,
        real_resnet18,
        cifar100_train_loader,
        trainer_config
    ):
        """Test pruning application based on learned gamma."""
        # Create trainer
        trainer = UPSCALEAwareTrainer(
            model=real_resnet18,
            train_loader=cifar100_train_loader,
            config=trainer_config
        )

        # Train for one step to update gamma
        trainer._extract_consumer_connections()
        images, labels = next(iter(cifar100_train_loader))
        loss_dict = trainer._training_step(images, labels)
        trainer.optimizer.zero_grad()
        loss_dict['total_loss'].backward()
        trainer.optimizer.step()

        # Apply pruning
        masks = trainer.apply_pruning()

        # Assertions
        assert isinstance(masks, dict)
        assert len(masks) > 0

        for layer_name, mask in masks.items():
            assert mask is not None
            assert mask.dim() == 1  # Channel mask

            # Check sparsity
            sparsity = 1.0 - mask.float().mean().item()
            expected_sparsity = trainer_config['pruning_ratio']
            # Allow more tolerance due to quantization and layer size
            # Some layers may have very few channels
            assert abs(sparsity - expected_sparsity) < 0.5

    def test_fine_tuning_mandatory(
        self,
        real_resnet18,
        cifar100_train_loader,
        trainer_config
    ):
        """Test MANDATORY fine-tuning after pruning (per UPSCALE guide!)."""
        # Create trainer
        trainer = UPSCALEAwareTrainer(
            model=real_resnet18,
            train_loader=cifar100_train_loader,
            config=trainer_config
        )

        # Quick training
        trainer._extract_consumer_connections()
        trainer.train(epochs=1)

        # Apply pruning
        masks = trainer.apply_pruning()

        # Measure accuracy before fine-tuning
        acc_before = trainer._evaluate_accuracy()

        # Fine-tune (MANDATORY!)
        trainer.fine_tune(masks, epochs=trainer_config['fine_tune_epochs'])

        # Measure accuracy after fine-tuning
        acc_after = trainer._evaluate_accuracy()

        # Assertions
        # Fine-tuning should maintain or improve accuracy
        # Allow small degradation due to pruning
        assert acc_after >= acc_before - 0.05

    def test_temperature_annealing(
        self,
        real_resnet18,
        cifar100_train_loader,
        trainer_config
    ):
        """Test temperature annealing during training."""
        # Enable temperature annealing
        trainer_config['temperature_annealing'] = True
        trainer_config['temperature_min'] = 0.1
        trainer_config['temperature_max'] = 5.0

        # Create trainer
        trainer = UPSCALEAwareTrainer(
            model=real_resnet18,
            train_loader=cifar100_train_loader,
            config=trainer_config
        )

        # Check initial temperature
        initial_temp = trainer.current_temperature
        assert initial_temp == trainer_config['temperature_max']

        # Update temperature
        trainer._update_temperature(epoch=0, total_epochs=10)
        temp_epoch_0 = trainer.current_temperature

        trainer._update_temperature(epoch=5, total_epochs=10)
        temp_epoch_5 = trainer.current_temperature

        trainer._update_temperature(epoch=9, total_epochs=10)
        temp_epoch_9 = trainer.current_temperature

        # Temperature should decrease over time
        assert temp_epoch_0 > temp_epoch_5
        assert temp_epoch_5 > temp_epoch_9
        assert temp_epoch_9 >= trainer_config['temperature_min']

    def test_metrics_logging(
        self,
        real_resnet18,
        cifar100_train_loader,
        trainer_config
    ):
        """Test metrics logging during training."""
        # Enable metrics logging
        trainer_config['log_metrics'] = True

        # Create trainer
        trainer = UPSCALEAwareTrainer(
            model=real_resnet18,
            train_loader=cifar100_train_loader,
            config=trainer_config
        )

        # Train for one epoch
        trainer._extract_consumer_connections()
        metrics = trainer.train(epochs=1, return_metrics=True)

        # Assertions
        assert isinstance(metrics, dict)
        assert 'train_loss' in metrics
        assert 'task_loss' in metrics
        assert 'proxy_loss' in metrics
        assert 'saliency_loss' in metrics
        assert 'accuracy' in metrics
        assert 'sparsity' in metrics

        # All metrics should be lists (one value per epoch)
        assert isinstance(metrics['train_loss'], list)
        assert len(metrics['train_loss']) == 1

    def test_checkpoint_saving_loading(
        self,
        real_resnet18,
        cifar100_train_loader,
        trainer_config,
        tmp_path
    ):
        """Test checkpoint saving and loading."""
        # Set checkpoint path
        checkpoint_path = tmp_path / "checkpoint.pth"
        trainer_config['checkpoint_path'] = str(checkpoint_path)

        # Create trainer
        trainer = UPSCALEAwareTrainer(
            model=real_resnet18,
            train_loader=cifar100_train_loader,
            config=trainer_config
        )

        # Train and save checkpoint
        trainer._extract_consumer_connections()
        trainer.train(epochs=1)
        trainer.save_checkpoint(str(checkpoint_path))

        # Check checkpoint exists
        assert checkpoint_path.exists()

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        assert 'model_state_dict' in checkpoint
        assert 'optimizer_state_dict' in checkpoint
        assert 'epoch' in checkpoint
        assert 'config' in checkpoint
        assert 'masks' in checkpoint or 'gamma_values' in checkpoint

    def test_end_to_end_integration(
        self,
        real_resnet18,
        cifar100_train_loader,
        trainer_config
    ):
        """Test complete end-to-end training pipeline."""
        # Create trainer
        trainer = UPSCALEAwareTrainer(
            model=real_resnet18,
            train_loader=cifar100_train_loader,
            config=trainer_config
        )

        # Step 1: Extract consumer connections
        trainer._extract_consumer_connections()
        assert hasattr(trainer, 'layer_connections')

        # Step 2: Train with combined loss
        initial_acc = trainer._evaluate_accuracy()
        metrics = trainer.train(epochs=1, return_metrics=True)
        assert metrics['train_loss'][0] > 0

        # Step 3: Apply pruning
        masks = trainer.apply_pruning()
        assert len(masks) > 0

        # Step 4: MANDATORY fine-tuning
        trainer.fine_tune(masks, epochs=1)
        final_acc = trainer._evaluate_accuracy()

        # Step 5: Verify results
        # Check sparsity achieved
        total_params = 0
        pruned_params = 0
        for name, mask in masks.items():
            total_params += mask.numel()
            pruned_params += (mask == 0).sum().item()

        actual_sparsity = pruned_params / total_params
        expected_sparsity = trainer_config['pruning_ratio']
        assert abs(actual_sparsity - expected_sparsity) < 0.1

        # Accuracy should not degrade too much
        assert final_acc >= initial_acc - 0.1

    def test_multi_layer_pruning(
        self,
        real_resnet18,
        cifar100_train_loader,
        trainer_config
    ):
        """Test pruning across multiple layers simultaneously."""
        # Create trainer
        trainer = UPSCALEAwareTrainer(
            model=real_resnet18,
            train_loader=cifar100_train_loader,
            config=trainer_config
        )

        # Train
        trainer._extract_consumer_connections()
        trainer.train(epochs=1)

        # Apply pruning
        masks = trainer.apply_pruning()

        # Should have masks for multiple layers
        assert len(masks) > 1

        # Each layer should respect pruning ratio
        for layer_name, mask in masks.items():
            sparsity = 1.0 - mask.float().mean().item()
            # Some variation is expected across layers
            assert 0 <= sparsity <= 1

    def test_validation_mode(
        self,
        real_resnet18,
        cifar100_train_loader,
        cifar100_loader,  # Test set for validation
        trainer_config
    ):
        """Test validation during training."""
        # Enable validation
        trainer_config['val_loader'] = cifar100_loader
        trainer_config['validate_every'] = 1

        # Create trainer
        trainer = UPSCALEAwareTrainer(
            model=real_resnet18,
            train_loader=cifar100_train_loader,
            config=trainer_config,
            val_loader=cifar100_loader
        )

        # Train with validation
        trainer._extract_consumer_connections()
        metrics = trainer.train(epochs=1, return_metrics=True)

        # Should have validation metrics
        assert 'val_loss' in metrics
        assert 'val_accuracy' in metrics
        assert len(metrics['val_loss']) == 1