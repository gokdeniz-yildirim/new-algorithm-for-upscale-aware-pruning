"""Tests for the constants module."""

import pytest
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from upscale_aware import constants


class TestConstants:
    """Test constants module functionality."""

    def test_paths_are_defined(self):
        """Test that all critical paths are defined."""
        assert hasattr(constants, "UPSCALE_SOURCE")
        assert hasattr(constants, "PROJECT_ROOT")
        assert hasattr(constants, "SRC_DIR")
        assert hasattr(constants, "TESTS_DIR")

    def test_paths_are_pathlib_objects(self):
        """Test that paths are Path objects."""
        assert isinstance(constants.UPSCALE_SOURCE, Path)
        assert isinstance(constants.PROJECT_ROOT, Path)
        assert isinstance(constants.SRC_DIR, Path)
        assert isinstance(constants.TESTS_DIR, Path)

    def test_project_constants_defined(self):
        """Test that project constants are defined."""
        assert constants.VERSION == "0.1.0"
        assert constants.MIN_TEST_COVERAGE == 95.0
        assert constants.DEFAULT_BATCH_SIZE == 32
        assert constants.DEFAULT_LEARNING_RATE == 0.001

    def test_supported_models(self):
        """Test that supported models list is defined."""
        assert "resnet18" in constants.SUPPORTED_MODELS
        assert "resnet50" in constants.SUPPORTED_MODELS
        assert isinstance(constants.SUPPORTED_MODELS, list)

    def test_supported_datasets(self):
        """Test that supported datasets list is defined."""
        assert "cifar10" in constants.SUPPORTED_DATASETS
        assert "cifar100" in constants.SUPPORTED_DATASETS
        assert isinstance(constants.SUPPORTED_DATASETS, list)

    def test_validate_path_function(self):
        """Test path validation function."""
        # Test with existing path
        existing = Path(__file__)
        assert constants.validate_path(existing, must_exist=True)

        # Test with non-existing path
        non_existing = Path("/nonexistent/path")
        with pytest.raises(FileNotFoundError):
            constants.validate_path(non_existing, must_exist=True)

    def test_get_path_info(self):
        """Test getting path information."""
        info = constants.get_path_info()
        assert isinstance(info, dict)
        assert "project_root" in info
        assert "version" in info
        assert info["version"] == "0.1.0"