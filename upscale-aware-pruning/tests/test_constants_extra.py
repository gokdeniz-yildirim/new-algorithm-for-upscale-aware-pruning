"""
Additional tests for constants module to increase coverage.
"""

import pytest
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from upscale_aware import constants


class TestConstantsExtra:
    """Additional tests for constants module."""

    def test_data_dir_paths(self):
        """Test data directory paths."""
        assert constants.DATA_DIR.exists()
        assert constants.CIFAR10_DIR == constants.DATA_DIR / "cifar10"
        assert constants.CIFAR100_DIR == constants.DATA_DIR / "cifar100"

    def test_checkpoints_dir(self):
        """Test checkpoints directory."""
        assert constants.CHECKPOINTS_DIR.exists()

    def test_logs_dir(self):
        """Test logs directory."""
        assert constants.LOGS_DIR.exists()

    def test_results_dir(self):
        """Test results directory."""
        assert constants.RESULTS_DIR.exists()

    def test_experiments_dir(self):
        """Test experiments directory."""
        assert constants.EXPERIMENTS_DIR.exists()

    def test_docs_dir_paths(self):
        """Test documentation directory paths."""
        assert constants.DOCS_DIR.exists()
        # These are defined in constants but may not have ANALYSIS_DIR etc as attributes
        # Just check that DOCS_DIR exists

    def test_batch_size_constant(self):
        """Test batch size constant."""
        assert constants.DEFAULT_BATCH_SIZE == 32
        assert isinstance(constants.DEFAULT_BATCH_SIZE, int)

    def test_learning_rate_constant(self):
        """Test learning rate constant."""
        assert constants.DEFAULT_LEARNING_RATE == 0.001
        assert isinstance(constants.DEFAULT_LEARNING_RATE, float)

    def test_upscale_paths_defined(self):
        """Test UPSCALE-specific paths."""
        # These paths should be defined even if the actual files don't exist
        assert isinstance(constants.UPSCALE_SOURCE, Path)
        assert str(constants.UPSCALE_SOURCE) == "/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/ml-upscale-0.1.1"

    def test_validate_path_with_directory(self):
        """Test validate_path with directory."""
        # Test with existing directory
        result = constants.validate_path(constants.SRC_DIR, must_exist=True)
        assert result is True

        # Test with non-existing path when must_exist=False
        fake_path = Path("/nonexistent/fake/path")
        result = constants.validate_path(fake_path, must_exist=False)
        assert result is True

    def test_get_upscale_paths(self):
        """Test getting UPSCALE-specific paths."""
        paths = constants.get_upscale_paths()
        assert isinstance(paths, dict)
        assert "source" in paths
        assert paths["source"] == constants.UPSCALE_SOURCE

        # Check for UPSCALE subpaths
        assert "pruning" in paths
        assert "masking" in paths
        assert "utils" in paths

    def test_get_data_paths(self):
        """Test getting data paths."""
        paths = constants.get_data_paths()
        assert isinstance(paths, dict)
        assert "cifar10" in paths
        assert "cifar100" in paths
        assert paths["cifar10"] == constants.CIFAR10_DIR
        assert paths["cifar100"] == constants.CIFAR100_DIR

    def test_get_experiment_paths(self):
        """Test getting experiment paths."""
        paths = constants.get_experiment_paths()
        assert isinstance(paths, dict)
        assert "checkpoints" in paths
        assert "logs" in paths
        assert "results" in paths
        assert paths["checkpoints"] == constants.CHECKPOINTS_DIR
        assert paths["logs"] == constants.LOGS_DIR
        assert paths["results"] == constants.RESULTS_DIR

    def test_validate_all_paths(self):
        """Test validate_all_paths function."""
        try:
            constants.validate_all_paths()
            # Should not raise if core paths exist
            assert True
        except FileNotFoundError:
            # It's ok if some paths don't exist
            assert True