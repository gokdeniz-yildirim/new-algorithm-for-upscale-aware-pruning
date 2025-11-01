# CLAUDE.md - UPSCALE-Aware Pruning Master Rules Reference

## ⚠️ CRITICAL: THIS IS THE SINGLE SOURCE OF TRUTH FOR THE PROJECT

This document contains ALL critical information for the UPSCALE-Aware Pruning project.
**ALWAYS REFERENCE THIS FILE DURING IMPLEMENTATION**

---

## 📁 SECTION 1: IMMUTABLE FILE PATHS (NEVER CHANGE THESE!)

```python
# UPSCALE ORIGINAL SOURCES (READ-ONLY)
UPSCALE_SOURCE = "/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/ml-upscale-0.1.1/"
UPSCALE_GUIDE = "/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/UPSCALE Resmi Kullanım Kılavuzu (v0.1.1).md"
UPSCALE_ANALYSIS = "/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/UPSCALE Algoritmasının Derinlemesine Analizi.md"

# OUR DOCUMENTATION (READ-ONLY)
MATH_REPORT = "/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/UPSCALE-Aware Pruning_ Sistematik Matematiksel Rapor.md"
PRUNING_DECISIONS = "/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/Budama Kararları_ Neye Göre Yapılıyor_.md"
MOTIVATION = "/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/UPSCALE-Aware Pruning_ Motivasyon ve Katkı.md"

# PROJECT ROOT (OUR WORKSPACE)
PROJECT_ROOT = "/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/upscale-aware-pruning/"
```

### Path Usage Rules:
1. **ALWAYS** import from `constants.py`, NEVER hardcode
2. **NEVER** modify these paths
3. **ALWAYS** use absolute paths
4. **VALIDATE** paths exist before use

---

## 🚨 SECTION 2: CRITICAL PROJECT RULES

### 2.1 TEST-DRIVEN DEVELOPMENT (MANDATORY)

**The TDD Cycle (RED-GREEN-REFACTOR):**

```python
# 1. RED: Write failing test FIRST
def test_proxy_loss_forward():
    """Test must fail initially."""
    loss = ProxyLossModule()  # Doesn't exist yet
    assert loss is not None  # Will fail

# 2. GREEN: Write minimal code to pass
class ProxyLossModule:
    pass  # Minimal to make test pass

# 3. REFACTOR: Improve while keeping tests green
class ProxyLossModule(nn.Module):
    """Proper implementation."""
    ...
```

**TDD Checklist:**
- [ ] Test written BEFORE implementation
- [ ] Test fails initially (RED)
- [ ] Minimal code to pass (GREEN)
- [ ] Refactored for quality (REFACTOR)
- [ ] Coverage ≥ 95%

### 2.2 REAL DATA ONLY (NO EXCEPTIONS!)

**ABSOLUTELY FORBIDDEN:**
```python
# ❌ NEVER DO THIS
model = nn.Sequential(nn.Conv2d(3, 64, 3))  # MOCK MODEL
x = torch.randn(1, 3, 224, 224)  # SYNTHETIC DATA
A = torch.rand(10, 64)  # FAKE CONNECTIONS
```

**REQUIRED APPROACH:**
```python
# ✅ ALWAYS DO THIS
model = torchvision.models.resnet18(pretrained=True)  # REAL MODEL
dataset = torchvision.datasets.CIFAR10(download=True)  # REAL DATASET
A = extract_from_upscale_trace(model, real_input)  # REAL CONNECTIONS
```

### 2.3 UPSCALE COMPLIANCE

**NEVER MODIFY THESE FILES:**
- `ml-upscale-0.1.1/src/upscale/pruning/reorder.py`
- `ml-upscale-0.1.1/src/upscale/pruning/manager.py`
- `ml-upscale-0.1.1/src/upscale/pruning/resolve.py`
- `ml-upscale-0.1.1/src/upscale/pruning/trace.py`

**REQUIRED WORKFLOW:**
1. MaskingManager → importance → mask
2. PruningManager → compute → prune
3. **FINE-TUNING (MANDATORY!)**

### 2.4 CODE QUALITY STANDARDS

**Every Function Must Have:**
```python
def compute_proxy_loss(
    gamma: torch.Tensor,  # Type hint
    A: torch.Tensor,      # Type hint
    temperature: float = 1.0  # Default value
) -> torch.Tensor:  # Return type
    """Brief description.

    Args:
        gamma: Channel importance scores, shape (C,)
        A: Connection matrix, shape (N, C)
        temperature: LogSumExp temperature

    Returns:
        Scalar loss value

    Example:
        >>> loss = compute_proxy_loss(gamma, A, 0.5)
    """
    # Implementation
    pass
```

### 2.5 GIT WORKFLOW

**Commit Message Format:**
```bash
# Format: <type>: <description>
feat: add proxy loss module
fix: correct gradient computation
test: add integration tests
docs: update API reference
refactor: simplify saliency calculation
chore: update dependencies
```

**Branch Strategy:**
- `main`: Stable, tested code only
- `develop`: Integration branch
- `feature/*`: New features
- `fix/*`: Bug fixes

---

## ✅ SECTION 3: IMPLEMENTATION CHECKLISTS

### 3.1 Feature Implementation Checklist

```markdown
## Before Starting:
- [ ] Read CLAUDE.md (this file)
- [ ] Check constants.py for paths
- [ ] Activate virtual environment
- [ ] Pull latest from develop

## Development:
- [ ] Write test first (TDD)
- [ ] Use real data only
- [ ] Add type hints
- [ ] Write docstrings
- [ ] Check coverage ≥ 95%

## Before Commit:
- [ ] All tests pass
- [ ] mypy passes
- [ ] flake8 passes
- [ ] Coverage ≥ 95%
- [ ] Documentation updated

## After Merge:
- [ ] Integration tests pass
- [ ] Performance benchmarked
- [ ] UPSCALE compatibility verified
```

### 3.2 Test Writing Checklist

```python
# Test Structure Template
class TestModuleName:
    @pytest.fixture
    def real_model(self):
        """Load real model."""
        return torchvision.models.resnet18(pretrained=True)

    @pytest.fixture
    def real_data(self):
        """Load real dataset."""
        dataset = CIFAR10(download=True)
        return DataLoader(dataset, batch_size=1)

    def test_normal_case(self, real_model, real_data):
        """Test normal operation."""
        pass

    def test_edge_case(self, real_model, real_data):
        """Test edge conditions."""
        pass

    def test_error_case(self, real_model, real_data):
        """Test error handling."""
        pass
```

---

## 🔧 SECTION 4: QUICK REFERENCE PATTERNS

### 4.1 UPSCALE API Usage

```python
# Standard UPSCALE workflow
from upscale import MaskingManager, PruningManager

# Step 1: Masking
mm = MaskingManager(model)
mm.importance(heuristic).mask(amount=0.5)

# Step 2: Pruning
pm = PruningManager(model)
pm.compute([sample_input]).prune()

# Step 3: Fine-tuning (MANDATORY!)
optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
for epoch in range(5):
    train(model, optimizer, dataloader)
```

### 4.2 Consumer Connection Extraction

```python
def extract_connections(model, sample_input):
    """Extract real connections from UPSCALE."""
    from upscale import PruningManager

    # Get trace
    pm = PruningManager(model)
    pm.compute([sample_input])

    # Parse consumers (simplified)
    A = parse_consumers_to_matrix(pm._consumers)
    return A
```

### 4.3 Proxy Loss Computation

```python
def compute_proxy_loss(gamma, A, T=1.0):
    """Compute differentiable MRAP approximation."""
    # Soft node costs
    node_costs = torch.matmul(A, gamma)

    # Soft edge costs
    A_weighted = A * gamma.unsqueeze(0)
    edge_costs = -torch.matmul(A_weighted, A.t())

    # Dynamic programming with LogSumExp
    dp = iterative_dp_with_lse(node_costs, edge_costs, T)

    # Return negative (minimize loss, maximize MRAP)
    return -soft_maximum(dp, T)
```

### 4.4 Saliency Computation

```python
def compute_saliency(model, A, gamma, weights):
    """Compute structure-aware saliency."""
    # Task importance
    S_task = compute_gradient_importance(model, gamma)

    # Structural benefit
    B_struct = compute_mrap_impact(gamma, A)

    # Degree centrality
    C_degree = A.sum(dim=0) / A.sum(dim=0).max()

    # Combine
    S = (weights[0] * S_task -
         weights[1] * B_struct +
         weights[2] * C_degree)

    return S
```

---

## 🚫 SECTION 5: COMMON PITFALLS & SOLUTIONS

### Pitfall 1: Using Mock Data
**Problem:** Tests pass but fail in production
**Solution:** ALWAYS use real models and datasets

### Pitfall 2: Modifying UPSCALE Core
**Problem:** Breaks compatibility
**Solution:** Extend via inheritance or wrapper

### Pitfall 3: Skipping Fine-tuning
**Problem:** Poor accuracy after pruning
**Solution:** ALWAYS fine-tune 5-10 epochs

### Pitfall 4: Hardcoding Paths
**Problem:** Breaks on different systems
**Solution:** Import from constants.py

### Pitfall 5: Low Test Coverage
**Problem:** Hidden bugs in production
**Solution:** Maintain ≥95% coverage

---

## 📝 SECTION 6: EVIDENCE-BASED LANGUAGE

### PROHIBITED Words (Never Use):
- ❌ "best", "optimal", "fastest", "perfect"
- ❌ "always", "never" (without proof)
- ❌ "obviously", "clearly", "simply"
- ❌ "guaranteed", "ensures", "proves"

### REQUIRED Language:
- ✅ "may", "could", "potentially"
- ✅ "measured", "observed", "documented"
- ✅ "according to [citation]"
- ✅ "empirically", "experimentally"

### Citation Format:
```python
# In code comments
# According to UPSCALE paper (ICML 2023), MRAP minimizes memory copies

# In documentation
"""
This implementation follows the approach described in:
Wan et al., "UPSCALE: Unconstrained Channel Pruning", ICML 2023
"""
```

---

## 🔄 SECTION 7: VALIDATION COMMANDS

### Quick Health Check:
```bash
# Check all paths exist
python -c "from upscale_aware.constants import validate_all_paths; validate_all_paths()"

# Run tests with coverage
pytest --cov=upscale_aware --cov-fail-under=95

# Type checking
mypy src/

# Linting
flake8 src/

# Import test
python -c "import upscale_aware; print('✅ Import successful')"
```

### Full Validation:
```bash
# Run complete validation suite
python scripts/validate_setup.py
```

---

## 📋 SECTION 8: DAILY CHECKLIST

### Start of Day:
- [ ] Pull latest changes
- [ ] Activate virtual environment
- [ ] Run tests to ensure clean state
- [ ] Review CLAUDE.md for updates

### During Development:
- [ ] Reference CLAUDE.md for rules
- [ ] Follow TDD cycle
- [ ] Use real data only
- [ ] Check constants.py for paths

### End of Day:
- [ ] All tests passing
- [ ] Coverage ≥ 95%
- [ ] Documentation updated
- [ ] Changes committed

---

## ⚡ SECTION 9: EMERGENCY PROCEDURES

### If Tests Fail:
1. Check virtual environment is active
2. Verify dependencies installed
3. Run `pytest -v` for details
4. Check real data availability

### If Import Fails:
1. Check PYTHONPATH includes project
2. Verify setup.py installation
3. Check __init__.py files exist
4. Reinstall with `pip install -e .`

### If UPSCALE Fails:
1. Verify UPSCALE version (0.1.1)
2. Check compatibility layer
3. Use fallback methods
4. Document issue

---

## 🎯 SECTION 10: SUCCESS CRITERIA

### Implementation is READY when:
- ✅ All paths validated and working
- ✅ Virtual environment active
- ✅ All dependencies installed
- ✅ Git repository initialized
- ✅ Pre-commit hooks installed
- ✅ All tests passing
- ✅ Coverage ≥ 95%
- ✅ Documentation complete

### Feature is COMPLETE when:
- ✅ TDD cycle followed
- ✅ Real data used throughout
- ✅ UPSCALE compatibility verified
- ✅ Fine-tuning included
- ✅ Performance benchmarked
- ✅ Documentation updated
- ✅ Code reviewed
- ✅ Merged to develop

---

## 🔒 FINAL REMINDERS

1. **THIS FILE IS LAW** - Always follow these rules
2. **NO SHORTCUTS** - Every rule has a reason
3. **REAL DATA ONLY** - No exceptions
4. **TEST FIRST** - TDD is mandatory
5. **NEVER MODIFY UPSCALE** - Extend only
6. **ALWAYS FINE-TUNE** - Critical for accuracy
7. **VALIDATE EVERYTHING** - Trust but verify

---

**Last Updated:** 2024
**Version:** 1.0.0
**Status:** ACTIVE AND ENFORCED