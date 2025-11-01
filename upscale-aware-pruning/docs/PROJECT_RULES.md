# PROJECT RULES - UPSCALE-Aware Pruning

## ⚠️ STRICT ENFORCEMENT REQUIRED

This document defines **MANDATORY** rules for the UPSCALE-Aware Pruning project. Violation of any rule may result in project failure. Each rule includes rationale, enforcement mechanism, and violation consequences.

---

## 1. FILE PATH RULES (CRITICAL)

### Rule 1.1: Immutable Reference Paths

**RULE**: The following paths must NEVER be modified and ALWAYS referenced exactly:

```
UPSCALE_SOURCE = /home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/ml-upscale-0.1.1/
UPSCALE_GUIDE = /home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/UPSCALE Resmi Kullanım Kılavuzu (v0.1.1).md
UPSCALE_ANALYSIS = /home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/UPSCALE Algoritmasının Derinlemesine Analizi.md
MATH_REPORT = /home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/UPSCALE-Aware Pruning_ Sistematik Matematiksel Rapor.md
PRUNING_DECISIONS = /home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/Budama Kararları_ Neye Göre Yapılıyor_.md
MOTIVATION = /home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/UPSCALE-Aware Pruning_ Motivasyon ve Katkı.md
PROJECT_ROOT = /home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/upscale-aware-pruning/
```

**RATIONALE**: Consistency in file paths prevents import errors and ensures reproducibility.

**VIOLATION CONSEQUENCE**: Import failures, broken references, lost work.

**ENFORCEMENT**:
- [ ] Create constants.py with these paths
- [ ] Use path validation in all scripts
- [ ] Add pre-commit hook to check paths

---

## 2. TEST-DRIVEN DEVELOPMENT RULES (MANDATORY)

### Rule 2.1: Red-Green-Refactor Cycle

**RULE**: Every function must follow the TDD cycle:

1. **RED**: Write failing test FIRST
2. **GREEN**: Write minimal code to pass
3. **REFACTOR**: Improve code while keeping tests green

**RATIONALE**: TDD catches bugs early and ensures code correctness.

**VIOLATION CONSEQUENCE**: Untested code, hidden bugs, integration failures.

### Rule 2.2: Test Coverage Requirements

**RULE**:
- Minimum coverage: 95%
- Critical paths: 100%
- Each function: At least 3 test cases (normal, edge, error)

**ENFORCEMENT**:
```bash
pytest --cov=upscale_aware --cov-report=term-missing --cov-fail-under=95
```

### Rule 2.3: Test Execution Validation

**RULE**: Before ANY commit:
1. Run all tests
2. Verify all pass
3. Check coverage report
4. Document test results

**CHECKLIST**:
- [ ] All tests written before code
- [ ] All tests passing
- [ ] Coverage ≥ 95%
- [ ] No skipped tests
- [ ] Test results documented

---

## 3. REAL DATA USAGE RULES (STRICT - NO EXCEPTIONS)

### Rule 3.1: No Mock Data

**RULE**: ABSOLUTELY FORBIDDEN:
- ❌ Mock models
- ❌ Dummy tensors
- ❌ Fake connections
- ❌ Synthetic data
- ❌ Random matrices for testing

**REQUIRED**:
- ✅ Real models (ResNet-18, ResNet-50, etc.)
- ✅ Real datasets (CIFAR-10, ImageNet)
- ✅ Real traces from UPSCALE
- ✅ Real consumer connections

**RATIONALE**: Mock data hides real-world edge cases and integration issues.

**VIOLATION CONSEQUENCE**: Invalid results, paper rejection, wasted research time.

### Rule 3.2: Data Source Requirements

**RULE**: All test data must come from:

```python
# CORRECT
model = torchvision.models.resnet18(pretrained=True)
dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True)
x = next(iter(DataLoader(dataset, batch_size=1)))[0]

# WRONG
model = nn.Sequential(nn.Conv2d(3, 64, 3))  # NO!
x = torch.randn(1, 3, 32, 32)  # NO!
```

### Rule 3.3: Consumer Connection Extraction

**RULE**: Consumer connections MUST be extracted from real UPSCALE traces:

```python
# CORRECT
def get_real_connections(model, real_input):
    pm = PruningManager(model)
    pm.compute([real_input])  # Real forward pass
    # Extract from pm._consumers

# WRONG
def get_fake_connections():
    return torch.randint(0, 2, (10, 64))  # NO!
```

**ENFORCEMENT**:
- [ ] Data validation in every test
- [ ] Assert statements checking data source
- [ ] Code review checklist includes data verification

---

## 4. CODE QUALITY RULES

### Rule 4.1: Type Hints Requirement

**RULE**: Every function must have complete type hints:

```python
# CORRECT
def compute_proxy_loss(
    gamma: torch.Tensor,
    A: torch.Tensor,
    temperature: float = 1.0
) -> torch.Tensor:
    """Compute differentiable proxy loss."""
    pass

# WRONG
def compute_proxy_loss(gamma, A, temperature=1.0):  # NO!
    pass
```

### Rule 4.2: Documentation Standards

**RULE**: Google-style docstrings required:

```python
def function_name(param1: type1, param2: type2) -> return_type:
    """Brief description.

    Detailed description if needed.

    Args:
        param1: Description of param1.
        param2: Description of param2.

    Returns:
        Description of return value.

    Raises:
        ExceptionType: When this exception occurs.

    Example:
        >>> result = function_name(value1, value2)
    """
```

### Rule 4.3: Single Responsibility Principle

**RULE**: Each function does ONE thing:
- Maximum 30 lines of code
- Single purpose
- Clear, descriptive name

### Rule 4.4: No Magic Numbers

**RULE**: All constants must be named:

```python
# CORRECT
MAX_ITERATIONS = 10
TEMPERATURE_INIT = 1.0
SPARSITY_WEIGHT = 0.001

# WRONG
for i in range(10):  # What is 10?
    loss = loss + 0.001 * sparsity  # What is 0.001?
```

**CHECKLIST**:
- [ ] All functions have type hints
- [ ] All functions have docstrings
- [ ] No function > 30 lines
- [ ] No magic numbers
- [ ] All constants defined

---

## 5. UPSCALE COMPLIANCE RULES (CRITICAL)

### Rule 5.1: Workflow Adherence

**RULE**: MUST follow UPSCALE's official workflow:
1. MaskingManager → importance → mask
2. PruningManager → compute → prune
3. Fine-tuning (MANDATORY)

**VIOLATION CONSEQUENCE**: Incompatible with UPSCALE, invalid comparisons.

### Rule 5.2: API Compatibility

**RULE**: Our heuristic MUST work with existing API:

```python
# MUST work with:
MaskingManager(model).importance(OurHeuristic()).mask(0.5)
```

### Rule 5.3: No Core Modifications

**RULE**: FORBIDDEN to modify:
- ❌ reorder.py (MRAP algorithm)
- ❌ manager.py (PruningManager)
- ❌ resolve.py (Export logic)
- ❌ trace.py (Data structures)

**ALLOWED**:
- ✅ Extend importance.py
- ✅ Add new modules
- ✅ Create wrappers

### Rule 5.4: Fine-tuning Requirement

**RULE**: ALWAYS include fine-tuning after pruning:

```python
# After pruning
pruned_model = prune_model(model)

# MANDATORY fine-tuning
optimizer = torch.optim.SGD(pruned_model.parameters(), lr=0.001)
for epoch in range(fine_tune_epochs):
    train(pruned_model, optimizer, dataloader)
```

**ENFORCEMENT**:
- [ ] Workflow validation in tests
- [ ] API compatibility tests
- [ ] No modifications to core files
- [ ] Fine-tuning in every experiment

---

## 6. GIT WORKFLOW RULES

### Rule 6.1: Branch Strategy

**RULE**:
- main: Stable, tested code only
- develop: Integration branch
- feature/*: Individual features
- fix/*: Bug fixes
- experiment/*: Research experiments

### Rule 6.2: Commit Standards

**RULE**: Conventional commits required:

```
feat: add proxy loss module
fix: correct gradient computation
test: add consumer connection tests
docs: update integration guide
refactor: simplify saliency calculation
```

### Rule 6.3: Pre-commit Requirements

**BEFORE COMMIT**:
- [ ] All tests pass
- [ ] Coverage ≥ 95%
- [ ] Type checking passes (mypy)
- [ ] Linting passes (flake8)
- [ ] Documentation updated

---

## 7. EVIDENCE-BASED DEVELOPMENT RULES

### Rule 7.1: Prohibited Language

**FORBIDDEN WORDS**:
- ❌ "best", "optimal", "fastest", "most secure"
- ❌ "always", "never" (without proof)
- ❌ "obviously", "clearly" (be explicit)

**REQUIRED LANGUAGE**:
- ✅ "may", "could", "potentially"
- ✅ "measured", "observed", "documented"
- ✅ "according to [citation]"

### Rule 7.2: Claims Require Evidence

**RULE**: Every performance claim needs:
1. Benchmark code
2. Measurement data
3. Statistical significance
4. Reproducible setup

### Rule 7.3: Citation Requirements

**RULE**: Reference sources for:
- Algorithms from papers
- Performance comparisons
- Mathematical formulations
- Design decisions

---

## 8. PERFORMANCE RULES

### Rule 8.1: Optimization Requirements

**RULE**: Profile before optimizing:

```python
import cProfile
profiler = cProfile.Profile()
profiler.enable()
# ... code ...
profiler.disable()
profiler.print_stats(sort='cumulative')
```

### Rule 8.2: Complexity Documentation

**RULE**: Document computational complexity:

```python
def function():
    """
    Time Complexity: O(n² × C)
    Space Complexity: O(n × C)
    where n = number of consumers, C = number of channels
    """
```

### Rule 8.3: Memory Profiling

**RULE**: Monitor memory usage:

```python
from memory_profiler import profile

@profile
def memory_intensive_function():
    pass
```

---

## 9. VALIDATION CHECKLIST

### Before Starting Work
- [ ] Read all reference documents
- [ ] Understand UPSCALE's MRAP algorithm
- [ ] Review mathematical formulation
- [ ] Setup development environment
- [ ] Verify real data access

### Before Writing Code
- [ ] Write test first (TDD)
- [ ] Design API interface
- [ ] Document complexity
- [ ] Plan error handling

### Before Committing
- [ ] All tests pass
- [ ] Coverage ≥ 95%
- [ ] Real data used
- [ ] Type hints complete
- [ ] Documentation updated
- [ ] No core files modified
- [ ] Conventional commit message

### Before Merging
- [ ] Code review completed
- [ ] Integration tests pass
- [ ] Performance benchmarked
- [ ] UPSCALE compatibility verified
- [ ] Fine-tuning included

---

## 10. VIOLATION CONSEQUENCES

### Severity Levels

**CRITICAL** (Project Failure Risk):
- Using mock data
- Modifying UPSCALE core
- Skipping fine-tuning
- Wrong file paths

**HIGH** (Major Issues):
- No tests
- Low coverage
- No type hints
- Magic numbers

**MEDIUM** (Quality Issues):
- Poor documentation
- Large functions
- No profiling

**LOW** (Minor Issues):
- Style violations
- Naming conventions

### Enforcement Actions

1. **Pre-commit hooks**: Automatic checks
2. **CI/CD pipeline**: Block merging
3. **Code review**: Manual verification
4. **Daily validation**: Progress checks

---

## COMPLIANCE SIGNATURE

By working on this project, I acknowledge:

- [ ] I have read and understood all rules
- [ ] I will follow TDD methodology
- [ ] I will use only real data
- [ ] I will not modify UPSCALE core files
- [ ] I will maintain 95%+ test coverage
- [ ] I will follow the official UPSCALE workflow
- [ ] I will include fine-tuning in all experiments
- [ ] I will document all design decisions
- [ ] I will use evidence-based language
- [ ] I understand violation consequences

**Remember**: These rules ensure research integrity and reproducibility. Following them strictly is the path to success.