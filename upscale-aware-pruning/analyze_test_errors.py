#!/usr/bin/env python3
"""Analyze test errors to identify patterns."""

import re
from collections import defaultdict

# Read test output
with open('test_errors_detailed.log', 'r') as f:
    content = f.read()

# Extract test results
lines = content.split('\n')

errors = []
failures = []
passed = []

for line in lines:
    if 'ERROR' in line and '::' in line:
        errors.append(line)
    elif 'FAILED' in line and '::' in line:
        failures.append(line)
    elif 'PASSED' in line and '::' in line:
        passed.append(line)

print("=" * 70)
print("TEST RESULTS ANALYSIS")
print("=" * 70)
print(f"Total Passed: {len(passed)}")
print(f"Total Failed: {len(failures)}")
print(f"Total Errors: {len(errors)}")
print(f"Total Tests: {len(passed) + len(failures) + len(errors)}")
print()

# Categorize errors by test file
error_by_file = defaultdict(list)
failure_by_file = defaultdict(list)

for error in errors:
    file_name = error.split('::')[0].split('/')[-1] if '::' in error else 'unknown'
    error_by_file[file_name].append(error)

for failure in failures:
    file_name = failure.split('::')[0].split('/')[-1] if '::' in failure else 'unknown'
    failure_by_file[file_name].append(failure)

print("ERRORS BY FILE:")
print("-" * 40)
for file, errs in sorted(error_by_file.items()):
    print(f"{file}: {len(errs)} errors")

print()
print("FAILURES BY FILE:")
print("-" * 40)
for file, fails in sorted(failure_by_file.items()):
    print(f"{file}: {len(fails)} failures")

# Most common error patterns
print()
print("COMMON ERROR PATTERNS:")
print("-" * 40)

# Extract error messages
error_messages = []
in_error = False
current_error = []

for i, line in enumerate(lines):
    if 'ERROR' in line and '::' in line:
        in_error = True
        current_error = []
    elif in_error:
        if line.startswith('E   '):
            error_msg = line[4:].strip()
            error_messages.append(error_msg)
            in_error = False

# Count error types
error_types = defaultdict(int)
for msg in error_messages:
    if 'fixture' in msg and 'not found' in msg:
        error_types['Missing fixture'] += 1
    elif 'ModuleNotFoundError' in msg:
        error_types['Module not found'] += 1
    elif 'ImportError' in msg:
        error_types['Import error'] += 1
    elif 'AttributeError' in msg:
        error_types['Attribute error'] += 1
    else:
        error_types['Other'] += 1

for err_type, count in sorted(error_types.items(), key=lambda x: x[1], reverse=True):
    print(f"{err_type}: {count}")

# Specific missing fixtures
print()
print("MISSING FIXTURES:")
print("-" * 40)
missing_fixtures = set()
for msg in error_messages:
    if 'fixture' in msg and 'not found' in msg:
        # Extract fixture name
        match = re.search(r"fixture '(\w+)' not found", msg)
        if match:
            missing_fixtures.add(match.group(1))

for fixture in sorted(missing_fixtures):
    print(f"- {fixture}")