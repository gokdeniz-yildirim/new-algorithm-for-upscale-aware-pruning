#!/usr/bin/env python3
"""
MASTER VALIDATION SCRIPT
========================
Runs all validation phases for UPSCALE-Aware Pruning implementation.
"""

import sys
import subprocess
from datetime import datetime
from typing import Tuple, List, Dict


def run_validation_script(script_path: str, phase_name: str) -> Tuple[bool, str]:
    """Run a validation script and capture results."""
    try:
        print(f"\n{'=' * 70}")
        print(f"Running {phase_name}...")
        print('=' * 70)

        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=True,
            text=True,
            timeout=300  # 5 minute timeout
        )

        # Check return code
        success = result.returncode == 0

        # Combine stdout and stderr
        output = result.stdout
        if result.stderr:
            # Filter out deprecation warnings
            stderr_lines = result.stderr.split('\n')
            error_lines = [l for l in stderr_lines
                          if 'DeprecationWarning' not in l and l.strip()]
            if error_lines:
                output += "\n[ERRORS]:\n" + '\n'.join(error_lines)

        return success, output

    except subprocess.TimeoutExpired:
        return False, f"❌ {phase_name} timed out after 5 minutes"
    except Exception as e:
        return False, f"❌ {phase_name} failed with error: {e}"


def main():
    """Run all validation phases and generate report."""
    print("=" * 80)
    print("UPSCALE-AWARE PRUNING IMPLEMENTATION VALIDATION")
    print("=" * 80)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Define validation phases
    phases = [
        ("validation/verify_upscale_installation.py", "PHASE 1: UPSCALE Installation"),
        ("validation/verify_proxy_loss.py", "PHASE 2A: Proxy Loss Formulation"),
        ("validation/verify_saliency.py", "PHASE 2B: Saliency Formulation"),
        ("validation/verify_upscale_compliance.py", "PHASE 3: UPSCALE Compliance"),
    ]

    # Additional scripts to be created
    pending_phases = [
        "PHASE 4: Baseline Implementations (LAMP, FPGM, HRank)",
        "PHASE 5: Test Scenarios",
        "PHASE 6: CUDA Execution",
        "PHASE 7: End-to-End Integration"
    ]

    results: Dict[str, Tuple[bool, str]] = {}
    all_passed = True

    # Run existing validation phases
    for script_path, phase_name in phases:
        success, output = run_validation_script(script_path, phase_name)
        results[phase_name] = (success, output)
        all_passed &= success

        # Print summary for this phase
        if success:
            print(f"✅ {phase_name} PASSED")
        else:
            print(f"❌ {phase_name} FAILED")

    # Note pending phases
    print("\n" + "=" * 70)
    print("PENDING VALIDATION PHASES")
    print("=" * 70)
    for phase in pending_phases:
        print(f"⏳ {phase} - Script needs to be created")

    # Generate summary report
    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY REPORT")
    print("=" * 80)
    print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Phase results
    print("PHASE RESULTS:")
    print("-" * 40)
    for phase_name, (success, _) in results.items():
        status = "✅ PASSED" if success else "❌ FAILED"
        print(f"{phase_name}: {status}")

    # Critical findings
    print("\n" + "CRITICAL FINDINGS:")
    print("-" * 40)

    critical_issues = []
    for phase_name, (success, output) in results.items():
        if not success:
            # Extract error lines
            error_lines = [line for line in output.split('\n')
                          if '❌' in line or 'Failed' in line]
            if error_lines:
                critical_issues.append((phase_name, error_lines[:3]))  # First 3 errors

    if critical_issues:
        for phase, errors in critical_issues:
            print(f"\n{phase}:")
            for error in errors:
                print(f"  {error}")
    else:
        print("No critical issues found in completed phases.")

    # Recommendations
    print("\n" + "RECOMMENDATIONS:")
    print("-" * 40)

    if all_passed:
        print("✅ All completed validation phases passed successfully!")
        print("📋 Next steps:")
        print("  1. Create validation scripts for remaining phases")
        print("  2. Verify baseline implementations (LAMP, FPGM, HRank)")
        print("  3. Test CUDA execution capability")
        print("  4. Run end-to-end integration test")
        print("  5. Proceed with experiments if all validations pass")
    else:
        print("❌ Some validation phases failed. Please address the issues above.")
        print("⚠️  DO NOT run experiments until all validations pass!")
        print("📋 Required actions:")
        for phase, _ in results.items():
            if not results[phase][0]:
                print(f"  - Fix issues in {phase}")

    # Write detailed report to file
    report_path = "VALIDATION_REPORT_DETAILED.md"
    with open(report_path, 'w') as f:
        f.write("# UPSCALE-Aware Pruning Validation Report\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("## Executive Summary\n\n")
        if all_passed:
            f.write("✅ **Status:** All completed validation phases PASSED\n\n")
        else:
            f.write("❌ **Status:** Some validation phases FAILED\n\n")

        f.write("## Phase Results\n\n")
        for phase_name, (success, output) in results.items():
            f.write(f"### {phase_name}\n\n")
            f.write(f"**Status:** {'✅ PASSED' if success else '❌ FAILED'}\n\n")
            f.write("**Output:**\n```\n")
            # Truncate very long outputs
            if len(output) > 5000:
                f.write(output[:5000] + "\n... [truncated]\n")
            else:
                f.write(output)
            f.write("\n```\n\n")

        f.write("## Pending Phases\n\n")
        for phase in pending_phases:
            f.write(f"- {phase}\n")

        f.write("\n## Recommendations\n\n")
        if all_passed:
            f.write("All completed validations passed. Continue with remaining phases.\n")
        else:
            f.write("Fix failed validations before proceeding with experiments.\n")

    print(f"\n📄 Detailed report saved to: {report_path}")

    # Return exit code
    if all_passed:
        print("\n✅ VALIDATION STATUS: PASSED (for completed phases)")
        return 0
    else:
        print("\n❌ VALIDATION STATUS: FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())