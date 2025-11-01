#!/bin/bash
# Quick Test Wrapper Script
# Runs baseline_comparison.py with --quick-test from the correct directory

cd /home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/real_experiments
python3 experiments/baseline_comparison.py --quick-test "$@"
