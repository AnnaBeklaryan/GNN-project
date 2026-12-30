#!/bin/bash
# Usage: bash run_all.sh <folder with node_information.csv, train.txt, test.txt>
# Runs every step and writes ../submissions/submission_final.csv (about 40 minutes on 4 cores).
set -e
DATA=$(realpath "${1:?give the data folder}"); cd "$(dirname "$0")"
mkdir -p ../submissions
python3 build_tables.py "$DATA" ../cache
python3 experiments.py "$DATA" ../cache ../results features models
python3 final.py "$DATA" ../cache ../results ../submissions/submission_final.csv
python3 extra_experiments.py "$DATA" ../cache ../results
python3 transductive.py "$DATA" ../results ../submissions/submission_transductive.csv
mkdir -p ../report && python3 make_numbers.py ../results ../report/numbers.tex
python3 plot_figures.py ../results ../report/figures
