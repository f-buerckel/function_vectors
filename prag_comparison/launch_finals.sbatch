#!/bin/bash
#SBATCH --job-name=launch_finals
#SBATCH --partition=day
#SBATCH --time=0:10:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=/home/stud108/PRAG/logs/%x_%j.out
python3 ~/prag_ext/launch_finals.py
