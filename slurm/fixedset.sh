#!/bin/bash
#SBATCH --job-name=wargame-fix
#SBATCH --partition=xeon-p8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out
# 32 cores are requested for their memory (4 GB per core): four coins in parallel hold about 25 GB each
# on a month and a half of data.
# The fixed-set identity analysis (maker set and taker labels fixed before Nov 3, scored after), read from the marked-fill cache.
# Usage: sbatch slurm/fixedset.sh
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
# the module function is not inherited when the job is submitted from a non-interactive ssh command
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash /etc/profile.d/lmod.sh; do
    [ -f "$f" ] && source "$f" && break
  done
fi
set -euo pipefail
module load anaconda/Python-ML-2025a
source .venv/bin/activate
export TMPDIR="$PWD/.tmp"; mkdir -p "$TMPDIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
RAW=data/raw/live; OUT=results/live_2026_10
python analysis/fixedset.py --raw $RAW --results $OUT
