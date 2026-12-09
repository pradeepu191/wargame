#!/bin/bash
#SBATCH --job-name=wargame-cxl
#SBATCH --partition=xeon-p8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%j.out
# The cancellation analysis on the December 2025 order-level archive (analysis/cancels.py):
# do the largest makers cancel after a previously toxic wallet trades, more than after a benign one?
# Step 1 unpacks the archives once (the hourly files inside are already gzip, so the unpacked size
# is about the download size: 45 GB).  Step 2 runs one coin at a time, days in parallel.
#   -> results/zenodo_2025_12/cancels.csv
# Usage: sbatch slurm/cancels.sh            (all three coins)
#        sbatch slurm/cancels.sh SOL        (one coin; SOL is the smallest)
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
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
Z=data/raw/zenodo
COINS="${1:-SOL,ETH,BTC}"
mkdir -p $Z/orders $Z/trades
if [ ! -f $Z/trades/.unpacked ]; then
  echo "unpacking trades_2025_12.tar"; tar -xf $Z/trades_2025_12.tar -C $Z/trades && touch $Z/trades/.unpacked
fi
for c in $(echo "$COINS" | tr ',' ' ' | tr 'A-Z' 'a-z'); do
  if [ ! -f $Z/orders/.unpacked_$c ]; then
    echo "unpacking ${c}_orders_202512.tar.xz"; tar -xJf $Z/${c}_orders_202512.tar.xz -C $Z/orders && touch $Z/orders/.unpacked_$c
  fi
done
ls $Z/orders | head -3; ls $Z/trades | head -3
python analysis/cancels.py --zenodo $Z --results results/zenodo_2025_12 --coins "$COINS" --jobs 8
