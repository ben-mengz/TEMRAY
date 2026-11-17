#!/bin/bash
#SBATCH --partition=cosmic
#SBATCH --job-name=temray-web
#SBATCH --gres=gpu:0
#SBATCH --nodelist=sem-icecap1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=0
#SBATCH --output=/testpool/ops/zhaomeng/Container/base_container/temray/temray-%j.out
#SBATCH --error=/testpool/ops/zhaomeng/Container/base_container/temray/temray-%j.err
#
# TEMRAY lens designer (GUI + API) for the school network / VPN, same pattern as edmore-web.
#   sbatch /testpool/ops/zhaomeng/Container/base_container/temray/temray-slurm.sh
#   scancel --name=temray-web
# CPU only (numba tracer + NGSolve); measured peak memory ~0.5 GB.

set -euo pipefail

BASE=/testpool/ops/zhaomeng/Container/base_container/temray
CONTAINER="${TEMRAY_CONTAINER:-$BASE/temray.sif}"
PORT="${TEMRAY_PORT:-7385}"

[[ -f "$CONTAINER" ]] || { echo "Missing container: $CONTAINER" >&2; exit 1; }

# One server at a time, even when jobs land on different nodes.
exec 9>"$BASE/server.lock"
flock -n 9 || { echo "Another TEMRAY job already runs." >&2; exit 1; }
if ss -ltn 2>/dev/null | grep -q ":$PORT "; then echo "Port $PORT is already in use on $(hostname -s)." >&2; exit 1; fi

echo "TEMRAY node: $(hostname)"
echo "Job: ${SLURM_JOB_ID:-manual}"
echo "School network / VPN URL: http://$(hostname -s).physik.hu-berlin.de:$PORT/"

# TEMRAY_PUBLIC=1 (set in the image) caps the work of one request.
exec apptainer exec --cleanenv --pwd /app \
  --env NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" \
  --env OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" \
  "$CONTAINER" python gui/server.py --host 0.0.0.0 --port "$PORT"
