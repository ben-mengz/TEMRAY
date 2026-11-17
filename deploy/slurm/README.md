# TEMRAY on the institute's Slurm cluster (HU network / VPN)

Running since 2026-11-17 as job `temray-web` on `sem-icecap1`:

**http://sem-icecap1.physik.hu-berlin.de:7385/**

Reachable from the HU network and the HU VPN; no Tailscale needed. Checked from an HU-network Mac: page, API and a full simulation, with results identical to a local run.

The setup follows `edmore-web` (`/testpool/ops/zhaomeng/Container/base_container/edmore/edmore-slurm.sh`):
- partition `cosmic`, node `sem-icecap1`, `--gres=gpu:0`, 4 CPUs, 4 GB, no time limit;
- the Apptainer image is started from `/testpool/.../base_container/temray/`;
- the server listens on 0.0.0.0 and is published as `http://<node>.physik.hu-berlin.de:<port>/`;
- a `flock` prevents a second copy.

## Files on the cluster

`/testpool/ops/zhaomeng/Container/base_container/temray/`:
- `temray-slurm.sh`: this folder's script;
- `temray.sif`: Apptainer image built from the repository's `Dockerfile`;
- `temray-<jobid>.out` / `.err`: logs. The `.out` log prints the URL and "ready in … s".

## Start, stop, status (on the login node, `ssh server`)

```bash
sbatch /testpool/ops/zhaomeng/Container/base_container/temray/temray-slurm.sh
```

```bash
scancel --name=temray-web
```

```bash
squeue -u $USER -n temray-web
```

## Update after code changes

1. On a machine with Docker (from the repository root):
   ```bash
   docker build --platform linux/amd64 -t temray:amd64 .
   docker save temray:amd64 | gzip -1 > temray-amd64.tar.gz
   scp temray-amd64.tar.gz server:
   ```
2. On the login node:
   ```bash
   gunzip -f ~/temray-amd64.tar.gz
   apptainer build --force /testpool/ops/zhaomeng/Container/base_container/temray/temray.sif docker-archive://$HOME/temray-amd64.tar
   rm ~/temray-amd64.tar
   ```
3. Restart the job: `scancel --name=temray-web`, then `sbatch …/temray-slurm.sh`.

## Notes

- `TEMRAY_PUBLIC=1` is set in the image and caps one request: refine ≤ 3, ≤ 5000 electrons, ≤ 300 drawn paths.
- Start-up takes ~25 s (FE solve + numba compile). After that a re-solve takes ~1 s, a re-trace milliseconds.
- The image must be linux/amd64 (NGSolve has no Linux ARM wheel). The login node's own Python (3.8) is not used.
