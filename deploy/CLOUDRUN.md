# Run TEMRAY online on Google Cloud Run

The whole app (GUI and backend) runs as one container on Cloud Run. It scales to zero when nobody uses it, so for a demo it normally stays inside the free allowance.

## What was tested (2026-11-17)

- `docker build --platform linux/amd64` of the `Dockerfile` here, run with 1 CPU / 1 GiB and `PORT=8080`:
  - ready in ~17–21 s, under amd64 emulation on an arm64 Mac;
  - GUI, 3D view and API work; results identical to a local run (f = 35.040 mm, Cs = 422.8 mm);
  - memory 507 MiB of 1 GiB.
- **The deployment to Google itself has not been run yet.**

## One-time setup (your Google account)

1. **Credits (optional).** Google AI Pro / Ultra include monthly Google Cloud credits (AI Pro: $10/month, per Google's January 2026 announcement). Activate them via the Google Developer Program (developers.google.com/profile) with the same Google account.
2. **Project + billing.** In the Google Cloud console, create a project and attach a billing account. Cloud Run requires billing even when usage stays within the free tier or is covered by credits.
3. **Budget alert (recommended).** Billing → Budgets & alerts → e.g. 5 € with e-mail alerts at 50/90/100 %.
4. **gcloud CLI.**
   ```bash
   brew install --cask google-cloud-sdk        # macOS; other systems: cloud.google.com/sdk/docs/install
   gcloud auth login
   gcloud config set project <PROJECT_ID>
   ```

## Deploy

```bash
bash deploy/cloudrun.sh                 # region europe-west1, service name "temray"
```

The script:
- enables the Run, Cloud Build and Artifact Registry APIs;
- builds the image from this folder with Cloud Build (linux/amd64);
- deploys a public service and prints its URL, e.g. `https://temray-xxxxx-ew.a.run.app`.

Re-run the script after code changes; each run deploys a new revision.

## Settings and why

| Setting | Value | Reason |
|---|---|---|
| memory / CPU | 1 GiB / 1 vCPU | measured peak 0.5 GiB (FE solve + numba compile) |
| `--cpu-boost` | on | faster cold start (numba compiles the tracer at start-up) |
| min / max instances | 0 / 1 | scale to zero when idle; caps the worst-case cost |
| concurrency | 4 | the server solves one request at a time (lock); 4 lets a few users queue on one instance |
| timeout | 300 s | well above the slowest allowed request |
| `TEMRAY_PUBLIC=1` (in the Dockerfile) | request caps | refine ≤ 3, ≤ 5000 electrons, ≤ 300 drawn paths, ≤ 41 fan rays |

## Behaviour and costs to expect

- **Cold start.** After ~15 min without traffic the instance shuts down. The next visitor waits ~20–30 s while the container starts and numba compiles; the page shows "connecting…".
- **Per visitor.** A solve takes ~0.3–3 s of CPU, a re-trace less. The monthly free allowance (180,000 vCPU-s, 360,000 GiB-s and 2 M requests, request-based billing; check cloud.google.com/run/pricing) covers thousands of sessions.
- **Storage.** Artifact Registry stores the image (a few hundred MB). Storage beyond the free 0.5 GB is a few cents a month; delete old images in the console if you redeploy often.
- **Abuse.** With max-instances 1 and the request caps, one instance busy around the clock would exceed the free allowance (~2.6 M vCPU-s/month). The budget alert is there to catch that.

## Not supported

- **Linux ARM hosts** (e.g. Oracle's free Ampere VMs, Graviton): NGSolve 6.2.2608 has no Linux aarch64 wheel. Build for `linux/amd64`.
- **Scale-out.** The FE cache is per instance and in memory; more than one instance works but does not share solves.
