# Two independent Windows workers

From the controller project directory in the PowerShell session authenticated to the private DINO share:

    .\scripts\train\worker\deploy_worker.ps1 -Package .\runs\packages\PhytoSim-Bench-02

On DINO, run the following in local PowerShell. This sets up a fresh user-local environment, checks CUDA, records hardware and runs a bounded real-data vision probe at three batch sizes. Setup requires Internet access to the Python and PyTorch package repositories or preinstalled matching packages. Windows App Installer (winget) is required only if Python 3.11 is missing.

    & 'C:\PhytoSim_Worker\PhytoSim-Bench-02\scripts\train\worker\setup_worker.ps1'

Use the same deployment script with -Destination E:\ for a USB drive. Copy the resulting release directory to C:\PhytoSim_Worker before launching. The setup launcher verifies every inventory hash. Robocopy uses restartable mode and bounded retries. After a disconnect, reissue deployment to the same release. Each laptop trains from its own local disk. Leave its PowerShell process running; closing Codex or disconnecting the network has no effect on a local console job. After reboot, run the training launcher again to restore at the last completed epoch. Leave local Windows execution policy and SMB access controls in place.

After the producer confirms an immutable final snapshot, run from the controller:

    .\.venv\Scripts\python scripts/train/package_worker.py --final-snapshot --output runs/packages/PhytoSim-Final-01
    .\scripts\train\worker\deploy_worker.ps1 -Package .\runs\packages\PhytoSim-Final-01

Then on DINO:

    & 'C:\PhytoSim_Worker\PhytoSim-Final-01\scripts\train\worker\setup_worker.ps1'
    & 'C:\PhytoSim_Worker\PhytoSim-Final-01\scripts\train\worker\train_vision.ps1'

The training launcher rejects the benchmark snapshot. It checks the transfer inventory, runs from a content-validated local manifest, uses its own GPU's measured batch size and accumulation, and evaluates the best checkpoint. Allocate a different release name for every new freeze.

On the controller, pull verified results and inspect telemetry from separate PowerShell windows:

    .\scripts\train\worker\export_results.ps1 -Watch -Remote '\\10.207.221.100\PhytoSim\PhytoSim-Final-01\runs\DINO\vision' -Destination '.\runs\received\DINO\Final-01'
    .\scripts\train\worker\monitor_training.ps1 -Run '\\10.207.221.100\PhytoSim\PhytoSim-Final-01\runs\DINO\vision'

The collector retries every 15 seconds. Transfers publish only after hash verification. Local runs continue while the controller is offline. GPU readings update every five seconds during training. Accuracy is cumulative fused-classifier accuracy for the current split. ETA covers the split; a run projection appears after the first epoch. Epoch metrics include validation accuracy and severity coverage. Benchmark outputs are hardware.json and probe.json.

For the 4050, from the controller project directory, use the same immutable ID across both AKM stages. Omit -Train for a bounded preflight. Freeze the producer text splits before issuing -Train; the adapter snapshots the corpus and the trainer binds checkpoints to its digest.

    .\scripts\train\worker\train_akm.ps1 -Stage pretrain -SnapshotId final01 -Train
    .\scripts\train\worker\train_akm.ps1 -Stage sft -SnapshotId final01 -Train

Keep a dedicated run directory for each release and machine. The GPU probes define local settings. Neither laptop depends on a network-mounted environment, a remote GPU or distributed training.

## Offline recovery for DINO

For the existing Windows x64 CPython 3.11 worker, run deploy_offline.ps1 in the controller PowerShell session authenticated to the DINO share after runs/offline-cu121/SHA256.json is published. Robocopy uses restartable mode, then checks the copied files against the controller inventory. For USB, pass -Destination E:\ and copy the offline-cu121 folder next to the local worker release on DINO.

    .\scripts\train\worker\deploy_offline.ps1

On DINO, resume the existing installation:

    & 'C:\PhytoSim_Worker\offline-cu121\resume_worker.ps1'

The launcher locates the newest worker release that already has a virtual environment. To choose a specific release, pass -ReleaseRoot 'C:\PhytoSim_Worker\PhytoSim-Bench-02'. Installation uses the hash-locked wheelhouse and pip --no-index. A rerun checks for incomplete installed files and reuses completed distributions. The original benchmark release and its signed-off file inventory can remain in place. Successful CUDA execution writes runs/<machine>/vision/cuda-installation.json in the worker release before the bounded benchmark starts. The resume command can be invoked again after interruption.

To build a new wheelhouse under the shared controller Python, run scripts/train/offline_wheels.py with an output directory. The build checks the actual user pip HTTP/wheel cache, uses official wheel metadata and SHA-256, and resumes the large torch download from persisted byte ranges. seal_offline.ps1 publishes the final worker update after local testing.
