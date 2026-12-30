#!/bin/bash
# Example batch-job wrapper. Replace every <PLACEHOLDER> with the values of your own
# cluster and job scheduler, then submit it with your scheduler's own command.
#JOB -N magmom_pipeline
#JOB -A <YOUR_ALLOCATION>
#JOB -Q <YOUR_QUEUE>
#JOB -R select=1:ncpus=<N_CPUS>:mem=<MEMORY>
#JOB -T <HH:MM:SS>
set -euo pipefail
cd "<PATH_TO_THIS_REPOSITORY>"
source <PATH_TO_YOUR_PYTHON_ENVIRONMENT>/bin/activate
bash run_all.sh
