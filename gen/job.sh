#!/bin/bash
# Sends the generative pass to the cluster and fetches it back, through the helper named in runtimes.local.json
# (prep/README.md, Runtimes; the fake helper tools/test_cluster_helper.sh for a dry run). From the checkout root:
#   gen/job.sh send     the run's copy (gen/ and data/out/p033-inputs/) in data/out/p033-job/, synced; submits the job
#   gen/job.sh test     fetches the small test's frames and timing into data/out/p033-outputs/test/
#   gen/job.sh fetch <job id>   fetches the job's log and every output into data/out/p033-outputs/
set -euo pipefail
NAME=p033-generative-finishing-pass
HELPER=$(python3 -c "import json, os; h = json.load(open('runtimes.local.json'))['cluster']['helper']; print(os.path.normpath(os.path.expanduser(h)))")
case "$1" in
send)
    rm -rf data/out/p033-job && mkdir -p data/out/p033-job/data/out
    cp -r gen data/out/p033-job/ && cp -r data/out/p033-inputs data/out/p033-job/data/out/
    "$HELPER" sync $NAME data/out/p033-job
    "$HELPER" submit $NAME gen/harmonize.sbatch ;;
test) "$HELPER" fetch $NAME outputs/test data/out/p033-outputs ;;
fetch)
    "$HELPER" fetch $NAME outputs/. data/out/p033-outputs
    "$HELPER" fetch $NAME "gen/harmonize-$2.out" data/out/p033-outputs || echo "no log gen/harmonize-$2.out" ;;
*) sed -n 2,7p "$0"; exit 1 ;;
esac
