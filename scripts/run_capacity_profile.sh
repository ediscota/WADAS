#!/usr/bin/env bash
# Description: Measure how many classifications per second every GPU really sustains, and what its
# exporter reads meanwhile, for the unified scheduler (the "d" and "r" of its profile).
#
# The time of one classification alone (run_steady_profile.sh) does not say it: it grows with the
# animals in the frame and with the models that share the GPU. Each run pins the classification on
# one GPU and the detection on the NPU of another node, with a number of 1 frame/s streams around
# the point where the GPU stops keeping up. The streams start 1.37 s apart, so that their frames
# do not all arrive at the same instant. Meanwhile the exporters are sampled every 2 s.
#
# Run it on the Ray head node with nothing else running, in the background:
#   nohup bash scripts/run_capacity_profile.sh > ~/capacity.log 2>&1 < /dev/null &
#
# Run ids: <PREFIX>_<node>, results in ~/wadas_results; samples in <PREFIX>_samples.csv there.

set -u
cd "$(dirname "$0")/.." || exit 1

PREFIX="${PREFIX:-cap}"
WINDOW="${WINDOW:-60}"
DETECTION_MODEL="${DETECTION_MODEL:-MDV6b-yolov9c}"
CLASSIFICATION_MODEL="${CLASSIFICATION_MODEL:-DFv1.4}"
# classification node, NPU node of the detection, numbers of streams
PLAN="${PLAN:-wadas5/wadas2/2,3,4 wadas3/wadas2/2,3,4 wadas4/wadas2/2,3,4 \
wadas2/wadas1/6,8,10 wadas1/wadas2/8,10,12,14}"

source .venv/bin/activate
export PYTHONPATH="${PYTHONPATH:-}:$PWD"
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export OPENCL_VENDOR_PATH=/etc/OpenCL/vendors

SAMPLES=~/wadas_results/${PREFIX}_samples.csv
python - > "$SAMPLES" <<'PY' &
import re, time, urllib.request
import ray
ray.init(address="auto", logging_level="ERROR")
nodes = [(n["NodeManagerHostname"], n["NodeManagerAddress"], n["Resources"]) for n in ray.nodes() if n["Alive"]]
ray.shutdown()
print("t,node,metric,value", flush=True)
while True:
    for host, ip, resources in nodes:
        for port, need in ((8000, "NPU"), (8002, "GPU")):
            if not resources.get(need):
                continue
            try:
                text = urllib.request.urlopen(f"http://{ip}:{port}/metrics", timeout=2).read().decode()
            except OSError:
                continue
            for name, value in re.findall(r"^((?:npu|gpu)_\w+)\{[^}]*\} (\S+)", text, re.M):
                print(f"{time.time():.2f},{host},{name},{value}", flush=True)
    time.sleep(2)
PY
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

for item in $PLAN; do
  IFS=/ read -r node npu steps <<< "$item"
  echo "=== $(date +%H:%M:%S) ${PREFIX}_$node"
  python scripts/run_stress.py --use-case PINNED \
    --scheduler-params "{\"detection\": \"$npu:NPU\", \"classification\": \"$node:GPU\"}" \
    --steps "$steps" --stagger 1.37 --warmup 20 --window "$WINDOW" --extra-steps 9 \
    --measure-energy --detection-model "$DETECTION_MODEL" \
    --classification-model "$CLASSIFICATION_MODEL" --run-id "${PREFIX}_$node"
done
echo SERIES_DONE
