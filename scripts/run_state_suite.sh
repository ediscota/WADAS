#!/usr/bin/env bash
# Description: Compare the two sources of information of the cost scheduler of the dispatcher
# prototype: "static" (the work in flight counted by the dispatcher, at the seconds per item of
# the steady-state profile) and "live" (the utilisation of the devices read from the exporters
# every second). Same policy, same weights, same tests; only the source of the wait changes.
#   B  photo cameras 17, 32, 48 (the park, then the limit), 180 s measured per step;
#   C  photo + video cameras 5+5 and 10+10 (the case of the mail, then twice), 300 s per step.
# Weights of MONITORING (energy first) and of ACTUATOR (time only: where the wait matters most).
#
# Run it on the Ray head node with the cluster and the exporters (including the power
# exporter) up, in the background:
#
#   setsid bash scripts/run_state_suite.sh > /tmp/state_suite.log 2>&1 < /dev/null &
#
# Run ids: <PREFIX>_<config>_<B|C>_<rep>. Repetitions alternate the order of the configurations.
# CONFIGS, TESTS and REPS choose a subset.

set -u
cd "$(dirname "$0")/.." || exit 1

PREFIX="${PREFIX:-st8}"
CONFIGS="${CONFIGS:-monstatic monlive actstatic actlive}"
TESTS="${TESTS:-B C}"
REPS="${REPS:-1}"
STEPS_B="${STEPS_B:-17+0,32+0,48+0}"
STEPS_C="${STEPS_C:-5+5,10+10}"
DETECTION_MODEL="${DETECTION_MODEL:-MDV6b-yolov9c}"
CLASSIFICATION_MODEL="${CLASSIFICATION_MODEL:-DFv1.4}"

source .venv/bin/activate
export PYTHONPATH="${PYTHONPATH:-}:$PWD"
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export OPENCL_VENDOR_PATH=/etc/OpenCL/vendors

run() {  # run <config> <rep> <use case> <state>
  for test in $TESTS; do
    case "$test" in
      B) steps="$STEPS_B"; window=180 ;;
      C) steps="$STEPS_C"; window=300 ;;
      *) echo "Unknown test: $test"; exit 1 ;;
    esac
    echo "=== $(date +%H:%M:%S) $PREFIX $1 test $test rep $2"
    python scripts/run_camera_test.py --use-case "$3" --dispatcher cost --state "$4" \
      --steps "$steps" --window "$window" --measure-energy \
      --detection-model "$DETECTION_MODEL" --classification-model "$CLASSIFICATION_MODEL" \
      --run-id "${PREFIX}_$1_${test}_$2"
  done
}

for rep in $(seq 1 "$REPS"); do
  if [ $((rep % 2)) -eq 1 ]; then
    configs="$CONFIGS"
  else
    configs=""
    for c in $CONFIGS; do configs="$c $configs"; done
  fi
  for config in $configs; do
    case "$config" in
      monstatic) run monstatic "$rep" MONITORING static ;;
      monlive) run monlive "$rep" MONITORING live ;;
      actstatic) run actstatic "$rep" ACTUATOR static ;;
      actlive) run actlive "$rep" ACTUATOR live ;;
      *) echo "Unknown configuration: $config"; exit 1 ;;
    esac
  done
done
echo SERIES_DONE
