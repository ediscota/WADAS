#!/usr/bin/env bash
# Description: Compare the unified scheduler with the schedulers already tried, on the
# continuous-stream stress test (scripts/run_stress.py): a ramp of streams at 1 frame/s, each with
# its own pipeline placed once, until the cluster stops being able to sustain them.
#
# Configurations (CONFIGS chooses a subset; the first four are the ones shown to Intel, run again
# in the same series so that a drift of the machines does not favour one):
#   monorig     Resource-Aware, original (MONITORING)
#   monenergy   Resource-Aware on the energy profile, with the pending-placement penalty
#   actpend     Performance-Aware with the pending-placement penalty (ACTUATOR)
#   critenergy  Trade-Off on the energy profile, with the pending-placement penalty (CRITICAL)
#   unimon      unified scheduler, MONITORING weights (time 0.3, energy 1)
#   uniact      unified scheduler, ACTUATOR weights (time 1, energy 0)
#   unicrit     unified scheduler, CRITICAL weights (time 1, energy 1)
# The unified scheduler reads the steady-state profile (scripts/steady_profile_mdv6b_dfv14.json),
# the others the per-task energy profile they used before (PROFILE).
#
# Run it on the Ray head node with the cluster and the exporters (including the power
# exporter) up, in the background so that it survives the end of the ssh session:
#
#   setsid bash scripts/run_unified_stress.sh > /tmp/unified_stress.log 2>&1 < /dev/null &
#
# Run ids: <PREFIX>_<config>_<rep>, results in ~/wadas_results. Repetitions alternate the order
# of the configurations. REPS, STEPS and CONFIGS choose the size; a quick check of the setup:
#
#   CONFIGS=unimon STEPS=1,2 PREFIX=check bash scripts/run_unified_stress.sh
#
# Duration: a ramp is about 3.5 minutes per step, 10 to 11 steps for the schedulers that reach
# the limit (about 40 minutes), fewer for the ones that stop early; the seven configurations take
# about 4 hours per repetition.

set -u
cd "$(dirname "$0")/.." || exit 1

PREFIX="${PREFIX:-st9}"
REPS="${REPS:-1}"
STEPS="${STEPS:-1,2,4,6,8,12,16,20,24,28,32}"
CONFIGS="${CONFIGS:-monorig monenergy actpend critenergy unimon uniact unicrit}"
DETECTION_MODEL="${DETECTION_MODEL:-MDV6b-yolov9c}"
CLASSIFICATION_MODEL="${CLASSIFICATION_MODEL:-DFv1.4}"
PROFILE="${PROFILE:-scripts/energy_profile_mdv6b_dfv14.json}"

source .venv/bin/activate
export PYTHONPATH="${PYTHONPATH:-}:$PWD"
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export OPENCL_VENDOR_PATH=/etc/OpenCL/vendors

ENERGY="{\"energy_profile\": \"$PROFILE\", \"pending_penalty\": 5}"
UNIFIED='{"scheduler": "unified"}'

# Stop now, not after an hour of the series, if the unified scheduler cannot load its profile
python -c "
from wadas.ai.schedulers import DEFAULT_STEADY_PROFILE, load_steady_profile
profile = load_steady_profile(DEFAULT_STEADY_PROFILE)
print('steady profile:', len(profile), 'devices')
" || { echo "Cannot load the steady-state profile"; exit 1; }

run() {  # run <config> <rep> <use case> <scheduler params>
  echo "=== $(date +%H:%M:%S) $PREFIX $1 rep $2"
  python scripts/run_stress.py --use-case "$3" --scheduler-params "$4" --steps "$STEPS" \
    --measure-energy --detection-model "$DETECTION_MODEL" \
    --classification-model "$CLASSIFICATION_MODEL" --run-id "${PREFIX}_$1_$2"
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
      monorig) run monorig "$rep" MONITORING '{}' ;;
      monenergy) run monenergy "$rep" MONITORING "$ENERGY" ;;
      actpend) run actpend "$rep" ACTUATOR '{"pending_penalty": 0.05}' ;;
      critenergy) run critenergy "$rep" CRITICAL "$ENERGY" ;;
      unimon) run unimon "$rep" MONITORING "$UNIFIED" ;;
      uniact) run uniact "$rep" ACTUATOR "$UNIFIED" ;;
      unicrit) run unicrit "$rep" CRITICAL "$UNIFIED" ;;
      *) echo "Unknown configuration: $config"; exit 1 ;;
    esac
  done
done
echo SERIES_DONE
