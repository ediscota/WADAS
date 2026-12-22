#!/usr/bin/env bash
# Description: Compare the unified scheduler with the three original ones on the continuous-stream
# stress test (scripts/run_stress.py): a ramp of streams at 1 frame/s, each with its own pipeline
# placed once, until the cluster stops being able to sustain them.
#
# The comparison must be between schedulers, not between profiles or between rules about the NPU.
# So the original schedulers are run in two forms:
#   - as they were (monorig, actpend): no profile, the NPU takes one task at a time;
#   - at their best (monsteady, actsteady, critsteady): the same steady-state profile as the
#     unified scheduler, the NPU shared between detections, and the pending-placement penalty at
#     the same fraction of the item cost as in the setting of the first campaign (5 J on a task of
#     16.7 J: 30 %, so 0.15 J on an item of 0.5 J and 0.02 s on an item of 0.06 s).
#
# Configurations (CONFIGS chooses a subset):
#   monorig     Resource-Aware, original (MONITORING)
#   actpend     Performance-Aware with the pending-placement penalty (ACTUATOR)
#   monsteady   Resource-Aware on the steady-state energy, NPU shared
#   actsteady   Performance-Aware on the steady-state time, NPU shared
#   critsteady  Trade-Off on steady-state energy x time, NPU shared
#   unimon      unified scheduler, MONITORING weights (time 0.3, energy 1)
#   uniact      unified scheduler, ACTUATOR weights (time 1, energy 0)
#   unicrit     unified scheduler, CRITICAL weights (time 1, energy 1)
#   unimonlive, uniactlive, unicritlive
#               the same three, with the load of every device read from the utilisation
#               exporters instead of counted from the models placed on it (state "live"): same
#               policy and weights, only the source of the load changes. The joules always come
#               from the profile. The device of a stream is chosen once, so a model just placed
#               does not show in the readings yet.
# Two more reproduce what was shown to Intel, with the profile of one whole task and one task
# per NPU (not in the default list): monenergy, critenergy.
#
# Run it on the Ray head node with the cluster and the exporters (including the power
# exporter) up, in the background so that it survives the end of the ssh session:
#
#   REPS=3 setsid bash scripts/run_unified_stress.sh > /tmp/unified_stress.log 2>&1 < /dev/null &
#
# Run ids: <PREFIX>_<config>_<rep>, results in ~/wadas_results. Repetitions alternate the order
# of the configurations. REPS, STEPS and CONFIGS choose the size; a quick check of the setup:
#
#   CONFIGS="unimon monsteady" STEPS=2,4 PREFIX=check bash scripts/run_unified_stress.sh
#
# Duration: a ramp is about 3.5 minutes per step, 9 steps for the schedulers that reach the limit
# (about 30 minutes), fewer for the ones that stop early: the eleven configurations take about
# 5 hours per repetition.

set -u
cd "$(dirname "$0")/.." || exit 1

PREFIX="${PREFIX:-st10}"
REPS="${REPS:-1}"
STEPS="${STEPS:-2,4,8,12,16,20,24,28,32}"
DEFAULT_CONFIGS="monorig actpend monsteady actsteady critsteady unimon uniact unicrit"
DEFAULT_CONFIGS="$DEFAULT_CONFIGS unimonlive uniactlive unicritlive"
CONFIGS="${CONFIGS:-$DEFAULT_CONFIGS}"
DETECTION_MODEL="${DETECTION_MODEL:-MDV6b-yolov9c}"
CLASSIFICATION_MODEL="${CLASSIFICATION_MODEL:-DFv1.4}"
PROFILE="${PROFILE:-scripts/energy_profile_mdv6b_dfv14.json}"
STEADY_ORIGINAL="${STEADY_ORIGINAL:-scripts/energy_profile_steady_mdv6b_dfv14.json}"
PENALTY_J="${PENALTY_J:-0.15}"
PENALTY_S="${PENALTY_S:-0.02}"

source .venv/bin/activate
export PYTHONPATH="${PYTHONPATH:-}:$PWD"
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export OPENCL_VENDOR_PATH=/etc/OpenCL/vendors

PER_TASK="{\"energy_profile\": \"$PROFILE\", \"pending_penalty\": 5}"
MONSTEADY="{\"energy_profile\": \"$STEADY_ORIGINAL\", \"pending_penalty\": $PENALTY_J, \"npu_shared\": true}"
ACTSTEADY="{\"latency_profile\": \"$STEADY_ORIGINAL\", \"pending_penalty\": $PENALTY_S, \"npu_shared\": true}"
CRITSTEADY="{\"energy_profile\": \"$STEADY_ORIGINAL\", \"latency_profile\": \"$STEADY_ORIGINAL\", \"pending_penalty\": $PENALTY_S, \"npu_shared\": true}"
# Not the default profile of the unified scheduler, whose classification was corrected later: the
# original schedulers must read the same figures (STEADY_ORIGINAL is this file in their format).
UNIFIED_PROFILE="${UNIFIED_PROFILE:-scripts/steady_profile_mdv6b_dfv14.json}"
UNIFIED="{\"scheduler\": \"unified\", \"profile\": \"$UNIFIED_PROFILE\"}"
UNIFIED_LIVE="{\"scheduler\": \"unified\", \"state\": \"live\", \"profile\": \"$UNIFIED_PROFILE\"}"

# Stop now, not after an hour of the series, if a profile cannot be loaded
python -c "
from wadas.ai.schedulers import (
    load_energy_profile, load_latency_profile, load_steady_profile,
)
steady = load_steady_profile('$UNIFIED_PROFILE')
energy = load_energy_profile('$STEADY_ORIGINAL')
latency = load_latency_profile('$STEADY_ORIGINAL')
print('steady profile:', len(steady), 'devices; original format:', len(energy) - 1, 'and',
      len(latency), 'devices')
" || { echo "Cannot load the profiles"; exit 1; }

run() {  # run <config> <rep> <use case> <scheduler params>
  echo "=== $(date +%H:%M:%S) $PREFIX $1 rep $2"
  python scripts/run_stress.py --use-case "$3" --scheduler-params "$4" --steps "$STEPS" \
    --measure-energy --decision-log --detection-model "$DETECTION_MODEL" \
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
      actpend) run actpend "$rep" ACTUATOR '{"pending_penalty": 0.05}' ;;
      monsteady) run monsteady "$rep" MONITORING "$MONSTEADY" ;;
      actsteady) run actsteady "$rep" ACTUATOR "$ACTSTEADY" ;;
      critsteady) run critsteady "$rep" CRITICAL "$CRITSTEADY" ;;
      unimon) run unimon "$rep" MONITORING "$UNIFIED" ;;
      uniact) run uniact "$rep" ACTUATOR "$UNIFIED" ;;
      unicrit) run unicrit "$rep" CRITICAL "$UNIFIED" ;;
      unimonlive) run unimonlive "$rep" MONITORING "$UNIFIED_LIVE" ;;
      uniactlive) run uniactlive "$rep" ACTUATOR "$UNIFIED_LIVE" ;;
      unicritlive) run unicritlive "$rep" CRITICAL "$UNIFIED_LIVE" ;;
      monenergy) run monenergy "$rep" MONITORING "$PER_TASK" ;;
      critenergy) run critenergy "$rep" CRITICAL "$PER_TASK" ;;
      *) echo "Unknown configuration: $config"; exit 1 ;;
    esac
  done
done
echo SERIES_DONE
