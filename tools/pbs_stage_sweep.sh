#!/bin/zsh
#PBS -l select=2:ncpus=64
#PBS -l walltime=1:00:00
#PBS -l filesystems=home:flare
#PBS -q debug
#PBS -N aegis_stage_sweep
#PBS -j oe
# Time weight staging at several stage_streams values (tools/stage_sweep.py), then optionally
# launch the config once, so the staged copy is shown to serve. Submit from the repo root:
#   qsub -A <project> [-v CONFIG=<yaml>,STREAMS=4,8,2,LAUNCH=1,AEGIS_PY=<python>] tools/pbs_stage_sweep.sh
# AEGIS_PY is a python with Aegis's dependencies (default python3); this checkout's src/ is put
# first on PYTHONPATH, so its aegis runs. LAUNCH=1 (default) runs `aegis launch` with the config
# after the sweep, lists /v1/models on every endpoint and shuts the endpoints down.
# Results: local_runs/stage_sweep/<jobid>/ (sweep.jsonl, sweep.log, launch.log).
REPO=${PBS_O_WORKDIR:-${0:A:h:h}}
# Relative CONFIG and AEGIS_PY paths are relative to where the job was submitted,
# so make them absolute before the cd below (a bare command name, e.g. python3, stays).
SUBMITTED=${PBS_O_WORKDIR:-$PWD}
CONFIG=${CONFIG:-$REPO/configs/ergo.yaml}
[[ $CONFIG == /* ]] || CONFIG=$SUBMITTED/$CONFIG
PY=${AEGIS_PY:-python3}
if [[ $PY == */* && $PY != /* ]]; then PY=$SUBMITTED/$PY; fi
OUT=$REPO/local_runs/stage_sweep/${PBS_JOBID%%.*}
mkdir -p $OUT && cd $OUT
# A non-login zsh has no Aurora modules: mpiexec and mpicc come with the frameworks module.
. /etc/zsh.zshrc.local 2>/dev/null || . /etc/profile
module load ${FRAMEWORKS_MODULE:-frameworks}
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}
echo "### sweep $(date +%T): $CONFIG, stage_streams ${STREAMS:-4,8,2}, $(sort -u $PBS_NODEFILE | wc -l) node(s)"
$PY -c 'import aegis; print("aegis from", aegis.__file__)'
$PY $REPO/tools/stage_sweep.py --config $CONFIG --streams ${STREAMS:-4,8,2} --out $OUT/sweep.jsonl \
    > $OUT/sweep.log 2>&1
rc=$?
grep -E "^SWEEP|Weight staging complete:|failed" $OUT/sweep.log
echo "sweep exit=$rc"
(( rc )) && exit 1
if [[ ${LAUNCH:-1} == 1 ]]; then
  echo "### aegis launch $(date +%T)"
  $PY -m aegis launch --config $CONFIG --endpoints-file $OUT/endpoints.txt -v > $OUT/launch.log 2>&1
  rc=$?
  grep -E "Staging weights:|Weight staging complete:|healthy|Error" $OUT/launch.log | grep -v "not ready" | head -20
  echo "aegis launch exit=$rc"
  fails=$(( rc != 0 ))
  for EP in ${(f)"$(grep . $OUT/endpoints.txt 2>/dev/null)"}; do
    if curl -sf --noproxy '*' -m 30 http://$EP/v1/models > $OUT/models_${EP//[:\/]/_}.json; then
      echo "$EP /v1/models: $(head -c 120 $OUT/models_${EP//[:\/]/_}.json)"
    else
      echo "$EP /v1/models FAILED"; fails=$((fails + 1))
    fi
  done
  [[ -s $OUT/endpoints.txt ]] || fails=$((fails + 1))
  $PY -m aegis shutdown --endpoints-file $OUT/endpoints.txt > $OUT/shutdown.log 2>&1
  (( fails )) && { echo "### JOB FAILED ($fails)"; exit 1; }
fi
echo "### JOB DONE $(date +%T)"
