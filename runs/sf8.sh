#!/usr/bin/env bash
# sf8 (prepared 2026-12-03, start after sf7's lr-3e-5 check): obs v3 = v2 + 48 body-relative positions (each
# player's parts and the ball relative to its torso; Cyprien's idea: less arithmetic for the network).
# The input size changes, so it trains from scratch, in duel self-play: a fresh agent facing only sf7's strong
# frozen pool would lose nearly every game and learn little. Everything else is sf7's: 2 policies, GRU, clock,
# random modifiers, 1000-step points, lr 1e-4, 2 epochs. Compare with sf7 at equal samples, then switch to
# frozen opponents (v2 snapshots still work in a v3 env: they keep the first features of each frame).
# 2026-12-12: plateaued (+74, +51, then +7 per ~500M samples; champion p0 at 995M). Resumed with the entropy
# bonus raised 0.003 -> 0.01 (the agents are nearly deterministic), judged against the 995M champion.
# 2026-12-14: the entropy bonus didn't help either (+21 / +1 over the 995M champion after +500M). Switched to
# frozen opponents (like sf7): each game pits the learner against a fixed snapshot from sf8's own pools (newest
# half, --opponent_recent_frac 0.5) or the champion pool. Duels can cycle; a fixed, diverse pool can't.
#
# This script starts a supervisor that keeps the run alive for days while leaving RAM to Cyprien:
#   - stops training when available RAM drops below 3.5 GB (kills the process group, so memory is freed)
#   - restarts it (resuming from the latest checkpoints) once more than 8 GB is available, with as many workers
#     (≤ 10) as fit above the 3.5 GB floor, so it doesn't stop/start in a loop
#   - keeps the exporter (Elo pools every 30 min) running
# Log: runs/sf/sf1.supervisor.log. Stop everything: kill the supervisor, then the training process group.
set -euo pipefail
cd "$(dirname "$0")/.."
EXP=sf8
mkdir -p runs/sf

cat > runs/sf/$EXP.supervise.sh <<SUP
#!/usr/bin/env bash
cd "$(pwd)"
train_pid() { ps -eo pid,args | awk '/[t]rain_sf\.py --experiment $EXP / && !/zsh|bash/ {print \$1}' | head -1; }
start() {  # \$1 = number of workers
  (setsid nohup .venv-sf/bin/python examples/train_sf.py --experiment $EXP --num_workers \$1 --num_envs_per_worker 2 \\
    --num_policies 2 --switch_cost 0 --shaping 0.02 --anneal_env_steps 4000000 --draw_penalty 0.6 --use_rnn True --rnn_type gru --rnn_size 256 --recurrence 64 --time_feature True --learning_rate 0.0001 --obs_version v3 --exploration_loss_coeff 0.01 --opponent_pool runs/sf/sf8/pool_p0,runs/sf/sf8/pool_p1,runs/sf/champion_pool --max_episode_steps 1000 --num_epochs 2 --modifiers random --modifier_feature True \\
    >> runs/sf/$EXP.log 2>&1 < /dev/null &)
}
while true; do
  if ! ps -eo args | grep -q "[e]xport_sf.py runs/sf/$EXP "; then
    (setsid nohup .venv-sf/bin/python scripts/export_sf.py runs/sf/$EXP --every 1800 >> runs/sf/$EXP.export.log 2>&1 < /dev/null &)
  fi
  avail=\$(awk '/MemAvailable/ {print int(\$2/1024)}' /proc/meminfo)
  pid=\$(train_pid)
  if [[ -n "\$pid" ]] && (( avail < 3500 )); then
    kill -- -"\$(ps -o pgid= -p "\$pid" | tr -d ' ')"
    echo "\$(date '+%F %H:%M') stopped: \${avail} MB available"
    sleep 60
  elif [[ -n "\$pid" ]]; then
    # Grow a running run when RAM frees up (it only ever shrank before): restart it bigger once at least 4 more
    # workers fit with 1 GB to spare above the floor. Resumes from checkpoints; costs about a minute.
    cur=\$(ps -o args= -p "\$pid" | grep -o -- '--num_workers [0-9]*' | awk '{print \$2}')
    extra=\$(( (avail - 3500 - 1000) / 700 ))
    if [[ -n "\$cur" ]] && (( extra >= 4 && cur < 14 )); then
      kill -INT "\$pid"; for _ in \$(seq 20); do kill -0 "\$pid" 2>/dev/null || break; sleep 3; done
      kill -- -"\$(ps -o pgid= -p "\$pid" | tr -d ' ')" 2>/dev/null
      echo "\$(date '+%F %H:%M') upsizing from \$cur workers: \${avail} MB available"
      sleep 15
      continue
    fi
  elif [[ -z "\$pid" ]] && (( avail > 7900 )); then
    # Measured: ~1.8 GB for the learners + ~0.55 GB per worker (2 games). Pick a size that stays above the
    # 3.5 GB floor with ~0.7 GB to spare, otherwise it gets stopped again right away (stop/start thrashing).
    # sf2 (GRU, 2 policies since day 6) has ~3 GB of fixed overhead (learners ~0.9 GB each, inference workers
    # ~0.55 GB each) plus ~0.45 GB per worker. Only start when >= 4 workers fit above the 3.5 GB floor:
    # smaller runs barely train and just thrash between stop and start.
    workers=\$(( (avail - 3500 - 3000 - 500) / 700 )); (( workers > 14 )) && workers=14
    if (( workers < 2 )); then sleep 30; continue; fi  # small runs are slow, but better than idle
    start \$workers
    echo "\$(date '+%F %H:%M') started with \$workers workers: \${avail} MB available"
    sleep 120
  fi
  sleep 30
done
SUP
chmod +x runs/sf/$EXP.supervise.sh
# (pgrep, not `ps | grep -q`: with pipefail, grep -q's early exit makes the pipeline fail)
if pgrep -f "^bash runs/sf/$EXP.supervise.sh" > /dev/null; then echo "supervisor already running"; exit 0; fi
(setsid nohup runs/sf/$EXP.supervise.sh >> runs/sf/$EXP.supervisor.log 2>&1 < /dev/null &)
echo "supervisor started (log runs/sf/$EXP.supervisor.log)"
