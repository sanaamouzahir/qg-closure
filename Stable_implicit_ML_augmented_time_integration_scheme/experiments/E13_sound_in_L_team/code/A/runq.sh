#!/usr/bin/env bash
# PART_A job queue (v2): acquires ONE heavy3 slot per batch (tag A_batch) and runs queue items inside it for up to
# BATCH_S seconds (code/A/runq_inner.sh), then releases and re-queues (FIFO fairness).  Stops when queue.stop exists
# and the queue is empty.
E13="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$E13/code/A"
touch queue.txt queue.done
while true; do
  line=$(grep -vxF -f queue.done queue.txt | grep -v '^#' | grep -v '^$' | head -1)
  if [ -z "$line" ]; then [ -f queue.stop ] && break; sleep 20; continue; fi
  bash "$E13/code/tools/heavy3.sh" A_batch bash "$E13/code/A/runq_inner.sh"
done
