#!/bin/bash
# stage5b.sh -- in-loop round 1, stage 5b (after stage4b/DONE.json): see stage5_run.sh
exec bash "$(dirname "$0")/stage5_run.sh" b
