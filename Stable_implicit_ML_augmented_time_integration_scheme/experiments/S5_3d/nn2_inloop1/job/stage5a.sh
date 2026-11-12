#!/bin/bash
# stage5a.sh -- in-loop round 1, stage 5a (after stage4a/DONE.json): see stage5_run.sh
exec bash "$(dirname "$0")/stage5_run.sh" a
