#!/bin/bash
# IN-LOOP ROUND 1, stage 4b (owner H1): see stage4.sh (one 60-epoch fit; 4a = epochs 0..19 best checkpoint, 4b = resumed to 60).
exec bash "$(dirname "$0")/stage4.sh" b
