#!/usr/bin/env bash
# K7 revision 1: every measurement run, one after the other (one single-process run at a time).
#   all_runs.sh BASE SCRATCH
set -u
BASE=$1; S=$2; HERE="$(cd "$(dirname "$0")" && pwd)"
"$HERE/install_proto.sh" "$BASE" "$S/hpG" G1,G3 > /dev/null          # the plugin; the library with G-1 and G-3 only
"$HERE/install_proto.sh" "$BASE" "$S/hpL" > /dev/null                # the plugin; every library change of the design
"$HERE/b1_runs.sh" "$S/hpG" "$S/out_b1"
"$HERE/m1_runs.sh" "$S/hpG" "$S/out_m1"
"$HERE/run_plugin_matrix.sh" "$S/hpG" "$S/out_census_on" on               # the default, on the library + G-1
"$HERE/run_plugin_matrix.sh" "$S/hpL" "$S/out_lib_off" off                # the library changes, without the default
echo ALLDONE > "$S/ALLDONE"
