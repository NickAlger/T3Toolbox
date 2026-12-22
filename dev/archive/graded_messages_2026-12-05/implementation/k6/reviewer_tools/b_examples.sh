#!/bin/bash
# K6, build reviewer (Claude), 2026-12-04: the six examples part T converts, run on two frozen trees one after the
# other (serially), stdout+stderr kept per tree; then a diff with the seconds masked. Detached; prints the PID.
#     b_examples.sh TREE_A TREE_B OUTDIR
A=$1; B=$2; OUT=$3
PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
EX="fit_hilbert_from_apply_derivatives fit_hilbert_from_apply_derivatives_flat fit_hilbert_from_apply_derivatives_topt
fit_hilbert_uniform_probe_derivatives_newton_cg fit_probe_display fit_shared_factors_jetted_probes"
mkdir -p "$OUT"
nohup bash -c "for t in A B; do T=\$( [ \$t = A ] && echo '$A' || echo '$B'); for e in $(echo $EX); do \
  cd \$T && PYTHONPATH=\$T timeout 1200 '$PY' -B examples/\$e.py > '$OUT'/\$t.\$e.txt 2>&1; echo rc=\$? >> '$OUT'/\$t.\$e.txt; done; done; \
  for e in $(echo $EX); do \
    sed -E 's/[0-9]+\.[0-9]+ ?s\b/<s>/g; s/[0-9.]+ ?(seconds|sec|ms)\b/<s>/g' '$OUT'/A.\$e.txt > '$OUT'/A.\$e.masked; \
    sed -E 's/[0-9]+\.[0-9]+ ?s\b/<s>/g; s/[0-9.]+ ?(seconds|sec|ms)\b/<s>/g' '$OUT'/B.\$e.txt > '$OUT'/B.\$e.masked; \
    if cmp -s '$OUT'/A.\$e.txt '$OUT'/B.\$e.txt; then echo \"\$e BYTE-SAME\"; elif cmp -s '$OUT'/A.\$e.masked '$OUT'/B.\$e.masked; \
    then echo \"\$e SAME-BUT-SECONDS\"; else echo \"\$e DIFFER\"; fi; done > '$OUT'/summary.txt" > /dev/null 2>&1 &
echo $!
