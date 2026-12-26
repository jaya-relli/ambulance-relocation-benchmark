# reruns of the response-time experiments; run from repo/
export OMP_NUM_THREADS=1; PY=python; X=experiments
for c in sf si; do $PY $X/e10.py tune $c 6 > $X/rt_tune_$c.txt 2>&1; $PY $X/e10.py tunefix $c 6 > $X/rt_tunefix_$c.txt 2>&1; done
for c in sf si; do for m in main lhs fleet; do $PY $X/e10.py $m $c 6 > $X/rt_${m}_$c.txt 2>&1; done; done
$PY $X/e10.py epoch sf 6 > $X/rt_epoch_sf.txt 2>&1; $PY $X/e12_dep.py 6 > $X/e12.txt 2>&1; $PY $X/e14_si.py 6 > $X/e14.txt 2>&1
$PY $X/e11_enc.py city 4 > $X/e11_city.txt 2>&1; echo finished
