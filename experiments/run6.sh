export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; E=experiments; P=python
for j in "main sf" "dep sf" "main si" "dep si" "epoch sf" "fleet sf" "fleet si" "lhs sf" "lhs si"; do set -- $j; [ -s $E/e6_$1_$2.txt ] && grep -q "jobs" $E/e6_$1_$2.txt && continue; $P $E/e6b.py $1 $2 4 > $E/e6_$1_$2.txt 2>&1; done; echo all-done
