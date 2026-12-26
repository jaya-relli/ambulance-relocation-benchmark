export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; E=experiments; P=python
$P $E/e6b.py dep sf 4 > $E/e6_dep_sf.txt 2>&1 && $P $E/e6r.py 4 > $E/e6r.txt 2>&1; echo finished
