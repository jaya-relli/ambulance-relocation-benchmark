export OMP_NUM_THREADS=1 PYTHONPATH=experiments
for s in ro1 ro2 ro3 ro4 inv val2; do python experiments/$s.py; done
python experiments/recover.py syn 0; python experiments/recover.py yr 0; python experiments/recover_real.py
python experiments/pol2.py opt 5; python experiments/pol2.py tune 5
python experiments/pol2_rob2.py check; python experiments/pol2_test.py main 6; python experiments/pol2_years.py 6; python experiments/pol2_rob2.py run 6; python experiments/pol2_test.py rob 6
python experiments/decomp.py; python experiments/gen_tab_meas.py
