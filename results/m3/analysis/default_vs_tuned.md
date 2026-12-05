| dataset | model | config | n_seeds | valid_MRR | test_MRR |
|---|---|---|---|---|---|
| citeseer | GAE | default | 10 | 6.70 ± 0.39 | 7.24 ± 0.69 |
| citeseer | GAE | hidden=16,out=8,lr=0.001,epochs=400,wd=0.0001 | 10 | 1.66 ± 0.03 | 1.81 ± 0.03 |
| citeseer | GAE | hidden=64,out=32,lr=0.01,epochs=400,wd=0.0001 | 10 | 1.81 ± 0.29 | 1.86 ± 0.52 |
| citeseer | VGAE | default | 10 | 4.63 ± 1.03 | 4.72 ± 0.86 |
| citeseer | VGAE | hidden=32,out=16,lr=0.01,epochs=200,wd=0.0001 | 10 | 1.69 ± 0.04 | 1.73 ± 0.03 |
| citeseer | VGAE | hidden=64,out=32,lr=0.01,epochs=400,wd=0.0001 | 10 | 1.81 ± 0.28 | 1.87 ± 0.44 |
| cora | GAE | default | 10 | 5.89 ± 0.43 | 5.69 ± 0.34 |
| cora | GAE | hidden=64,out=32,lr=0.01,epochs=400,wd=0.0001 | 10 | 3.21 ± 0.33 | 2.97 ± 0.23 |
| cora | VGAE | default | 10 | 4.94 ± 0.55 | 4.19 ± 0.30 |
| cora | VGAE | hidden=64,out=32,lr=0.01,epochs=400,wd=0.0001 | 10 | 3.06 ± 0.62 | 2.72 ± 0.41 |
| pubmed | GAE | default | 10 | 2.58 ± 0.10 | 2.82 ± 0.14 |
| pubmed | GAE | hidden=64,out=32,lr=0.01,epochs=400,wd=0.0001 | 10 | 2.26 ± 0.07 | 2.42 ± 0.08 |
| pubmed | VGAE | default | 10 | 2.32 ± 0.08 | 2.46 ± 0.08 |
| pubmed | VGAE | hidden=64,out=32,lr=0.01,epochs=400,wd=0.0001 | 10 | 2.24 ± 0.02 | 2.41 ± 0.03 |
