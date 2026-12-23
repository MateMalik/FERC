[README.md](https://github.com/user-attachments/files/36760969/README.md)
# Fuzzy Equivalence Relation Clustering (FERC)

FERC groups observations by their similarity to cluster centres. It computes a similarity for each attribute, combines those scores with a triangular norm (t-norm), and uses the resulting similarities to update fuzzy memberships and centres.

Use [ferc.py](ferc.py) to cluster a numeric dataset with NumPy alone. Use [main.py](main.py) to compare four FERC variants with fuzzy c-means (FCM) and k-means on synthetic data with known labels.

## Quick start

Clone the repository and create a Python 3 virtual environment.

```bash
git clone https://github.com/MateMalik/FERC.git
cd FERC
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. For the standalone example, install NumPy.

```bash
python -m pip install numpy
```

### Cluster six observations

Run this example from the repository root. Each row is an observation and each column is a feature.

```python
import numpy as np
from ferc import run_ferc

X = np.array([
    [0.10, 0.12], [0.12, 0.10], [0.14, 0.14],
    [0.82, 0.85], [0.86, 0.81], [0.84, 0.83],
], dtype=float)

labels, iterations, history, centres = run_ferc(
    X, k=2, q=1.5, p_attr=np.array([0.5, 0.5]),
    tnorm_name="product", random_state=42,
)

groups = sorted(np.flatnonzero(labels == j).tolist() for j in range(2))
print(groups)  # [[0, 1, 2], [3, 4, 5]]
print("Iterations", iterations)
print("Centres", centres.round(3))
```

Cluster IDs are arbitrary. The example prints groups of row indices so that swapping IDs leaves the result unchanged.

### Parameters and return values

Pass a finite floating-point array `X` of shape `(n, d)`. Scale features to comparable ranges before fitting. The benchmark uses values in $[0,1]$. Using floating-point input avoids truncating centre updates when the initial centres inherit the input dtype.

| Argument | Standalone default | Meaning |
| --- | --- | --- |
| `k` | `2` | Number of centres, initialised from distinct row indices. Use $1 \le k \le n$. |
| `q` | `2.0` | Fuzzifier. Use $q>1$. Values closer to 1 give sharper memberships but can cause numerical overflow. |
| `p_attr` | `None` | One weight per feature. Omission gives all ones. The benchmark uses $1/d$ per feature. |
| `tnorm_name` | `"product"` | Selects both the attribute similarity and the aggregation rule. |
| `max_iter` | `100` | Maximum number of updates. |
| `eps` | `1e-5` | Stopping tolerance for the absolute relative change in the recorded score. |
| `random_state` | `42` | Seed for initialisation. The function resets NumPy’s global random state. |

`run_ferc` returns hard labels of shape `(n,)`, the iteration count, a list of scores and a centre matrix of shape `(k, d)`, in that order. The fuzzy membership matrix is internal. To inspect the point-to-centre **similarities**, use `fer_equivalence(X, centres, p_attr, tnorm_name)` with the same weights and method. Similarities need not sum to one.

## How FERC works

For an observation $x$ and centre $c$, let $r_a=p_a|x_a-c_a|$ denote the weighted difference on attribute $a$. The implementation combines the attribute scores in sequence. The last column gives the binary operation applied at each step.

| `tnorm_name` | Attribute score | Aggregation $T(u,v)$ |
| --- | --- | --- |
| `product` | $1/(1+r_a)$ | $uv$ |
| `godel` | $\max(0,1-r_a)$ | $\min(u,v)$ |
| `lukasiewicz` | $\max(0,1-r_a)$ | $\max(0,u+v-1)$ |
| `hamacher` | $1/(1+r_a)$ | $uv/(u+v-uv+10^{-12})$ |

For example, weighted differences of 0.2 and 0.3 give an overall similarity of approximately 0.641 for product, 0.700 for Gödel, 0.500 for Łukasiewicz and 0.667 for Hamacher.

For each observation $i$ and centre $j$, the algorithm transforms the aggregated similarity $E_{ij}$ into a positive dissimilarity and normalises inverse powers across centres.

$$
D_{ij}=\max\left(10^{-12},-\log(E_{ij}+10^{-12})\right),
\qquad
u_{ij}=\frac{D_{ij}^{-1/(q-1)}}{\sum_{\ell=1}^{k}D_{i\ell}^{-1/(q-1)}}.
$$

Each new centre is a weighted mean of the observations.

$$
c_j=\frac{\sum_{i=1}^{n}u_{ij}^{q}x_i}{\sum_{i=1}^{n}u_{ij}^{q}+10^{-12}}.
$$

The implementation repeats these updates until the stopping criterion is met or the iteration limit is reached. The largest membership in each row determines the returned label.

**Reading the history.** The source calls the list `SSE_history`, but each entry sums membership-weighted Euclidean distances, $\sum_{i,j}u_{ij}^q\lVert x_i-c_j\rVert_2$. The distances are unsquared. Avoid comparing this score directly with k-means inertia.

## Reproduce the benchmark

Install the full dependencies from the repository root. [requirements.txt](requirements.txt) omits Seaborn, which the plots import, and an Excel writer for the workbook export.

```bash
python -m pip install -r requirements.txt
python -m pip install seaborn openpyxl
python main.py
```

For a quick trial, set `N_RUNS = 1` in [main.py](main.py) before running the last command. Keep the default grid for the first trial because the comparison figure selects specific values of `q`.

| Setting | Default | Where to change it |
| --- | --- | --- |
| Clusters and features | `k = 4`, `dimension = 4` | [main.py](main.py) |
| Fuzzifier grid | 10 evenly spaced values from 1.5 to 2.5, rounded to three decimals | `Q_SPLITS` and `q_list` in [main.py](main.py) |
| Repetitions | `N_RUNS = 100` | [main.py](main.py) |
| Attribute weights | `p_uniform = True` gives 0.25 per feature. Setting it to `False` draws one Dirichlet vector for the experiment. | [main.py](main.py) |
| Observations | 300 per cluster, 1,200 per run | `nsamples` in [experiments.py](experiments.py) |
| Data generation | Uniform centre coordinates in $[0,1]$ and per-feature standard deviations from 0.01 to 0.07 | [experiments.py](experiments.py) and [data.py](data.py) |

Each run draws Gaussian observations and clips them to $[0,1]$. It fits k-means once, then fits FCM and all four FERC variants at each grid value. The default configuration therefore performs **5,100 fits**. To reproduce a non-uniform weighting experiment, save and reuse the sampled weight vector.

## Results and interpretation

The script writes to `D_{dimension}/clusters_{k}/`, which defaults to `D_4/clusters_4/`. Copy earlier results before rerunning with the same dimension and cluster count.

| Output | What it contains |
| --- | --- |
| `results.xlsx` | Accuracy and iteration summaries. The FERC mean columns pool the four variants within each run and grid value. |
| `timing_summary.pkl` | Mean runtimes for FCM and each FERC variant. |
| `fuzzy_time_matrix.npy` | Runtime summaries by fuzzy method and fuzzifier. |
| `run_*/` | Mixing coefficient heatmaps and pairwise feature plots grouped by t-norm. |
| Summary PNG files | Accuracy, iteration counts, centre shifts and runtime comparisons. |

[metrics.py](metrics.py) uses the Hungarian algorithm to match predicted labels to the generating classes before calculating accuracy. A permutation of cluster IDs therefore leaves accuracy unchanged.

Centre shifts require more care. [experiments.py](experiments.py) compares estimated and generating centres by row position. A permutation can inflate the reported shift even when the centres coincide as a set. Match centres by minimum total distance before using this measure to rank methods.
