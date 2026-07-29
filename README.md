Run via main.py

Parameters can be changed:
  in main.py:
    k = 4           # number of clusters
    dimension = 4   # number of attributes: [0, 1]^d
    Q_SPLITS = 10  # number of splits for q and p_attr
    N_RUNS = 100    # number of experiments
  
  in experimnents.py:
    nsamples = [300] * k  - number of observations in each cluster ()
    centers = np.random.uniform(0, 1, size=(k, dimension))
    sigmas = np.random.uniform(low=0.01, high=0.07, size=(k, dimension))
