import numpy as np

from catmodeling.diagnostics import bootstrap_ep_uncertainty, make_ep_by_sorting

# 1. create losses
print("1. make losses")
losses = np.arange(1, 1001)

# 2. set the return periods to look at
rps = [2, 3, 4, 5, 10, 20, 50, 100]

print("2. calculate the losses at the given return levels")
ep = make_ep_by_sorting(losses, rps)
print(ep)

print("3. calculate the sd of the uncertainty around those losses")
rng = np.random.default_rng(0)
epsd = bootstrap_ep_uncertainty(losses, nbs=100, rps=rps, rng=rng)

print(epsd)
