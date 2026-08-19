import numpy as np

from catmodeling.diagnostics import make_ep_by_sorting

# 1. create losses
print("1. make losses:")
losses = np.arange(1, 1001)

# 2. set the return periods to look at
rps = [0.5, 1, 2, 3, 4, 5, 10, 20, 50, 100, 1000, 10000]

print("2. calculate the EP:")
op = make_ep_by_sorting(losses, rps)

print(op)
