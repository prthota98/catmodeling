import numpy as np

from catmodeling.diagnostics import make_2_ep_by_sorting

# 1. create losses
print("1. make losses:")
losses1 = np.arange(1, 1001)
losses2 = np.arange(1001, 2001)

# 2. set the return periods to look at
rps = [1, 2, 3, 4, 5, 10, 20, 50, 100]

print("2. calculate the EP:")
op = make_2_ep_by_sorting(losses1, losses2, rps)

print(op)
