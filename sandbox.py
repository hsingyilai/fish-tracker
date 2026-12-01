import numpy as np

a = np.zeros((720, 1280))
print(a[200:800, 100:700].shape)  # (520, 600), not (600, 600)
