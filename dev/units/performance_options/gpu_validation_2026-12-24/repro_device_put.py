import numpy as np, jax
a = np.ones((8, 200000, 128)); x = jax.device_put(a); x.block_until_ready()
print('jax.device_put alone: %.2f GB array, peak %.2f' % (a.nbytes / 1e9, jax.local_devices()[0].memory_stats()['peak_bytes_in_use'] / 1e9))
