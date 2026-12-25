"""Moving a numpy batch to the device inside an optimizer (use_jit=True): the peak of device memory against the batch."""
import numpy as np, jax, jax.numpy as jnp
import t3toolbox.tucker_tensor_train as t3, t3toolbox.fitting as fitting
import t3toolbox.backend.optimization.optimizers as bopt
peak = lambda: jax.local_devices()[0].memory_stats()['peak_bytes_in_use'] / 1e9
a = np.ones((8, 200000, 128))                                               # 1.64 GB, one packed sample
x = jnp.asarray(a); x.block_until_ready(); print('jnp.asarray  %.2f GB array, peak %.2f' % (a.nbytes / 1e9, peak())); del x
x = jax.device_put(a); x.block_until_ready(); print('device_put   peak so far %.2f' % peak()); del x
batch = fitting.ApplyBatch((), [np.ones((200000, 128))] * 8, np.ones(200000)).pack()
bopt._prepare_jit_inputs(True, t3.TuckerTensorTrain.zeros((128,) * 8, (2,) * 8, (1,) + (2,) * 7 + (1,)).data, batch.data)
print('_prepare_jit_inputs, packed batch: peak %.2f' % peak())
