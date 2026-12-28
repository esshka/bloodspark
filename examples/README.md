# Examples (`examples/`)

Self-contained runnable programs built strictly against the flat `bloodspark.*` public API (zero Python, zero C/FFI).

| File | What It Demonstrates | Run Command |
| :--- | :--- | :--- |
| [`regression.blood`](./regression.blood) | Multivariate linear recovery (`MSE -> 8.9e-13`), nonlinear `1→32→32→1` SiLU sine MLP, tape-free `linear_eval`, `@budget(max_heap_allocs: 0)` per step, bit-exact `SeededRandom` replay | `blood run bloodspark_examples.regression.main --release` |
| [`mnist.blood`](./mnist.blood) | Pure-Blood raw IDX binary parser (`needs { std.sys.Fs }`), 5-epoch `784→128→10` ReLU MLP (`97.26%` held-out accuracy in `5.21 s` at `--opt 3 --lto full`), `0` heap allocs/step, SHA-256 `BSPK` save/reload verification, ASCII digit preview | `./examples/fetch_mnist.sh data/mnist && blood run bloodspark_examples.mnist.main --release` |
| [`fetch_mnist.sh`](./fetch_mnist.sh) | Zero-Python `curl` + `gzip` downloader for the 4 canonical MNIST IDX files into `data/mnist/` | `./examples/fetch_mnist.sh data/mnist` |
| [`examples_tests.blood`](./examples_tests.blood) | Offline error-path tests for IDX decoding, regression deterministic replay, and MNIST `train → save BSPK → reload → resume` bit-exactness | `blood test --release` |
