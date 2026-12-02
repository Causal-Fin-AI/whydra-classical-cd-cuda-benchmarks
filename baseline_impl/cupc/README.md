# cuPC-S source provenance

`cuPC-S.cu`, `cuPC-S.h`, `gpuerrors.h` and `LICENSE` are unmodified copies from the [LIS-Laboratory/cuPC repository at 8ed927c72e45fc20cc9f3956dcfa2d6ffa200316](https://github.com/LIS-Laboratory/cupc/tree/8ed927c72e45fc20cc9f3956dcfa2d6ffa200316). The original repository distributes these files under the included [GNU General Public License, version 3](LICENSE). The previous Whydra CUDA comparison used this revision.

Behrooz Zarebavani, Foad Jafarinejad, Matin Hashemi and Saber Salehkaleybar published the algorithm in [*cuPC: CUDA-Based Parallel PC Algorithm for Causal Structure Learning on GPU*](https://ieeexplore.ieee.org/document/8823064/), IEEE Transactions on Parallel and Distributed Systems 31(3), 530–542 (2020).

The benchmark calls the exported `Skeleton` function directly. It scores the recovered undirected adjacencies. The source supports Gaussian Fisher–Z tests through conditioning order 14.
