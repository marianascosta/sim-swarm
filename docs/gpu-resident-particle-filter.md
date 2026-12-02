# Move particle-filter data plane to GPU while preserving global resampling

## Problem
MuJoCo Warp advances worlds on the GPU, but the inference loop transfers sensor arrays to NumPy and uploads reference state, controls and particle-dependent masses. Likelihoods, normalisation, ESS and resampling execute on the CPU.

Evidence: [simulation/warp.py:86–105,121–133](https://github.com/marianascosta/sim-swarm/blob/5eb87a6f191de3cd0c61c427a1c6ebdb54f77953/src/pysimbay/simulation/warp.py#L86-L133), [robot/warp.py:217–271](https://github.com/marianascosta/sim-swarm/blob/5eb87a6f191de3cd0c61c427a1c6ebdb54f77953/src/pysimbay/robot/warp.py#L217-L271), [likelihood.py:31–99](https://github.com/marianascosta/sim-swarm/blob/5eb87a6f191de3cd0c61c427a1c6ebdb54f77953/src/pysimbay/likelihood.py#L31-L99).

## Proposal
- Replace GPU-array `.numpy()` calls with zero-copy `wp.to_torch()` views; compute sensor transforms and likelihoods on CUDA tensors. Verify stream ordering and buffer lifetime.
- Keep particles, weights, ESS, systematic resampling (including covariance-based jitter) and state updates device-resident. Preserve the CPU backend.
- Implement single-GPU first. For multiple GPUs, use collective reductions for global normalisation, ESS and estimates; distributed prefix sums for global ancestry selection; exchange selected particle parameters and required simulator state across ranks. Evaluate NCCL transport across nodes.
- Retain Ray for orchestration, not bulk host-staged tensor exchange. Real robot I/O remains host-side.

## Acceptance criteria
- No avoidable device-to-host copies on the prediction/scoring hot path.
- Preserve global weighting and resampling semantics, including cross-shard ancestry and particle/world consistency; compare against CPU reference within numerical tolerances using controlled random inputs.
- Profile CUDA copies, synchronisation, end-to-end latency and throughput on one and two GPUs; report communication overhead separately. Speedup is not assumed.

## References
- [Isaac Gym, §2.3: GPU tensor API](https://ar5iv.labs.arxiv.org/html/2108.10470#S2.SS3)
- [Warp/PyTorch interoperability](https://nvidia.github.io/warp/latest/user_guide/interoperability/pytorch.html)
- [NCCL collectives](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)
- Murray et al. (2016), Parallel Resampling in the Particle Filter; Varsi et al. (2021), Fully-Balanced Resampling for Distributed Memory Architectures.
