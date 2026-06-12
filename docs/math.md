  SimBay — Math Formulas + Code Sources

  1. Bayes recursion (per-step SMC)

  $$w_t^{(i)} \propto w_{t-1}^{(i)} \cdot p(z_t \mid \hat{z}_t^{(i)})$$

  In log-space (what code does):
  $$\ell_t^{(i)} = \ell_{t-1}^{(i)} + \log p(z_t \mid \hat{z}_t^{(i)})$$

  Source: physics.py:315
  state.log_weights = np.asarray(state.log_weights, dtype=np.float64) + log_likelihoods

  Vars:
  - $\ell^{(i)}$ = state.log_weights[i] — owned by ShardState (physics.py:37).
  - $\hat{z}^{(i)}$ = state.predicted_obs[i] — written by Simulator.simulate (warp_simulator.py:223 / mujoco_simulator.py:122), 6D wrench from MuJoCo sensor.
  - $z_t$ = actual_obs — from BaseRobot.get_sensor_reads (robots.py:96), passed in InferenceSession._sample_robot_step.

  ---
  2. Gaussian wrench likelihood

  $$\log p(z_t \mid \hat{z}_t^{(i)}) = -\frac{1}{2\sigma^2},\lVert \hat{z}_t^{(i)} - z_t \rVert_2^2$$

  (Constant $-\tfrac{d}{2}\log(2\pi\sigma^2)$ dropped — irrelevant for normalization.)

  Source: physics.py:246-251
  residual = predicted - actual[None, :]
  squared_error = np.sum(np.square(residual), axis=1)
  log_likelihoods = -0.5 * squared_error / self._variance
  log_likelihoods[~valid] = -np.inf

  Vars:
  - $\sigma^2$ = self._variance = InferenceConfig.measurement_noise_var (config.py:117).
  - valid = state.validity_mask from compute_finiteness_mask (physics.py:202, finite-check on predicted_obs).

  ---
  3. Stable log-sum-exp (normalizer)

  $$\log Z = m + \log \sum_{i \in \mathcal{V}} e^{\ell^{(i)} - m}, \quad m = \max_{i \in \mathcal{V}} \ell^{(i)}$$

  Source: pf.py:70-81
  local_max = float(np.max(active))
  shifted = active - local_max
  shifted_sum = max(float(np.exp(shifted).sum()), FLOAT64_TINY)
  return float(local_max + np.log(shifted_sum))

  ---
  4. Weight normalization

  $$\tilde{w}^{(i)} = \frac{e^{\ell^{(i)} - m}}{\sum_{j \in \mathcal{V}} e^{\ell^{(j)} - m}}$$

  Source: pf.py:93-100
  shifted = active - local_max
  unnormalised = np.exp(shifted)
  weight_sum = max(float(np.sum(unnormalised)), FLOAT64_TINY)
  weights[valid] = unnormalised / weight_sum

  ---
  5. ESS

  $$\mathrm{ESS} = \frac{1}{\sum_i (\tilde{w}^{(i)})^2}$$

  Source: pf.py:111-115
  weights, _ = normalise_weights(log_weights, validity_mask)
  denom = float(np.square(weights).sum())
  return float(1.0 / denom)

  Cross-shard form (used in prod): $\mathrm{ESS} = S^2 / S_2$ where $S = \sum_i e^{\ell^{(i)}}$, $S_2 = \sum_i e^{2\ell^{(i)}}$.

  Source: pf.py:255
  ess = (global_sum ** 2) / global_sum_sq

  ---
  6. Resample predicate

  $$\text{resample iff } \mathrm{ESS} < \rho \cdot N$$

  Source: pf.py:287-289
  def should_resample(ess, threshold_ratio, n_particles):
      return ess < threshold_ratio * n_particles

  Vars: $\rho$ = InferenceConfig.ess_threshold_ratio, $N$ = InferenceConfig.n_particles.

  ---
  7. Systematic resampling

  Pick $u \sim \mathcal{U}[0,1)$. Sample positions $u_k = (k + u)/N$ for $k = 0..N-1$. Index by inverse-CDF on cumulative weights.

  Source: pf.py:164-169
  offset = float(rng.uniform())
  positions = (np.arange(n, dtype=np.float64) + offset) / n
  cumulative = np.cumsum(weights, dtype=np.float64)
  cumulative[-1] = 1.0
  return np.searchsorted(cumulative, positions, side="right")

  Vars: key → seed via seed_from_key (pf.py:58), determinism guaranteed.

  ---
  8. Cross-shard log-sum-exp aggregation

  Per shard $s$ sends: $m_s$, $S_s = \sum_{i\in s} e^{\ell^{(i)} - m_s}$, $S_{2,s} = \sum_{i\in s} e^{2(\ell^{(i)} - m_s)}$, weighted moments.

  Global:
  $$M = \max_s m_s, \quad S = \sum_s S_s,e^{m_s - M}, \quad S_2 = \sum_s S_{2,s},e^{2(m_s - M)}$$
  $$\log Z = M + \log S$$

  Source: pf.py:243-255
  global_max = max(s.log_weight_max for s in active)
  global_sum = sum(s.sum_exp * np.exp(s.log_weight_max - global_max) for s in active)
  global_sum_sq = sum(s.sum_exp_sq * np.exp(2.0 * (s.log_weight_max - global_max)) for s in active)
  log_normaliser = global_max + np.log(global_sum)
  ess = (global_sum ** 2) / global_sum_sq

  Per-shard payload built in physics.py:357-377 (summarise_shard_state):
  - $m_s$ = log_weight_max ← active_log_weights.max()
  - $S_s$ = sum_exp ← np.exp(shifted).sum()
  - $S_{2,s}$ = sum_exp_sq ← np.exp(2*shifted).sum()
  - weighted_param_sum, weighted_param_sq_sum ← $\sum w_i \theta_i$, $\sum w_i \theta_i^2$

  ---
  9. Posterior moments (parameter estimate)

  $$\hat{\mu} = \sum_i \tilde{w}^{(i)},\theta^{(i)}, \quad \hat{\sigma}^2 = \sum_i \tilde{w}^{(i)},(\theta^{(i)})^2 - \hat{\mu}^2$$

  Source: single-shard pf.py:144-147
  mean = np.sum(weights[:, None] * particles, axis=0)
  second_moment = np.sum(weights[:, None] * np.square(particles), axis=0)
  variance = second_moment - np.square(mean)

  Cross-shard pf.py:265-266
  posterior_mean = param_sum / global_sum
  posterior_variance = (param_sq_sum / global_sum) - posterior_mean ** 2

  Vars: $\theta^{(i)}$ = state.params[i] ∈ ℝ^P — sampled at init from uniform prior.

  ---
  10. Uniform prior

  $$\theta^{(i)} \sim \mathcal{U}[\theta_{\min}, \theta_{\max}]$$

  Source: physics.py:266-267
  rng = np.random.default_rng(seed)
  return rng.uniform(lower, upper, size=(n_particles, 1)).astype(np.float32)

  Vars: bounds ← InferenceConfig.prior_bounds resolved by InferenceSession._resolve_prior_bounds (session.py:439).

  ---
  11. Convergence test (rolling-window variance)

  Split last $W$ posterior variances in half. Means $\bar{v}_1$, $\bar{v}_2$.
  $$r = \max_p \frac{|\bar{v}_2 - \bar{v}_1|_p}{|\bar{v}_1|_p + 10^{-12}}$$
  Converged iff $r < \varepsilon$.

  Source: pf.py:199-206
  recent = self._variance_history[-self._window:]
  first = np.mean(recent[: self._window // 2], axis=0)
  second = np.mean(recent[self._window // 2 :], axis=0)
  relative_change = np.max(np.abs(second - first) / (np.abs(first) + 1e-12))
  if relative_change < self._epsilon:
      return ConvergenceStatus.CONVERGED

  Vars: $W$ = InferenceConfig.convergence_window, $\varepsilon$ = InferenceConfig.convergence_epsilon.

  ---
  Variable Provenance Table

  ┌─────────────────────┬────────────────────────────────────┬─────────────────────────────────────────────────────────┐
  │       Symbol        │                Code                │                         Origin                          │
  ├─────────────────────┼────────────────────────────────────┼─────────────────────────────────────────────────────────┤
  │ $\theta^{(i)}$      │ ShardState.params                  │ sample_uniform_prior at init (physics.py:254)           │
  ├─────────────────────┼────────────────────────────────────┼─────────────────────────────────────────────────────────┤
  │ $\hat{z}^{(i)}$     │ ShardState.predicted_obs           │ Simulator.simulate → MuJoCo sensor wrench               │
  ├─────────────────────┼────────────────────────────────────┼─────────────────────────────────────────────────────────┤
  │ $z_t$               │ actual_obs                         │ MujocoRobot.get_sensor_reads (robots.py:96)             │
  ├─────────────────────┼────────────────────────────────────┼─────────────────────────────────────────────────────────┤
  │ $u_t$               │ control_input                      │ franka_solve IK in InferenceSession._sample_robot_step  │
  ├─────────────────────┼────────────────────────────────────┼─────────────────────────────────────────────────────────┤
  │ $\ell^{(i)}$        │ ShardState.log_weights             │ accumulated via evaluate_likelihood                     │
  ├─────────────────────┼────────────────────────────────────┼─────────────────────────────────────────────────────────┤
  │ $v^{(i)}$           │ ShardState.validity_mask           │ compute_finiteness_mask(predicted_obs) (physics.py:202) │
  ├─────────────────────┼────────────────────────────────────┼─────────────────────────────────────────────────────────┤
  │ $\sigma^2$          │ GaussianWrenchLikelihood._variance │ InferenceConfig.measurement_noise_var                   │
  ├─────────────────────┼────────────────────────────────────┼─────────────────────────────────────────────────────────┤
  │ $\rho$              │ resample threshold                 │ InferenceConfig.ess_threshold_ratio                     │
  ├─────────────────────┼────────────────────────────────────┼─────────────────────────────────────────────────────────┤
  │ $N$                 │ particle count                     │ InferenceConfig.n_particles                             │
  ├─────────────────────┼────────────────────────────────────┼─────────────────────────────────────────────────────────┤
  │ $W,\varepsilon$     │ conv window/tol                    │ InferenceConfig.convergence_window, convergence_epsilon │
  ├─────────────────────┼────────────────────────────────────┼─────────────────────────────────────────────────────────┤
  │ seed                │ RNG key                            │ seed_from_key over InferenceConfig.seed                 │
  ├─────────────────────┼────────────────────────────────────┼─────────────────────────────────────────────────────────┤
  │ $m_s, S_s, S_{2,s}$ │ ShardSummary fields                │ summarise_shard_state (physics.py:319)                  │
  └─────────────────────┴────────────────────────────────────┴─────────────────────────────────────────────────────────┘