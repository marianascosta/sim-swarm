re: graphics meaning

• One inference loop in pysimbay.run() is currently:

  1. loop_started = time.perf_counter()
  2. problem.extract_control(step)
     Reads/parses the control command for this step.

  3. problem.extract_observation(robot, step)
     Reads sensor/robot observation for this step, for mass demo this includes force/torque
     sensor reads.

  4. state = copy.deepcopy(step.state) if step.state else initial
     Prepares the state snapshot passed into the filter.

  5. pf.step(control, observation, state)
     Main filter step:
      - sends work to controller/filter backend
      - reaches worker actors in distributed mode
      - advances worker simulations
      - computes likelihoods
      - updates/resamples particles/weights
      - collects per-step backend metrics

  6. pf.record()
     Records latest particles/weights/history/resources. In distributed mode this includes
     driver-observed round trip to collect the resulting snapshot/resources.

  7. loop_time_ms = (time.perf_counter() - loop_started) * 1000
     This is the full wall-clock inference loop time for that step.
