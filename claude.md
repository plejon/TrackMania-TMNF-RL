Build a Reinforcement Learning system in Python that connects to TrackMania and trains an AI agent to drive as far as possible on a track.

## Project Structure
Create the following files:

trackmania_rl/
├── main.py
├── config.py
├── env/
│   ├── __init__.py
│   ├── tm_env.py
│   ├── game_interface.py
│   ├── screen_capture.py
│   └── input_handler.py
├── rewards/
│   ├── __init__.py
│   └── reward_fn.py
├── agents/
│   ├── __init__.py
│   ├── ppo_agent.py
│   └── callbacks.py
├── models/
│   ├── __init__.py
│   └── custom_cnn.py
└── utils/
    ├── __init__.py
    └── logger.py

## Requirements

### game_interface.py
- Connect to TrackMania via the `tminterface` Python package (socket-based)
- Read telemetry: speed, position (x, y, z), checkpoint index, race time, is_racing flag
- Send inputs: steer (-1.0 to 1.0), gas (0 or 1), brake (0 or 1)
- Support race restart command
- Handle connection errors gracefully with retries

### tm_env.py
- Subclass `gymnasium.Env`
- observation_space: Box with [speed, gear, checkpoint_index, x, y, z, progress_distance]
- action_space: Discrete(9) mapping to steer/gas combos:
  [full_left+gas, half_left+gas, straight+gas, half_right+gas, full_right+gas,
   full_left, straight, full_right, brake]
- reset(): restart race via game_interface, return initial obs
- step(action): send action, read new state, call reward_fn, check done condition
- done = True if: race finished, car stuck for >3s, or episode exceeds 2 minutes
- Include a is_stuck() helper that detects speed < 1 km/h for 3 consecutive seconds

### reward_fn.py
- compute_reward(prev_state, curr_state) -> float
- +50 for each new checkpoint reached
- +delta_distance * 0.1 for forward progress along track each step (delta_distance = current_progress - previous_progress)
- +0.01 * speed as a small speed bonus
- +500 for finishing the race
- -1.0 per step if going backwards (progress decreasing)
- -10 if episode ends due to being stuck
- Normalize final reward to roughly [-1, +1] range
- Return a dict of reward components for logging

### ppo_agent.py
- Use stable-baselines3 PPO with MlpPolicy
- Wrap env in DummyVecEnv
- Hyperparameters from config.py
- train(total_timesteps) method
- evaluate(n_episodes) method
- save/load model to checkpoints/

### callbacks.py
- CheckpointCallback: save model every N steps
- LoggingCallback: log mean reward, episode length, and each reward component to TensorBoard

### config.py
- PPO hyperparameters: learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=10, gamma=0.99
- TMINTERFACE_HOST = "localhost", TMINTERFACE_PORT = 8477
- MAX_EPISODE_STEPS = 7200 (2 min at 60hz)
- STUCK_SPEED_THRESHOLD = 1.0 (km/h)
- STUCK_TIME_THRESHOLD = 3.0 (seconds)
- CHECKPOINT_DIR = "checkpoints/"
- LOG_DIR = "logs/"

### main.py
- CLI with two modes: `python main.py train` and `python main.py eval`
- train: instantiate env, create PPO agent, call train(), save final model
- eval: load latest checkpoint, run 5 episodes, print mean reward and distance

## Dependencies
Use these packages: stable-baselines3, gymnasium, tminterface, numpy, torch, tensorboard

## Notes
- TMInterface must be running with TrackMania open before the script starts
- Use time.sleep(0.05) between steps to avoid flooding the TMInterface socket
- Log all reward components separately so training can be debugged in TensorBoard
- Add a requirements.txt with all dependencies pinned