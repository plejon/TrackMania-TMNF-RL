# PPO hyperparameters
LEARNING_RATE = 3e-4
N_STEPS = 2048
BATCH_SIZE = 64
N_EPOCHS = 10
GAMMA = 0.99

# TMInterface connection (shared memory, not TCP)
TMINTERFACE_SERVER_NAME = "TMInterface0"
TMINTERFACE_BUFFER_SIZE = 65536

# Episode limits
MAX_EPISODE_STEPS = 7200  # 2 minutes at 60hz
STEP_DELAY = 0.05  # seconds between steps

# Stuck detection
STUCK_SPEED_THRESHOLD = 1.0  # km/h
STUCK_TIME_THRESHOLD = 3.0  # seconds

# Paths
CHECKPOINT_DIR = "checkpoints/"
LOG_DIR = "logs/"
CHECKPOINT_SAVE_FREQ = 10000  # steps between checkpoint saves
