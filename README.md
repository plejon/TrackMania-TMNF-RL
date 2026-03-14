# TrackMania TMNF Reinforcement Learning

Train a PPO agent to drive TrackMania Nations Forever using telemetry from TMInterface.

## How It Works

The agent receives a 7-dimensional observation (speed, gear, checkpoint index, x/y/z position, progress distance) and selects from 9 discrete actions (steering + gas/brake combos). A reward function encourages checkpoint progress, speed, and penalizes getting stuck.

## Prerequisites (Windows)

This runs on **Windows only** — TMInterface uses shared memory for IPC.

### 1. Install TrackMania Nations Forever

Free on Steam: https://store.steampowered.com/app/11020/TrackMania_Nations_Forever/

### 2. Install TMInterface 1.4.x

The Python `tminterface` package requires **TMInterface < 2.0**.
Version 2.0+ replaced the Python API with AngelScript.

1. Download the **standalone installer** from https://donadigo.com/tminterface/
2. Run the installer — it configures itself for your TMNF installation
3. Your antivirus may flag it (DLL injection) — add an exception if needed

### 3. Install Python 3.10+

Download from https://www.python.org/downloads/

Check "Add Python to PATH" during installation.

## Setup (Windows)

Open a terminal (PowerShell or cmd) in the project directory:

```powershell
# Create virtual environment
python -m venv venv

# Activate it
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

Every time you open a new terminal, activate the venv first:

```powershell
venv\Scripts\activate
```

## Running

### 1. Start the Game

1. Launch TMInterface (not TrackMania directly — TMInterface launches the game through it)
2. In TrackMania, load a track and enter the race

### 2. Train

```powershell
python -m trackmania_rl.main train
```

This will:
- Connect to TMInterface via shared memory
- Run PPO training for 100k timesteps
- Save checkpoints to `checkpoints/`
- Log metrics to `logs/` (viewable with TensorBoard)

### 3. Evaluate

```powershell
python -m trackmania_rl.main eval
```

Runs 5 episodes with the latest checkpoint and prints mean reward/distance.

### 4. Monitor Training

```powershell
tensorboard --logdir logs
```

Open http://localhost:6006 in your browser to see reward curves and training metrics.

## Project Structure

```
trackmania_rl/
├── main.py              # CLI entry point (train / eval)
├── config.py            # Hyperparameters and constants
├── env/
│   ├── tm_env.py        # Gymnasium environment
│   ├── game_interface.py    # TMInterface wrapper
│   ├── input_handler.py     # Action-to-input mapping
│   └── screen_capture.py    # Placeholder for future CNN
├── rewards/
│   └── reward_fn.py     # Reward computation
├── agents/
│   ├── ppo_agent.py     # PPO wrapper (stable-baselines3)
│   └── callbacks.py     # Checkpoint + logging callbacks
├── models/
│   └── custom_cnn.py    # Placeholder CNN feature extractor
└── utils/
    └── logger.py        # Console + file logging
tests/                   # 123 pytest tests
```

## Reward Function

| Component     | Value                              |
|---------------|------------------------------------|
| Checkpoint    | +50 per new checkpoint             |
| Progress      | +0.1 * distance gained             |
| Speed         | +0.01 * current speed              |
| Finish        | +500 for completing the race       |
| Backwards     | -1.0 per step if going backwards   |
| Stuck         | -10 if stuck (speed < 1 km/h, 3s) |

Raw reward is normalized by dividing by 50.

## Action Space

| Index | Steer | Gas | Brake |
|-------|-------|-----|-------|
| 0     | Full left  | Yes | No  |
| 1     | Half left  | Yes | No  |
| 2     | Straight   | Yes | No  |
| 3     | Half right | Yes | No  |
| 4     | Full right | Yes | No  |
| 5     | Full left  | No  | No  |
| 6     | Straight   | No  | No  |
| 7     | Full right | No  | No  |
| 8     | Straight   | No  | Yes |

## Running Tests

Tests mock all external dependencies and run without TrackMania:

```powershell
# Activate venv first
venv\Scripts\activate

python -m pytest tests/ -v
```

## Configuration

All tunable values are in `trackmania_rl/config.py`:

- **PPO**: learning rate, batch size, epochs, gamma
- **TMInterface**: server name, buffer size
- **Episode**: max steps, step delay
- **Stuck detection**: speed threshold, time threshold

## Troubleshooting

**"Cannot connect to TMInterface"**
- Make sure TMInterface is running (not just TrackMania)
- Make sure you're in a race (not menus)
- Only one Python client can connect at a time

**Antivirus blocks TMInterface**
- TMInterface uses DLL injection — add an exception for the TMInterface folder

**"tminterface not found"**
- Make sure your venv is activated: `venv\Scripts\activate`
- Then: `pip install tminterface`
