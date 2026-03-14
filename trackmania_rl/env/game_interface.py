import math
import time

try:
    from tminterface import TMInterface
except ImportError:
    TMInterface = None

from trackmania_rl.config import TMINTERFACE_SERVER_NAME, TMINTERFACE_BUFFER_SIZE


class GameInterface:
    """Interface to communicate with TrackMania via TMInterface.

    TMInterface uses shared memory (not TCP sockets) for IPC.
    The server_name identifies the shared memory segment.
    """

    MAX_RETRIES = 3

    def __init__(self):
        self._client = TMInterface(TMINTERFACE_SERVER_NAME, TMINTERFACE_BUFFER_SIZE)

    def connect(self):
        """Connect to the TMInterface server, retrying up to 3 times.

        Raises:
            ConnectionError: If all retry attempts fail.
        """
        last_error = None
        for _ in range(self.MAX_RETRIES):
            try:
                self._client.connect()
                return
            except Exception as e:
                last_error = e
                time.sleep(0.5)
        raise ConnectionError(
            f"Failed to connect after {self.MAX_RETRIES} attempts: {last_error}"
        )

    def disconnect(self):
        """Safely disconnect from the TMInterface server."""
        try:
            self._client.disconnect()
        except Exception:
            pass

    def get_state(self) -> dict:
        """Read telemetry from the game.

        Returns:
            Dict with keys: speed, position, checkpoint_index, race_time,
            is_racing, is_finished.
        """
        sim_state = self._client.get_simulation_state()

        vx, vy, vz = sim_state.velocity
        speed = math.sqrt(vx * vx + vy * vy + vz * vz)

        position = (sim_state.position[0], sim_state.position[1], sim_state.position[2])

        return {
            "speed": speed,
            "position": position,
            "checkpoint_index": int(sim_state.cp_count),
            "race_time": sim_state.race_time,
            "is_racing": not sim_state.race_finished,
            "is_finished": bool(sim_state.race_finished),
        }

    def send_inputs(self, steer: float, gas: bool, brake: bool):
        """Send driving inputs to the game.

        Args:
            steer: Steering value from -1.0 (full left) to 1.0 (full right).
            gas: Whether to accelerate.
            brake: Whether to brake.
        """
        self._client.set_input_state(
            steer=steer,
            gas=gas,
            brake=brake,
        )

    def restart_race(self):
        """Restart the current race."""
        self._client.give_up()

    @property
    def is_connected(self) -> bool:
        """Whether the client is currently connected."""
        return bool(self._client.connected)
