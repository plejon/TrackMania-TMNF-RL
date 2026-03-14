import pytest
from unittest.mock import MagicMock, patch, PropertyMock


@pytest.fixture
def mock_tminterface_client():
    """Create a mock TMInterface client with sensible defaults."""
    client = MagicMock()
    client.connected = False

    # Default telemetry state returned by the mock client
    state = MagicMock()
    state.velocity = (10.0, 0.0, 5.0)
    state.position = (100.0, 50.0, 200.0)
    state.cp_count = 2
    state.race_time = 12345
    state.race_finished = False
    client.get_simulation_state.return_value = state

    return client


@pytest.fixture
def game_interface(mock_tminterface_client):
    """Create a GameInterface with a mocked TMInterface client."""
    with patch("trackmania_rl.env.game_interface.TMInterface", return_value=mock_tminterface_client):
        from trackmania_rl.env.game_interface import GameInterface
        gi = GameInterface()
    gi._client = mock_tminterface_client
    return gi


class TestConstruction:
    def test_construction_does_not_connect(self, mock_tminterface_client):
        """GameInterface.__init__ should create a client but not call connect."""
        with patch("trackmania_rl.env.game_interface.TMInterface", return_value=mock_tminterface_client) as mock_cls:
            from trackmania_rl.env.game_interface import GameInterface
            gi = GameInterface()

        mock_cls.assert_called_once()
        mock_tminterface_client.connect.assert_not_called()

    def test_construction_uses_config_server_name(self, mock_tminterface_client):
        """GameInterface should pass server_name from config to TMInterface."""
        with patch("trackmania_rl.env.game_interface.TMInterface", return_value=mock_tminterface_client) as mock_cls:
            from trackmania_rl.env.game_interface import GameInterface
            GameInterface()

        call_args = mock_cls.call_args
        all_args = list(call_args.args) + list(call_args.kwargs.values())
        assert "TMInterface0" in all_args or call_args.kwargs.get("server_name") == "TMInterface0"


class TestConnect:
    def test_connect_calls_client_connect(self, game_interface, mock_tminterface_client):
        """connect() should call the underlying client's connect method."""
        game_interface.connect()
        mock_tminterface_client.connect.assert_called()

    def test_connect_retries_on_failure_then_succeeds(self, game_interface, mock_tminterface_client):
        """connect() should retry up to 3 times; succeed if the 3rd attempt works."""
        mock_tminterface_client.connect.side_effect = [
            Exception("fail 1"),
            Exception("fail 2"),
            None,  # success on 3rd try
        ]

        # Should not raise
        game_interface.connect()
        assert mock_tminterface_client.connect.call_count == 3

    def test_connect_raises_after_three_failures(self, game_interface, mock_tminterface_client):
        """connect() should raise ConnectionError after 3 consecutive failures."""
        mock_tminterface_client.connect.side_effect = [
            Exception("fail 1"),
            Exception("fail 2"),
            Exception("fail 3"),
        ]

        with pytest.raises(ConnectionError):
            game_interface.connect()

        assert mock_tminterface_client.connect.call_count == 3


class TestDisconnect:
    def test_disconnect_when_connected(self, game_interface, mock_tminterface_client):
        """disconnect() should call client disconnect when connected."""
        mock_tminterface_client.connected = True
        game_interface.disconnect()
        mock_tminterface_client.disconnect.assert_called()

    def test_disconnect_safe_when_not_connected(self, game_interface, mock_tminterface_client):
        """disconnect() should not raise when client is not connected."""
        mock_tminterface_client.connected = False
        # Should not raise any exception
        game_interface.disconnect()

    def test_disconnect_safe_when_client_raises(self, game_interface, mock_tminterface_client):
        """disconnect() should handle errors from the client gracefully."""
        mock_tminterface_client.connected = True
        mock_tminterface_client.disconnect.side_effect = Exception("socket error")

        # Should not propagate the exception
        try:
            game_interface.disconnect()
        except Exception:
            pytest.fail("disconnect() should not raise when client errors")


class TestGetState:
    def test_get_state_returns_dict(self, game_interface):
        """get_state() should return a dictionary."""
        state = game_interface.get_state()
        assert isinstance(state, dict)

    def test_get_state_has_required_keys(self, game_interface):
        """get_state() should return all expected telemetry keys."""
        state = game_interface.get_state()
        expected_keys = {"speed", "position", "checkpoint_index", "race_time", "is_racing", "is_finished"}
        assert expected_keys.issubset(state.keys())

    def test_get_state_position_is_tuple_of_three(self, game_interface):
        """Position should be a tuple of (x, y, z)."""
        state = game_interface.get_state()
        pos = state["position"]
        assert isinstance(pos, (tuple, list))
        assert len(pos) == 3

    def test_get_state_speed_is_numeric(self, game_interface):
        """Speed should be a numeric value."""
        state = game_interface.get_state()
        assert isinstance(state["speed"], (int, float))

    def test_get_state_checkpoint_index_is_int(self, game_interface):
        """Checkpoint index should be an integer."""
        state = game_interface.get_state()
        assert isinstance(state["checkpoint_index"], int)

    def test_get_state_race_time_is_numeric(self, game_interface):
        """Race time should be a numeric value."""
        state = game_interface.get_state()
        assert isinstance(state["race_time"], (int, float))

    def test_get_state_boolean_flags(self, game_interface):
        """is_racing and is_finished should be booleans."""
        state = game_interface.get_state()
        assert isinstance(state["is_racing"], bool)
        assert isinstance(state["is_finished"], bool)

    def test_get_state_calls_client(self, game_interface, mock_tminterface_client):
        """get_state() should query the client for simulation state."""
        game_interface.get_state()
        mock_tminterface_client.get_simulation_state.assert_called()


class TestSendInputs:
    def test_send_inputs_calls_client(self, game_interface, mock_tminterface_client):
        """send_inputs() should forward controls to the client."""
        game_interface.send_inputs(steer=0.5, gas=True, brake=False)
        # Verify at least one call was made to set inputs
        assert mock_tminterface_client.set_input_state.called or mock_tminterface_client.send.called or mock_tminterface_client.set_simulation_state.called

    def test_send_inputs_steer_range(self, game_interface, mock_tminterface_client):
        """send_inputs() should accept steer values from -1.0 to 1.0."""
        # These should not raise
        game_interface.send_inputs(steer=-1.0, gas=True, brake=False)
        game_interface.send_inputs(steer=0.0, gas=False, brake=False)
        game_interface.send_inputs(steer=1.0, gas=False, brake=True)

    def test_send_inputs_gas_and_brake_booleans(self, game_interface, mock_tminterface_client):
        """send_inputs() should accept gas and brake as boolean flags."""
        game_interface.send_inputs(steer=0.0, gas=True, brake=False)
        game_interface.send_inputs(steer=0.0, gas=False, brake=True)


class TestRestartRace:
    def test_restart_race_calls_client(self, game_interface, mock_tminterface_client):
        """restart_race() should send a restart command through the client."""
        game_interface.restart_race()
        # Check that some restart-related method was called on the client
        assert (
            mock_tminterface_client.restart_race.called
            or mock_tminterface_client.respawn.called
            or mock_tminterface_client.give_up.called
        )


class TestIsConnected:
    def test_is_connected_false_initially(self, game_interface, mock_tminterface_client):
        """is_connected should be False before connect() is called."""
        mock_tminterface_client.connected = False
        assert game_interface.is_connected is False

    def test_is_connected_true_after_connect(self, game_interface, mock_tminterface_client):
        """is_connected should be True after a successful connect()."""
        mock_tminterface_client.connected = True
        assert game_interface.is_connected is True
