import numpy as np
from ballbeam.model.actuator import StepperServo


def test_tracks_step_command_without_overshoot():
    s = StepperServo(tau=0.03)
    cmd = np.radians(10.0)
    for _ in range(400):
        s.step(0.001, cmd)
    assert abs(s.theta - cmd) < 1e-4
    assert s.omega < 1e-3


def test_velocity_limit_respected():
    s = StepperServo(tau=0.03, omega_max=np.radians(20))
    for _ in range(2000):
        s.step(0.0001, np.radians(90.0))
        assert abs(s.omega) <= np.radians(20) + 1e-9
