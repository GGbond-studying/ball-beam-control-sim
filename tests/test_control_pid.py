import numpy as np
from ballbeam.control.pid import PID, PidBallController
from ballbeam.control.trajectory import TrapezoidProfile


def test_pid_output_limit():
    pid = PID(10.0, 0.0, 0.0, output_limit=0.1)
    assert abs(pid.step(0.01, 0.5)) <= 0.1


def test_pid_integral_anti_windup():
    pid = PID(1.0, 1.0, 0.0, output_limit=0.5, integral_limit=0.2)
    for _ in range(1000):
        pid.step(0.01, 0.3)
    assert abs(pid.integral) <= 0.2


def test_trapezoid_profile_reaches_target():
    tp = TrapezoidProfile(0.0, 0.05, 0.12, 0.6)
    x, v = tp.eval(tp.total() + 0.1)
    assert abs(x - 0.05) < 1e-9
    assert abs(v) < 1e-9


def test_pid_ball_controller_stick_bias():
    ctl = PidBallController()
    ctl.reset()
    u = ctl.step(1.0 / 60.0, 0.0, 0.05)
    assert abs(u) <= np.radians(10)     # 输出在限幅内
