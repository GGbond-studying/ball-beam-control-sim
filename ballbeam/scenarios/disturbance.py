import numpy as np
from ..sim.runner import run_scenario
from ..model.params import Params


def zero_target_fn(t):
    return 0.0



class DistCar:
    """t>=t_d 后施加恒定沿杆扰动 amp (m/s^2)。"""

    def __init__(self, t_d, amp):
        self.t_d = t_d
        self.amp = amp
        self.t = 0.0

    def step(self, dt):
        self.t += dt

    def accel_true(self):
        return self.amp if self.t >= self.t_d else 0.0


def run_disturbance(controller, t_d=3.0, amp=0.05, duration=6.0, seed=1,
                    target_fn=None):
    p = Params()
    car = DistCar(t_d, amp)
    return run_scenario(controller, p, target_fn or zero_target_fn,
                        duration, seed=seed, car=car)
