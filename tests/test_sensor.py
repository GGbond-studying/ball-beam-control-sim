import numpy as np
from ballbeam.model.sensor import Camera, IMU


def test_camera_delay_and_quantization():
    cam = Camera(sigma=0.0, seed=0)
    assert cam.sample(0.1234) == 0.0
    assert cam.sample(0.1234) == 0.123
    assert cam.sample(0.1234) == 0.123


def test_camera_noise_stats():
    cam = Camera(sigma=0.002, seed=1)
    xs = np.array([cam.sample(0.5) for _ in range(3003)])[3:]  # 跳过延迟占位
    assert abs(np.mean(xs) - 0.5) < 0.0005
    assert abs(np.std(xs) - 0.002) < 0.0004


def test_imu_delay_and_filter():
    imu = IMU(sigma=0.0, bias=0.0, fc=25.0, seed=0)
    imu.sample(0.0)
    y = imu.sample(1.0)
    assert abs(y - 0.0) < 0.05
    y2 = imu.sample(1.0)
    assert 0.0 < y2 < 1.0
