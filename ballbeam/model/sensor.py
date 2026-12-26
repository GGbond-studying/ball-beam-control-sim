import numpy as np


class Camera:
    """60Hz 摄像头：零阶保持 + 1 帧延迟 + 高斯噪声 + 1mm 量化。"""

    def __init__(self, fs=60.0, delay_frames=1, sigma=0.002, quant=0.001, seed=0):
        self.Ts = 1.0 / fs
        self.delay = int(delay_frames)
        self.sigma = float(sigma)
        self.quant = float(quant)
        self.rng = np.random.default_rng(seed)
        self.buf = [0.0] * (self.delay + 1)   # 延迟占位（首帧返回 0）

    def sample(self, x_true):
        self.buf.append(float(x_true))
        if len(self.buf) > self.delay + 1:
            self.buf.pop(0)
        y = self.buf[0] + self.rng.normal(0.0, self.sigma)
        return round(y / self.quant) * self.quant


class IMU:
    """加速度计模型：a_true + 零偏 + 白噪声，一阶低通，1 帧延迟。"""

    def __init__(self, fs=60.0, sigma=0.02, bias=0.05, fc=25.0, delay_frames=1, seed=0):
        self.Ts = 1.0 / fs
        self.sigma = float(sigma)
        self.bias = float(bias)
        self.delay = int(delay_frames)
        self.alpha = 1.0 - np.exp(-2 * np.pi * fc / fs)
        self.rng = np.random.default_rng(seed)
        self.y = 0.0
        self.buf = [0.0] * (self.delay + 1)

    def sample(self, a_true):
        raw = a_true + self.bias + self.rng.normal(0.0, self.sigma)
        self.y += self.alpha * (raw - self.y)
        self.buf.append(self.y)
        if len(self.buf) > self.delay + 1:
            self.buf.pop(0)
        return self.buf[0]
