"""音频处理模块 — 加载、加噪、滤波与可视化。

基于 ThinkDSP 库，提供面向信号处理教学与原型开发的便捷接口。
"""

import logging
import os
import warnings
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from thinkdsp import read_wave
from thinkdsp import Wave

# 禁用 matplotlib 中文警告
warnings.filterwarnings("ignore")
plt.rcParams['axes.unicode_minus'] = False

logger = logging.getLogger(__name__)


def load_audio(file_path: str) -> Wave:
    """加载 WAV 音频文件，返回 ThinkDSP Wave 对象。

    Args:
        file_path: WAV 文件路径。

    Returns:
        ThinkDSP Wave 对象。

    Raises:
        FileNotFoundError: 如果文件不存在。
        ValueError: 如果文件不是有效的 WAV 格式。
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"音频文件不存在: {file_path}")
    try:
        wave = read_wave(file_path)
    except Exception as e:
        raise ValueError(f"无法解析音频文件 {file_path}: {e}") from e
    logger.info("成功加载音频: %s (采样率=%d Hz, 时长=%.2f s)",
                file_path, wave.framerate, len(wave.ys) / wave.framerate)
    return wave


def plot_wave_and_spectrum(wave: Wave, title_prefix: str = "") -> None:
    """绘制波形的时域波形与频谱图。

    Args:
        wave: ThinkDSP Wave 对象。
        title_prefix: 图表标题前缀（例如 "Original"、"Noisy"）。
    """
    segment = wave.segment(start=0, duration=0.5)
    spectrum = segment.make_spectrum()

    plt.figure(figsize=(10, 6))
    plt.subplot(2, 1, 1)
    segment.plot()
    plt.title(f"{title_prefix} Waveform")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")

    plt.subplot(2, 1, 2)
    spectrum.plot()
    plt.title(f"{title_prefix} Spectrum")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Amplitude")

    plt.tight_layout()
    plt.show()


def lowpass_filter(wave: Wave, cutoff_freq: float) -> Wave:
    """对音频应用低通滤波，保留截止频率以下的频率成分。

    Args:
        wave: ThinkDSP Wave 对象。
        cutoff_freq: 截止频率（Hz）。

    Returns:
        滤波后的 Wave 对象。
    """
    spectrum = wave.make_spectrum()
    spectrum.low_pass(cutoff_freq)
    return spectrum.make_wave()


def highpass_filter(wave: Wave, cutoff_freq: float) -> Wave:
    """对音频应用高通滤波，保留截止频率以上的频率成分。

    Args:
        wave: ThinkDSP Wave 对象。
        cutoff_freq: 截止频率（Hz）。

    Returns:
        滤波后的 Wave 对象。
    """
    spectrum = wave.make_spectrum()
    spectrum.high_pass(cutoff_freq)
    return spectrum.make_wave()


def add_noise(wave: Wave, noise_level: float = 0.1) -> Wave:
    """向音频添加高斯白噪声。

    Args:
        wave: ThinkDSP Wave 对象。
        noise_level: 噪声标准差（相对于信号幅度的比例）。

    Returns:
        添加噪声后的新 Wave 对象（原始对象不会被修改）。
    """
    noise = np.random.normal(0, noise_level, size=len(wave.ys))
    noisy_wave = wave.copy()
    noisy_wave.ys = wave.ys + noise
    return noisy_wave
