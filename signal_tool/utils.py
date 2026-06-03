"""工具函数 — 信噪比计算与音频文件保存。"""

import logging
from typing import Any

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


def save_audio(wave: Any, file_path: str) -> None:
    """将 ThinkDSP Wave 对象保存为 WAV 文件。

    Args:
        wave: ThinkDSP Wave 对象（需具有 .ys 和 .framerate 属性）。
        file_path: 输出 WAV 文件路径。
    """
    sf.write(file_path, wave.ys, wave.framerate)
    logger.info("音频已保存到: %s", file_path)


def calculate_snr(original_signal: Any, noisy_signal: Any) -> float:
    """计算两个信号之间的信噪比 (SNR)。

    SNR = 10 * log10(P_signal / P_noise)，单位为 dB。

    Args:
        original_signal: 原始 ThinkDSP Wave 对象。
        noisy_signal: 含噪 ThinkDSP Wave 对象。

    Returns:
        信噪比，单位为 dB。如果噪声功率为零，返回 100.0。

    Raises:
        ValueError: 如果两个信号长度不一致。
    """
    original_ys = np.asarray(original_signal.ys)
    noisy_ys = np.asarray(noisy_signal.ys)

    if len(original_ys) != len(noisy_ys):
        raise ValueError(
            f"信号长度不一致: 原始信号 {len(original_ys)} 点, "
            f"含噪信号 {len(noisy_ys)} 点"
        )

    signal_power = float(np.mean(np.square(original_ys)))
    noise = noisy_ys - original_ys
    noise_power = float(np.mean(np.square(noise)))

    if noise_power == 0:
        return 100.0
    return round(10 * np.log10(signal_power / noise_power), 2)
