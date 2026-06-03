"""信号处理工具集 (Signal Processing Toolkit).

提供音频处理（加载、加噪、滤波、可视化）和图像处理（Sobel 边缘检测）功能。
"""

from signal_tool.audio_processing import (
    load_audio,
    add_noise,
    lowpass_filter,
    highpass_filter,
    plot_wave_and_spectrum,
)
from signal_tool.utils import save_audio, calculate_snr
from signal_tool.image_processing import (
    load_image,
    sobel_edge_detection,
    plot_original_and_edge,
)

__version__ = "1.0.0"

__all__ = [
    "load_audio",
    "add_noise",
    "lowpass_filter",
    "highpass_filter",
    "plot_wave_and_spectrum",
    "save_audio",
    "calculate_snr",
    "load_image",
    "sobel_edge_detection",
    "plot_original_and_edge",
]
