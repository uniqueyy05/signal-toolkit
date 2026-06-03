"""图像边缘检测模块 — Sobel 算子实现高通滤波思想。"""

import numpy as np
import matplotlib.pyplot as plt

import cv2  # type: ignore[import-untyped]


def load_image(file_path: str) -> np.ndarray:
    """加载图像，返回 RGB 格式的 numpy 数组。

    Args:
        file_path: 图像文件路径。

    Returns:
        RGB 格式的 numpy 数组，形状为 (H, W, 3)。

    Raises:
        FileNotFoundError: 如果无法加载图像文件。
    """
    img = cv2.imread(file_path)
    if img is None:
        raise FileNotFoundError(f"无法加载图像: {file_path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def sobel_edge_detection(img: np.ndarray) -> np.ndarray:
    """对输入图像执行 Sobel 边缘检测（x + y 方向合成）。

    Args:
        img: RGB 格式的 numpy 数组，形状为 (H, W, 3)。

    Returns:
        边缘图，uint8 灰度图像，形状为 (H, W)。
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    edge = np.sqrt(sobel_x**2 + sobel_y**2)
    edge = (edge / edge.max() * 255).astype(np.uint8)
    return edge


def plot_original_and_edge(img: np.ndarray, edge_img: np.ndarray) -> None:
    """并排显示原始图像与边缘检测结果。

    Args:
        img: RGB 格式的 numpy 数组。
        edge_img: 边缘图（灰度），uint8 格式。
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(img)
    axes[0].set_title("Original Image")
    axes[0].axis("off")
    axes[1].imshow(edge_img, cmap="gray")
    axes[1].set_title("Sobel Edge Detection")
    axes[1].axis("off")
    plt.tight_layout()
    plt.show()
