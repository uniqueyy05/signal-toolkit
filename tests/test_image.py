"""图像处理模块单元测试。"""

import os
import tempfile
import warnings

import cv2
import numpy as np
import pytest

from signal_tool.image_processing import (
    load_image,
    plot_original_and_edge,
    sobel_edge_detection,
)

# 忽略 matplotlib 相关警告
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# 测试辅助工具
# ---------------------------------------------------------------------------

@pytest.fixture
def rgb_image() -> np.ndarray:
    """创建一个 100x100 RGB 测试图像（灰度渐变 + 彩色条纹）。"""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    # 水平渐变
    for x in range(100):
        img[:, x, :] = int(x * 255 / 100)
    # 彩色竖条纹
    img[20:40, 20:80, 0] = 255  # 红色条纹
    img[60:80, 20:80, 1] = 255  # 绿色条纹
    return img


@pytest.fixture
def temp_image_file() -> str:
    """创建一个临时 PNG 图像文件。"""
    img = np.zeros((50, 50, 3), dtype=np.uint8)
    img[10:40, 10:40] = [200, 100, 50]  # 彩色方块
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        cv2.imwrite(f.name, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        temp_path = f.name
    yield temp_path
    os.unlink(temp_path)


# ---------------------------------------------------------------------------
# load_image 测试
# ---------------------------------------------------------------------------

class TestLoadImage:
    """测试 load_image 函数。"""

    def test_load_existing_image(self, temp_image_file: str) -> None:
        """加载存在的图像应返回 RGB numpy 数组。"""
        img = load_image(temp_image_file)
        assert isinstance(img, np.ndarray)
        assert img.ndim == 3
        assert img.shape[2] == 3  # RGB 三通道
        assert img.dtype == np.uint8

    def test_load_nonexistent_file(self) -> None:
        """加载不存在的文件应抛出 FileNotFoundError。"""
        with pytest.raises(FileNotFoundError, match="无法加载图像"):
            load_image("/nonexistent/path/image.png")

    def test_load_invalid_file(self) -> None:
        """加载非图像文件应抛出 FileNotFoundError。"""
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(b"not an image")
            temp_path = f.name
        try:
            with pytest.raises(FileNotFoundError, match="无法加载图像"):
                load_image(temp_path)
        finally:
            os.unlink(temp_path)


# ---------------------------------------------------------------------------
# sobel_edge_detection 测试
# ---------------------------------------------------------------------------

class TestSobelEdgeDetection:
    """测试 sobel_edge_detection 函数。"""

    def test_output_shape(self, rgb_image: np.ndarray) -> None:
        """输出应为单通道灰度图，空间尺寸与输入一致。"""
        edge = sobel_edge_detection(rgb_image)
        assert isinstance(edge, np.ndarray)
        assert edge.ndim == 2  # 单通道
        assert edge.shape == (100, 100)
        assert edge.dtype == np.uint8

    def test_uniform_image_zero_edge(self) -> None:
        """纯色图像边缘检测结果应全为零。"""
        uniform = np.ones((50, 50, 3), dtype=np.uint8) * 128
        edge = sobel_edge_detection(uniform)
        assert np.all(edge == 0)

    def test_edge_detection_detects_gradients(self, rgb_image: np.ndarray) -> None:
        """有梯度的图像应检测到非零边缘。"""
        edge = sobel_edge_detection(rgb_image)
        assert edge.max() > 0  # 应存在边缘

    def test_output_in_range(self, rgb_image: np.ndarray) -> None:
        """输出像素值应在 0-255 范围内。"""
        edge = sobel_edge_detection(rgb_image)
        assert edge.min() >= 0
        assert edge.max() <= 255


# ---------------------------------------------------------------------------
# plot_original_and_edge 测试
# ---------------------------------------------------------------------------

class TestPlotOriginalAndEdge:
    """测试 plot_original_and_edge 函数（仅验证调用不崩溃）。"""

    def test_does_not_raise(self, rgb_image: np.ndarray) -> None:
        """调用函数不应抛出异常。"""
        edge = sobel_edge_detection(rgb_image)
        import matplotlib
        matplotlib.use("Agg")  # 非交互后端，避免弹窗
        plot_original_and_edge(rgb_image, edge)
