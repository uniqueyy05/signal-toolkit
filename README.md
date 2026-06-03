# Signal Toolkit (信号处理工具集)

**Python audio & image signal processing toolkit — built on ThinkDSP**

基于 [ThinkDSP](https://github.com/AllenDowney/ThinkDSP) 的信号处理教学与原型开发工具集，提供音频处理（加载、加噪、滤波、可视化）和图像边缘检测（Sobel 算子）功能。

---

## 功能清单

### 音频处理
- `load_audio` — 加载 WAV 文件
- `add_noise` — 添加高斯白噪声
- `lowpass_filter` — 低通滤波
- `highpass_filter` — 高通滤波
- `plot_wave_and_spectrum` — 绘制波形与频谱
- `calculate_snr` — 计算信噪比 (SNR)
- `save_audio` — 保存音频文件

### 图像处理
- `load_image` — 加载图像（RGB 格式）
- `sobel_edge_detection` — Sobel 边缘检测
- `plot_original_and_edge` — 并排显示原图与边缘图

---

## 安装

```bash
cd signal-toolkit
pip install -e .
```

依赖项（自动安装）：
- numpy >= 1.24
- scipy >= 1.10
- matplotlib >= 3.7
- opencv-python >= 4.5
- soundfile >= 0.12

---

## CLI 使用示例

### 音频降噪处理

```bash
# 基本用法：加载音频 → 加噪 → 低通滤波 → 显示波形/频谱
signal-tool audio --input sounds/sounds/test.wav --noise 0.2 --cutoff 2500

# 保存滤波结果
signal-tool audio --input sounds/sounds/test.wav --noise 0.2 --cutoff 2500 --output result.wav
```

### 图像边缘检测

```bash
signal-tool image --input path/to/image.png
```

---

## API 使用示例

```python
from signal_tool import (
    load_audio, add_noise, lowpass_filter,
    plot_wave_and_spectrum, calculate_snr, save_audio,
    load_image, sobel_edge_detection, plot_original_and_edge,
)

# 音频处理
wave = load_audio("sounds/sounds/test.wav")
plot_wave_and_spectrum(wave, "Original")

noisy = add_noise(wave, noise_level=0.2)
snr = calculate_snr(wave, noisy)
print(f"SNR after noise: {snr} dB")

filtered = lowpass_filter(noisy, cutoff_freq=2500)
snr_clean = calculate_snr(wave, filtered)
print(f"SNR after filter: {snr_clean} dB")

save_audio(filtered, "result.wav")

# 图像处理
img = load_image("photo.png")
edge = sobel_edge_detection(img)
plot_original_and_edge(img, edge)
```

---

## 技术栈

| 组件 | 技术 |
|------|------|
| 音频处理核心 | ThinkDSP (Allen B. Downey) |
| 科学计算 | NumPy, SciPy |
| 可视化 | Matplotlib |
| 图像处理 | OpenCV (cv2) |
| 音频 I/O | SoundFile |
| 测试框架 | pytest |
| 构建系统 | setuptools |

---

## 目录结构

```
signal-toolkit/
├── signal_tool/               # 主包
│   ├── __init__.py            # 公共 API 导出
│   ├── audio_processing.py    # 音频处理
│   ├── image_processing.py    # 图像边缘检测
│   ├── utils.py               # 工具函数 (SNR, 保存)
│   └── cli.py                 # 命令行接口
├── thinkdsp/                  # ThinkDSP 第三方库
│   └── thinkdsp/
│       ├── thinkdsp.py        # DSP 核心
│       ├── thinkplot.py       # 绘图工具
│       ├── thinkstats2.py     # 统计工具
│       └── noise.py           # 噪声分析
├── sounds/                    # 测试音频
│   └── sounds/
│       └── test.wav
├── tests/                     # 单元测试
│   ├── __init__.py
│   ├── test_audio.py
│   └── test_image.py
├── pyproject.toml             # 项目配置
└── README.md
```

---

## ThinkDSP 版权声明

This project includes code from [ThinkDSP](https://github.com/AllenDowney/ThinkDSP) by Allen B. Downey, available from [greenteapress.com](https://greenteapress.com/think-dsp/).

```
Copyright 2013-2014 Allen B. Downey
License: MIT License (https://opensource.org/licenses/MIT)
```

---

## License

MIT License
