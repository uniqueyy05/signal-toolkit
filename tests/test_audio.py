"""音频处理模块单元测试。"""

import os
import tempfile
import warnings

import numpy as np
import pytest
from thinkdsp import SinSignal, Wave

from signal_tool.audio_processing import (
    add_noise,
    highpass_filter,
    load_audio,
    lowpass_filter,
    plot_wave_and_spectrum,
)
from signal_tool.utils import calculate_snr, save_audio

# 忽略 matplotlib 相关警告
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# 测试辅助工具
# ---------------------------------------------------------------------------

@pytest.fixture
def sine_wave() -> Wave:
    """创建一个 440 Hz 正弦波 Wave 对象供测试使用。"""
    signal = SinSignal(freq=440, amp=1.0, offset=0)
    return signal.make_wave(duration=0.5, start=0, framerate=11025)


@pytest.fixture
def temp_wav_file() -> str:
    """创建一个临时 WAV 文件，返回路径。"""
    signal = SinSignal(freq=440, amp=1.0, offset=0)
    wave = signal.make_wave(duration=0.5, start=0, framerate=11025)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        wave.write(f.name)
        temp_path = f.name
    yield temp_path
    os.unlink(temp_path)


# ---------------------------------------------------------------------------
# load_audio 测试
# ---------------------------------------------------------------------------

class TestLoadAudio:
    """测试 load_audio 函数。"""

    def test_load_existing_file(self, temp_wav_file: str) -> None:
        """加载存在的文件应返回 Wave 对象。"""
        wave = load_audio(temp_wav_file)
        assert wave is not None
        assert hasattr(wave, "ys")
        assert hasattr(wave, "framerate")
        assert wave.framerate > 0

    def test_load_nonexistent_file(self) -> None:
        """加载不存在的文件应抛出 FileNotFoundError。"""
        with pytest.raises(FileNotFoundError, match="音频文件不存在"):
            load_audio("/nonexistent/path/audio.wav")

    def test_load_invalid_wav(self) -> None:
        """加载非 WAV 文件应抛出 ValueError。"""
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(b"not a wav file")
            temp_path = f.name
        try:
            with pytest.raises(ValueError, match="无法解析音频文件"):
                load_audio(temp_path)
        finally:
            os.unlink(temp_path)


# ---------------------------------------------------------------------------
# add_noise 测试
# ---------------------------------------------------------------------------

class TestAddNoise:
    """测试 add_noise 函数。"""

    def test_noise_added(self, sine_wave: Wave) -> None:
        """添加噪声后信号应发生变化。"""
        noisy = add_noise(sine_wave, noise_level=0.5)
        assert len(noisy.ys) == len(sine_wave.ys)
        # 噪声幅度大的情况下，信号应该有明显变化
        assert not np.allclose(sine_wave.ys, noisy.ys)

    def test_noise_level_zero(self, sine_wave: Wave) -> None:
        """噪声水平为零时，信号应保持不变。"""
        noisy = add_noise(sine_wave, noise_level=0.0)
        assert np.allclose(sine_wave.ys, noisy.ys)

    def test_original_unchanged(self, sine_wave: Wave) -> None:
        """原始 Wave 对象不应被修改（不可变性）。"""
        original_ys = sine_wave.ys.copy()
        add_noise(sine_wave, noise_level=0.5)
        assert np.allclose(sine_wave.ys, original_ys)

    def test_snr_decreases_with_noise(self, sine_wave: Wave) -> None:
        """噪声越大，SNR 应该越低。"""
        noisy_low = add_noise(sine_wave, noise_level=0.01)
        noisy_high = add_noise(sine_wave, noise_level=0.5)
        snr_low = calculate_snr(sine_wave, noisy_low)
        snr_high = calculate_snr(sine_wave, noisy_high)
        assert snr_low > snr_high


# ---------------------------------------------------------------------------
# lowpass_filter 测试
# ---------------------------------------------------------------------------

class TestLowpassFilter:
    """测试 lowpass_filter 函数。"""

    def test_returns_wave(self, sine_wave: Wave) -> None:
        """应返回 Wave 对象。"""
        filtered = lowpass_filter(sine_wave, cutoff_freq=1000)
        assert hasattr(filtered, "ys")
        assert hasattr(filtered, "framerate")

    def test_preserves_length(self, sine_wave: Wave) -> None:
        """滤波后信号长度应保持不变（近似）。"""
        filtered = lowpass_filter(sine_wave, cutoff_freq=1000)
        # 长度可能有微小差异（FFT 处理），但应在 1% 以内
        assert abs(len(filtered.ys) - len(sine_wave.ys)) <= max(1, len(sine_wave.ys) * 0.01)


class TestHighpassFilter:
    """测试 highpass_filter 函数。"""

    def test_returns_wave(self, sine_wave: Wave) -> None:
        """应返回 Wave 对象。"""
        filtered = highpass_filter(sine_wave, cutoff_freq=1000)
        assert hasattr(filtered, "ys")
        assert hasattr(filtered, "framerate")


# ---------------------------------------------------------------------------
# calculate_snr 测试
# ---------------------------------------------------------------------------

class TestCalculateSNR:
    """测试 calculate_snr 函数。"""

    def test_identical_signals(self, sine_wave: Wave) -> None:
        """相同信号 SNR 应极高（100.0）。"""
        snr = calculate_snr(sine_wave, sine_wave)
        assert snr == 100.0

    def test_length_mismatch(self, sine_wave: Wave) -> None:
        """长度不一致应抛出 ValueError。"""
        signal2 = SinSignal(freq=880, amp=1.0, offset=0)
        wave2 = signal2.make_wave(duration=1.0, start=0, framerate=11025)
        with pytest.raises(ValueError, match="信号长度不一致"):
            calculate_snr(sine_wave, wave2)

    def test_noisy_signal_lower_snr(self, sine_wave: Wave) -> None:
        """含噪信号 SNR 应为有限值。"""
        noisy = add_noise(sine_wave, noise_level=0.1)
        snr = calculate_snr(sine_wave, noisy)
        assert snr < 100.0
        assert snr > 0.0


# ---------------------------------------------------------------------------
# save_audio 测试
# ---------------------------------------------------------------------------

class TestSaveAudio:
    """测试 save_audio 函数。"""

    def test_saves_file(self, sine_wave: Wave) -> None:
        """save_audio 应生成可被 load_audio 读取的文件。"""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_path = f.name
        try:
            save_audio(sine_wave, temp_path)
            assert os.path.isfile(temp_path)
            loaded = load_audio(temp_path)
            assert loaded.framerate == sine_wave.framerate
        finally:
            os.unlink(temp_path)
