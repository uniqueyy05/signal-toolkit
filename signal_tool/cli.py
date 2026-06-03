"""命令行接口。"""

import argparse
import logging

from signal_tool.audio_processing import (
    load_audio,
    add_noise,
    lowpass_filter,
    plot_wave_and_spectrum,
)
from signal_tool.utils import calculate_snr, save_audio

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def cmd_audio(args: argparse.Namespace) -> None:
    """音频处理流程。

    Args:
        args: 解析后的命令行参数。
    """
    logger.info("加载音频: %s", args.input)
    wave = load_audio(args.input)
    logger.info("采样率: %d Hz", wave.framerate)
    plot_wave_and_spectrum(wave, "Original")

    noisy = add_noise(wave, noise_level=args.noise)
    plot_wave_and_spectrum(noisy, "Noisy")

    filtered = lowpass_filter(noisy, cutoff_freq=args.cutoff)
    plot_wave_and_spectrum(filtered, "Filtered")

    snr_noisy = calculate_snr(wave, noisy)
    snr_filtered = calculate_snr(wave, filtered)
    logger.info("加噪后 SNR: %.2f dB", snr_noisy)
    logger.info("滤波后 SNR: %.2f dB", snr_filtered)

    if args.output:
        save_audio(filtered, args.output)
        logger.info("结果已保存到: %s", args.output)


def cmd_image(args: argparse.Namespace) -> None:
    """图像边缘检测流程。

    Args:
        args: 解析后的命令行参数。
    """
    from signal_tool.image_processing import (
        load_image,
        sobel_edge_detection,
        plot_original_and_edge,
    )

    logger.info("加载图像: %s", args.input)
    img = load_image(args.input)
    edge = sobel_edge_detection(img)
    plot_original_and_edge(img, edge)


def main() -> None:
    """CLI 入口函数。"""
    parser = argparse.ArgumentParser(description="信号处理工具集 CLI")
    sub = parser.add_subparsers(dest="command")

    p_audio = sub.add_parser("audio", help="音频降噪处理")
    p_audio.add_argument("--input", required=True, help="输入 WAV 文件路径")
    p_audio.add_argument("--noise", type=float, default=0.2, help="噪声水平")
    p_audio.add_argument(
        "--cutoff", type=int, default=2500, help="低通滤波截止频率 Hz"
    )
    p_audio.add_argument("--output", help="输出文件路径")
    p_audio.set_defaults(func=cmd_audio)

    p_image = sub.add_parser("image", help="图像边缘检测")
    p_image.add_argument("--input", required=True, help="输入图像路径")
    p_image.set_defaults(func=cmd_image)

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
    else:
        args.func(args)


if __name__ == "__main__":
    main()
