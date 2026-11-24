"""UniFE 单文件/目录推理：默认 SR，提供 --enrollment 时执行 TSE。"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from unife import SAMPLE_RATE, UniFE
from unife.chunking import SINGLE_PASS_LIMIT_SAMPLES, chunk_spans
from unife.runtime import prepare_enrollment


def read_audio(path):
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"{path}: 要求 {SAMPLE_RATE} Hz，实际为 {sample_rate} Hz")
    return audio.mean(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="16 kHz WAV 文件或目录（递归搜索）")
    parser.add_argument("output", type=Path, help="输出 WAV 文件或目录")
    parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().parent / "weights")
    parser.add_argument("--enrollment", type=Path, help="至少 3 秒的参考 WAV；不足 5 秒补零，超过 5 秒取前 5 秒；目录模式共用")
    parser.add_argument("--device", default="cpu", help="cpu、cuda 或 cuda:0")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="最大生成步数；默认按分块长度自动计算（交错 token 帧数 +4），同批取最大值")
    parser.add_argument(
        "--chunk-batch-size", "--batch-size", type=int, default=1,
        help="长音频每批并行生成的分块数；大于 1 可加速，但需要额外显存",
    )
    parser.add_argument("--threads", type=int, default=4, help="CPU 线程数")
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖已有输出")
    args = parser.parse_args()
    if args.threads < 1 or (args.max_steps is not None and args.max_steps < 5) or args.chunk_batch_size < 1:
        parser.error("--threads 和 --chunk-batch-size 必须大于 0，--max-steps 至少为 5")
    torch.set_num_threads(args.threads)
    if not args.input.exists():
        parser.error(f"输入不存在: {args.input}")
    is_file = args.input.is_file()
    inputs = [args.input] if is_file else sorted(
        p for p in args.input.rglob("*") if p.is_file() and p.suffix.lower() == ".wav"
    )
    if not inputs:
        parser.error("输入目录没有 WAV 文件")
    output_file = is_file and args.output.suffix.lower() == ".wav"
    if not is_file and args.output.suffix.lower() == ".wav":
        parser.error("目录输入必须对应目录输出")
    if not is_file and (args.output.resolve() == args.input.resolve() or args.input.resolve() in args.output.resolve().parents):
        parser.error("输出目录应位于输入目录之外")
    pairs = [(p, args.output if output_file else args.output / (p.name if is_file else p.relative_to(args.input))) for p in inputs]
    for source, target in pairs:
        if source.resolve() == target.resolve():
            parser.error("输入和输出不能是同一文件")
        if target.exists() and not args.overwrite:
            parser.error(f"输出已存在: {target}；如需覆盖请使用 --overwrite")
    try:
        reference = prepare_enrollment(read_audio(args.enrollment)) if args.enrollment else None
    except ValueError as error:
        parser.error(str(error))
    model = UniFE(args.weights, device=args.device, precision=args.precision)
    for source, target in pairs:
        waveform = read_audio(source)
        if len(waveform) > SINGLE_PASS_LIMIT_SAMPLES:
            print(
                f"长音频 {source.name}：{len(chunk_spans(len(waveform)))} 个分块，"
                f"每批最多 {args.chunk_batch_size} 块。", flush=True,
            )
        result = model.enhance(
            waveform, reference, max_steps=args.max_steps,
            chunk_batch_size=args.chunk_batch_size,
        ).numpy()
        target.parent.mkdir(parents=True, exist_ok=True)
        # 与评测入口一致保存 PCM16；生成样本数由模型决定。
        sf.write(target, np.clip(result, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
        print(f"已保存 {target}（{len(result) / SAMPLE_RATE:.2f} 秒）", flush=True)


if __name__ == "__main__":
    main()
