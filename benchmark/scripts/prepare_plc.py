#!/usr/bin/env python3
"""下载官方 PLC 数据包，在新目录整理为本 benchmark 使用的布局，不重采样音频。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from dataset_layout import BASE, install_staged_directory, require_empty_destination


def prepare(variant: str, unpacked: Path, dataset_dir: Path, *, paired_only: bool = False):
    if paired_only and variant != "plc24":
        raise ValueError("--paired-only 仅适用于 PLC 2024")
    destination = dataset_dir / ("PLC2022" if variant == "plc22" else "PLC2024")
    require_empty_destination(destination)
    if variant == "plc22":
        inputs = unpacked / "plc22-blind/blind/lossy_signals"
        references = unpacked / "plc22-reference/X_CleanReference"
        transcript = unpacked / "plc22-reference/transcriptions.csv"
        paired = sorted(p.name for p in references.glob("*.wav"))
        if set(paired) != {p.name for p in inputs.glob("*.wav")}:
            raise ValueError("PLC 2022 输入与参考文件集合不一致")
    else:
        source = unpacked / "plc24-val/plcchallenge24_val_v2"
        inputs, references = source / "val_lossy", source / "val_clean"
        metadata = next((source / name for name in ("val_metal.csv", "val_meta.csv")
                         if (source / name).is_file()), None)
        if metadata is None:
            raise FileNotFoundError("未找到官方 PLC 2024 metadata CSV")
        with metadata.open(encoding="utf-8-sig", newline="") as handle:
            paired = [row["filename"] for row in csv.DictReader(handle)]
        if len(paired) != len(set(paired)) or any(Path(name).name != name for name in paired):
            raise ValueError("PLC 2024 metadata 文件名重复或包含目录")
        if set(paired) != {p.name for p in references.glob("*.wav")}:
            raise ValueError("PLC 2024 metadata 与参考集合不一致")
        if not set(paired) <= {p.name for p in inputs.glob("*.wav")}:
            raise ValueError("PLC 2024 metadata 缺少对应输入")
    if not inputs.is_dir() or not references.is_dir() or not paired:
        raise FileNotFoundError("官方数据尚未完整解压，或没有配对音频")
    dataset_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare_plc_", dir=dataset_dir) as work:
        staged = Path(work) / destination.name
        staged.mkdir()
        if variant == "plc22":
            shutil.copytree(inputs, staged / "lossy_signals")
            shutil.copytree(references, staged / "CleanReference")
            if transcript.is_file():
                shutil.copy2(transcript, staged / "transcriptions.csv")
        else:
            shutil.copytree(references, staged / "val_clean")
            if paired_only:
                (staged / "val_lossy").mkdir()
                for name in paired:
                    shutil.copy2(inputs / name, staged / "val_lossy" / name)
            else:
                shutil.copytree(inputs, staged / "val_lossy")
            shutil.copy2(metadata, staged / metadata.name)
            if (source / "README.txt").is_file():
                shutil.copy2(source / "README.txt", staged / "README.txt")
        selected = set(paired) if paired_only else {p.name for p in inputs.glob("*.wav")}
        unpaired = sorted(selected - set(paired))
        (staged / "paired_files.txt").write_text("".join(name + "\n" for name in sorted(paired)))
        (staged / "unpaired_files.txt").write_text("".join(name + "\n" for name in unpaired))
        summary = {"dataset": variant, "input_count": len(selected), "paired_count": len(paired),
                   "unpaired_count": len(unpaired), "paired_only": paired_only,
                   "audio_processing": "byte-preserving copy, no resampling",
                   "official_source": "https://github.com/microsoft/PLC-Challenge"}
        (staged / "preparation.json").write_text(json.dumps(summary, indent=2) + "\n")
        install_staged_directory(staged, destination)
    return destination, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("plc22", "plc24"))
    parser.add_argument("--work-dir", type=Path, default=BASE / "work/plc", help="官方压缩包及解压文件的工作目录")
    parser.add_argument("--dataset-dir", type=Path, default=BASE / "dataset", help="数据集的父目录，默认使用本项目的 dataset/")
    parser.add_argument("--from-unpacked", type=Path, help="复用 download_official.py 的 unpacked，跳过联网")
    parser.add_argument("--paired-only", action="store_true", help="PLC 2024 只整理 metadata 定义的配对主集")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.paired_only and args.variant != "plc24":
        parser.error("--paired-only 仅适用于 plc24")
    work = args.work_dir.expanduser().resolve()
    unpacked = args.from_unpacked.expanduser().resolve() if args.from_unpacked else work / "unpacked"
    command = [sys.executable, str(Path(__file__).with_name("download_official.py")),
               args.variant, "--output", str(work), "--extract"]
    if args.dry_run:
        if not args.from_unpacked:
            subprocess.run(command + ["--dry-run"], check=True)
        print(f"整理来源: {unpacked}\n输出父目录: {args.dataset_dir.resolve()}\n仅配对集: {args.paired_only}")
        return
    if not args.from_unpacked:
        destination = args.dataset_dir / ("PLC2022" if args.variant == "plc22" else "PLC2024")
        require_empty_destination(destination)
        subprocess.run(command, check=True)
    destination, summary = prepare(args.variant, unpacked, args.dataset_dir.expanduser().resolve(),
                                   paired_only=args.paired_only)
    print(destination)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
