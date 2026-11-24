#!/usr/bin/env python3
"""创建数据集目录并安装准备完成的音频。"""

from __future__ import annotations

from pathlib import Path


BASE = Path(__file__).resolve().parents[1]
DATASET_NAMES = {
    'libri2mix': 'Libri2Mix', 'ears_wham': 'EARS-WHAM', 'ears_reverb': 'EARS-Reverb',
    'plc22': 'PLC2022', 'plc24': 'PLC2024', 'wham': 'WHAM', 'whamr': 'WHAMR',
    'md': 'MultiDistortion_evalset',
}


def source_path(root: Path, dataset: str, relative: str) -> Path:
    """将清单路径映射到精简目录或官方目录。"""
    path = root / relative
    if path.is_file():
        return path
    parts = Path(relative).parts
    prefix = 'test' if dataset == 'libri2mix' else 'tt' if dataset in ('wham', 'whamr') else None
    return root.joinpath(*parts[1:]) if parts and parts[0] == prefix else path


def output_relpath(pair: dict) -> str:
    """单条件数据集省略重复的条件层；保留 EARS 说话人和多条件数据集的条件层。"""
    name = DATASET_NAMES[pair['dataset']]
    if pair['dataset'] in ('libri2mix', 'wham', 'whamr', 'md'):
        return (Path(name)/pair['condition']/pair['file']).as_posix()
    return (Path(name)/pair['file']).as_posix()


def require_empty_destination(destination: Path) -> None:
    """允许空目录或仅含空 .gitkeep 的目录，拒绝覆盖数据或链接。"""
    if destination.is_symlink():
        raise FileExistsError(f"目标不能为软链接: {destination}")
    if not destination.exists():
        return
    if not destination.is_dir():
        raise FileExistsError(f"目标不是目录: {destination}")
    for child in destination.iterdir():
        if (child.name != ".gitkeep" or child.is_symlink()
                or not child.is_file() or child.stat().st_size != 0):
            raise FileExistsError(f"目标已有内容，拒绝覆盖: {destination}")


def install_staged_directory(staged: Path, destination: Path) -> None:
    """安装同一文件系统上的暂存目录，并保留仓库目录占位文件。"""
    require_empty_destination(destination)
    (staged / ".gitkeep").touch()
    marker = destination / ".gitkeep"
    had_marker = marker.exists()
    if had_marker:
        marker.unlink()
    try:
        # POSIX rename 可原子替换空目录；已有非空数据不会被替换。
        staged.rename(destination)
    except Exception:
        if had_marker and destination.is_dir() and not marker.exists():
            marker.touch()
        raise
