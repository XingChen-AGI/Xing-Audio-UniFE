#!/usr/bin/env python3
"""从官方来源下载评测资产；仅使用标准库和 curl，不执行下载的代码。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import tarfile
import tempfile
import zipfile


WHAM_BUCKET = "https://my-bucket-a8b4b49c25c811ee9a7e8bba05fa24c7.s3.amazonaws.com"
PLC_BUCKET = (
    "https://crowdsourcedatapub.blob.core.windows.net/crowdsource-data/"
    "plc_challenge_data_downloads"
)
# 固定官方 WHAM 配方包的 SHA256；对应 MD5 与官方页面公布值一致。
RESOURCES = {
    "wham-scripts": (
        f"{WHAM_BUCKET}/wham_scripts.tar.gz",
        "8d1d0d284660d159af4a5ce9a6e6d8e9296ca7a8a3c29aebcf720b20b4683151",
    ),
    "whamr-scripts": (
        f"{WHAM_BUCKET}/whamr_scripts.tar.gz",
        "320741d21b8314a7f45beeca39d7e554aea6d7b6fe4786f3c639014875f584a0",
    ),
    "wham-noise": (f"{WHAM_BUCKET}/wham_noise.zip", None),
    "plc22-blind": (f"{PLC_BUCKET}/plc2022/blind.tar.gz", None),
    "plc22-reference": (f"{PLC_BUCKET}/plc2022/blind_set_reference.tar.gz", None),
    "plc24-val": (f"{PLC_BUCKET}/plc2024/plcchallenge24_val_v2.zip", None),
}
GROUPS = {
    "wham": ("wham-scripts",),
    "whamr": ("whamr-scripts",),
    "plc22": ("plc22-blind", "plc22-reference"),
    "plc24": ("plc24-val",),
    "plc": ("plc22-blind", "plc22-reference", "plc24-val"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def member_target(root: Path, name: str) -> Path:
    """拒绝路径穿越、绝对路径和 Windows 分隔符。"""
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or "\\" in name:
        raise ValueError(f"不安全的压缩包路径: {name}")
    target = root.joinpath(*relative.parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"压缩包路径越界: {name}")
    return target


def extract_archive(archive: Path, destination: Path, digest: str) -> None:
    """只向新目录解压；拒绝链接和设备文件，不覆盖已存在的数据。"""
    marker = destination / ".download_complete.json"
    if marker.is_file() and json.loads(marker.read_text()).get("sha256") == digest:
        print(f"复用已完成的解压目录: {destination}")
        return
    if destination.exists():
        raise FileExistsError(f"目标已存在且没有匹配的完成记录，请使用新目录: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # 解压异常时仅清理暂存目录；完整成功后才安装，重试不会遇到半成品目录。
    with tempfile.TemporaryDirectory(prefix='.extract_', dir=destination.parent) as temporary:
        staged = Path(temporary) / 'data'
        staged.mkdir()
        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as source:
                for member in source.infolist():
                    target = member_target(staged, member.filename)
                    if stat.S_ISLNK(member.external_attr >> 16):
                        raise ValueError(f"不接受压缩包中的符号链接: {member.filename}")
                    if member.is_dir():
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with source.open(member) as src, target.open("xb") as dst:
                            shutil.copyfileobj(src, dst)
        else:
            with tarfile.open(archive, "r|*") as source:
                for member in source:
                    target = member_target(staged, member.name)
                    if member.isdir():
                        target.mkdir(parents=True, exist_ok=True)
                    elif member.isfile():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with source.extractfile(member) as src, target.open("xb") as dst:
                            shutil.copyfileobj(src, dst)
                    else:
                        raise ValueError(f"不接受压缩包中的链接或特殊文件: {member.name}")
        (staged / marker.name).write_text(json.dumps({"sha256": digest}, indent=2) + "\n")
        if destination.exists():
            raise FileExistsError(f'目标在解压期间出现，拒绝覆盖: {destination}')
        staged.rename(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resource", choices=sorted(RESOURCES.keys() | GROUPS.keys()))
    parser.add_argument("--output", type=Path, required=True, help="下载工作目录，建议使用新目录")
    parser.add_argument("--extract", action="store_true", help="解压到 output/unpacked/<资源名>")
    parser.add_argument("--dry-run", action="store_true", help="仅打印计划，不联网、不创建目录")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    for key in GROUPS.get(args.resource, (args.resource,)):
        url, expected_sha256 = RESOURCES[key]
        archive = output / "archives" / url.rsplit("/", 1)[1]
        destination = output / "unpacked" / key
        print(f"[{key}] {url}\n  下载: {archive}")
        if args.extract:
            print(f"  解压: {destination}")
        if args.dry_run:
            continue
        archive.parent.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            partial = archive.with_name(archive.name + ".part")
            # curl 校验 TLS，HTTP 失败返回非零；中断后可按字节继续下载。
            subprocess.run([
                "curl", "--fail", "--location", "--retry", "3",
                "--connect-timeout", "30", "--continue-at", "-",
                "--output", str(partial), url,
            ], check=True)
            digest = sha256(partial)
            if expected_sha256 and digest != expected_sha256:
                raise ValueError(f"官方脚本包 SHA256 不匹配: {key}；保留 .part 供检查")
            partial.rename(archive)
        digest = sha256(archive)
        if expected_sha256 and digest != expected_sha256:
            raise ValueError(f"已有脚本包 SHA256 不匹配: {archive}")
        record = {"resource": key, "url": url, "sha256": digest,
                  "size_bytes": archive.stat().st_size,
                  "verification": "pinned_sha256" if expected_sha256 else "local_fingerprint_only"}
        archive.with_name(archive.name + ".source.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n"
        )
        if args.extract:
            extract_archive(archive, destination, digest)
    if args.resource in {"wham", "whamr", "wham-scripts", "whamr-scripts"}:
        print("仅获取生成脚本；WSJ0 需用户自行取得，噪声另选 wham-noise。构建命令见 README。")


if __name__ == "__main__":
    main()
