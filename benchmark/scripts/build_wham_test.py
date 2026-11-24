#!/usr/bin/env python3
"""调用已核验的官方配方，仅生成 WHAM/WHAMR 的 16 kHz min/tt。"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys

from dataset_layout import BASE, require_empty_destination


ENTRY_SHA256 = {
    # 由已核验官方压缩包中的入口文件计算；通过本目录下载工具获取。
    "wham": "915ada13bb56e3f179606065a6377ac69e4cc8ac7bab400f7a5a76faa20719ea",
    "whamr": "a8d187272d6890050d34c589c185219b2bd921d09247256c468eb8cbf090b25a",
}


class SelectWhamTest(ast.NodeTransformer):
    """只缩小三个外层循环的遍历范围，保留全部音频处理语句。"""

    def __init__(self):
        self.changed = 0

    def visit_For(self, node):
        selections = {
            "splt": (["tr", "cv", "tt"], ["tt"]),
            "sr_dir": (["16k", "8k"], ["16k"]),
            "datalen_dir": (["max", "min"], ["min"]),
        }
        if isinstance(node.target, ast.Name) and node.target.id in selections:
            original, selected = selections[node.target.id]
            if ast.literal_eval(node.iter) != original:
                raise ValueError(f"官方循环结构变化: {node.target.id}")
            node.iter = ast.List(elts=[ast.Constant(value) for value in selected], ctx=ast.Load())
            self.changed += 1
        return self.generic_visit(node)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=ENTRY_SHA256)
    parser.add_argument("--recipe-root", type=Path, required=True)
    parser.add_argument("--wsj0-root", type=Path, required=True, help="与官方参数一致：包含 wsj0/ 的目录")
    parser.add_argument("--noise-root", type=Path, required=True, help="包含 metadata/、tt/ 的 wham_noise 目录")
    parser.add_argument("--output", type=Path, help="输出根目录，默认使用本项目的 dataset/WHAM 或 dataset/WHAMR")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    recipe = args.recipe_root.expanduser().resolve()
    entry = recipe / "create_wham_from_scratch.py"
    wsj = args.wsj0_root.expanduser().resolve()
    noise = args.noise_root.expanduser().resolve()
    output = (args.output or BASE / "dataset" / args.variant.upper()).expanduser().absolute()
    print(f"官方入口: {entry}\nWSJ0: {wsj}\n噪声: {noise}\n输出: {output}")
    print("仅选择 tt、16k、min、单声道；不改变官方混音公式。")
    if args.dry_run:
        return
    source = entry.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != ENTRY_SHA256[args.variant]:
        raise ValueError("官方入口指纹不符；请使用 download_official.py 获取固定脚本包")
    if not (wsj / "wsj0").is_dir():
        raise FileNotFoundError(f"官方配方要求此目录存在: {wsj / 'wsj0'}")
    for relative in ("tt", "metadata/scaling_tt.npz"):
        if not (noise / relative).exists():
            raise FileNotFoundError(noise / relative)
    require_empty_destination(output)
    tree = ast.parse(source, filename=str(entry))
    if args.variant == "wham":
        selector = SelectWhamTest()
        tree = selector.visit(tree)
        if selector.changed != 3:
            raise ValueError(f"预期缩小三个官方循环，实际 {selector.changed}")
        ast.fix_missing_locations(tree)
    previous_cwd = Path.cwd()
    sys.path.insert(0, str(recipe))
    output.mkdir(parents=True, exist_ok=True)
    namespace = {"__name__": "_official_wham_recipe", "__file__": str(entry)}
    try:
        os.chdir(recipe)
        exec(compile(tree, str(entry), "exec"), namespace)
        if args.variant == "whamr":
            namespace.update(SPLITS=["tt"], SAMPLE_RATES=["16k"], DATA_LEN=["min"], MONO=True)
        namespace["create_wham"](str(wsj), str(noise), str(output))
    finally:
        os.chdir(previous_cwd)
        sys.path.pop(0)
    target = "s1" if args.variant == "wham" else "s1_anechoic"
    count = len(list((output / "wav16k/min/tt" / target).glob("*.wav")))
    if count != 3000:
        raise RuntimeError(f"目标参考数量应为 3000，实际 {count}；此次构建不完整")
    # 官方配方保留原始计算，只在生成完成后移除固定目录层级。
    generated = output / "wav16k/min/tt"
    for child in list(generated.iterdir()):
        child.rename(output / child.name)
    for directory in (generated, output/"wav16k/min", output/"wav16k"):
        directory.rmdir()
    (output / "build_info.json").write_text(json.dumps({
        "variant": args.variant, "official_entry_sha256": digest,
        "split": "tt", "sample_rate": 16000, "mode": "min", "mono": True,
        "target_count": count,
        "selection": "仅收窄官方循环或配置，不修改音频计算；WSJ0 不随代码分发",
    }, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
