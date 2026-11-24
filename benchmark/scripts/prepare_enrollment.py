#!/usr/bin/env python3
"""按固定 manifest 从 LibriSpeech test-clean 重建随包 Libri2Mix enroll。"""
import argparse
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from evaluation.evaluate import enroll_tables
from scripts.enrollment import provided_path, rebuild_enrollment, validate_enrollment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--librispeech-root', type=Path, required=True,
                        help='包含 test-clean/ 的 LibriSpeech 根目录')
    parser.add_argument('--output-dir', type=Path, default=BASE/'dataset/Libri2Mix/enroll')
    args = parser.parse_args()
    root = args.librispeech_root.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    representatives = {}
    for table in enroll_tables(['libri2mix']).values():
        for entry in table.values():
            key = entry['enroll_utterance_id']
            if (key in representatives and representatives[key]['saved_enroll_pcm16_sha256']
                    != entry['saved_enroll_pcm16_sha256']):
                raise ValueError(f'同名 enroll 的 manifest 内容不一致：{key}')
            representatives.setdefault(key, entry)
    created = reused = 0
    for entry in representatives.values():
        destination = provided_path(output, entry)
        if destination.exists():
            validate_enrollment(destination, entry)
            reused += 1
        else:
            rebuild_enrollment(root/entry['enroll_source_relpath'], destination, entry)
            created += 1
    print(f'固定 enroll 已就绪：{len(representatives)} 条；新建 {created}，核验并复用 {reused}；{output}')


if __name__ == '__main__':
    main()
