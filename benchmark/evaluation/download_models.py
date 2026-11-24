#!/usr/bin/env python3
"""从官方来源获取固定版本评分模型，默认放入 evaluation/models。"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import shutil
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from scripts.download_official import extract_archive, sha256

HF_MODELS = {
    'whisper': ('openai/whisper-large-v3', '06f233fe06e710322aca913c1bc4249a0d71fce1'),
    'speechbert': ('microsoft/wavlm-large', 'c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c'),
    'lps': ('facebook/wav2vec2-lv-60-espeak-cv-ft', 'ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4'),
    'speaker': ('microsoft/wavlm-base-plus-sv', 'feb593a6c23c1cc3d9510425c29b0a14d2b07b1e'),
}
HF_FILES = {'whisper': ['README.md',
             'added_tokens.json',
             'config.json',
             'generation_config.json',
             'merges.txt',
             'model.safetensors',
             'normalizer.json',
             'preprocessor_config.json',
             'special_tokens_map.json',
             'tokenizer.json',
             'tokenizer_config.json',
             'vocab.json'],
 'speechbert': ['config.json', 'preprocessor_config.json', 'pytorch_model.bin'],
 'lps': ['README.md',
         'config.json',
         'preprocessor_config.json',
         'pytorch_model.bin',
         'special_tokens_map.json',
         'tokenizer_config.json',
         'vocab.json'],
 'speaker': ['README.md', 'config.json', 'preprocessor_config.json', 'pytorch_model.bin']}
DNS_REVISION = '591184a9fcb2cbdec02520fed81a32bbbf9d73ff'
UTMOS_REVISION = 'ed25eacbfa42b99156c36ebec67a733b5dbb9b79'
URLS = {
    'dnsmos': f'https://raw.githubusercontent.com/microsoft/DNS-Challenge/{DNS_REVISION}/DNSMOS/DNSMOS/sig_bak_ovr.onnx',
    'utmos_checkpoint': 'https://github.com/tarepan/SpeechMOS/releases/download/v1.0.0/utmos22_strong_step7459_v1.pt',
    'utmos_source': f'https://codeload.github.com/tarepan/SpeechMOS/zip/{UTMOS_REVISION}',
}
PINNED_HASHES = {
    'dnsmos': '269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd',
    'utmos_checkpoint': '38aa51ab79e2a4e09a1449758a4b37e9cbb2e8235a49662a732d33a9ba1e9bff',
}


def download(url, path, expected=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        part = path.with_name(path.name + '.part')
        subprocess.run(['curl', '--fail', '--location', '--retry', '3', '--continue-at', '-',
                        '--output', str(part), url], check=True)
        if expected is not None and sha256(part) != expected:
            raise ValueError(f'模型权重指纹不符: {part}')
        part.rename(path)
    digest = sha256(path)
    if expected is not None and digest != expected:
        raise ValueError(f'已有模型权重指纹不符: {path}')
    return digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=BASE / 'evaluation/models')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    root = args.output.expanduser().resolve()
    if args.dry_run:
        print(json.dumps({'huggingface': HF_MODELS, 'downloads': URLS, 'output': str(root)}, indent=2))
        return
    from huggingface_hub import HfApi, snapshot_download
    root.mkdir(parents=True, exist_ok=True)
    config = {}
    for key, (repo, revision) in HF_MODELS.items():
        destination = root / key
        files = HfApi().list_repo_files(repo, revision=revision)
        selected = HF_FILES[key]
        if not selected or set(selected) - set(files):
            raise FileNotFoundError(f'固定版本与发布文件清单不符: {repo}@{revision}')
        snapshot_download(repo, revision=revision, local_dir=destination,
                          allow_patterns=selected)
        config[key] = key
    config['dnsmos'] = 'dnsmos/sig_bak_ovr.onnx'
    download(URLS['dnsmos'], root/config['dnsmos'], PINNED_HASHES['dnsmos'])
    config['utmos_checkpoint'] = 'utmos/utmos22_strong_step7459_v1.pt'
    download(URLS['utmos_checkpoint'], root/config['utmos_checkpoint'], PINNED_HASHES['utmos_checkpoint'])
    archive = BASE/'work/model_downloads'/f'SpeechMOS-{UTMOS_REVISION}.zip'
    source_sha = download(URLS['utmos_source'], archive)
    source_dir = root/'utmos/source'
    if not source_dir.exists():
        with tempfile.TemporaryDirectory(dir=root/'utmos') as temporary:
            unpacked = Path(temporary)/'unpacked'
            extract_archive(archive, unpacked, source_sha)
            shutil.copytree(unpacked/f'SpeechMOS-{UTMOS_REVISION}', source_dir,
                            ignore=shutil.ignore_patterns('.github', '.devcontainer', '__pycache__', '.cache'))
    config['utmos_source'] = 'utmos/source'
    (root/'models.json').write_text(json.dumps(config, indent=2)+'\n')
    print(f'模型配置: {root / "models.json"}')


if __name__ == '__main__':
    main()
