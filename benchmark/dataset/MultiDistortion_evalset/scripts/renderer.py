"""按固定配方合成和校验 MultiDistortion（MD）数据集。"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import numpy as np
from scipy.signal import fftconvolve
import soundfile as sf
from audio_effects import detect_non_silence, bandwidth_limitation, clipping, packet_loss, peak_after_rir

SR = 16000
DATASETS = ("AIShell3", "ABCS_AC_only", "EARS", "VCTK", "Libri2Mix")
CONDITIONS = ("denoising", "dereverberation", "interference", "bandwidth_limitation", "clipping", "packet_loss", "combined")
LAYOUT_VERSION = "distortion_first_v1"
OUTPUT_POLICY = {"subtype": "PCM_16", "peak_normalization_threshold": 1.0,
                 "normalized_peak": 0.8, "quantization": "round_to_nearest_even_then_int16"}


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    os.replace(temporary, path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audio_hash(audio):
    return hashlib.sha256(np.asarray(audio, dtype="<f4").tobytes()).hexdigest()


def read_mono(path, expected_rate=SR):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != expected_rate or audio.shape[1] != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError(f"音频格式或数值异常: {path}")
    return audio[:, 0]


def finalize_audio(audio):
    """仅将超出 1 的绝对峰值缩放到 0.8，再确定性量化为 PCM16。"""
    audio = np.asarray(audio, dtype=np.float32)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("输出波形为空或含非有限值")
    peak = float(np.max(np.abs(audio)))
    gain = 0.8 / peak if peak > 1.0 else 1.0
    codes = np.clip(np.rint(audio.astype(np.float64) * gain * 32768), -32768, 32767).astype(np.int16)
    decoded = codes.astype(np.float32) / 32768
    return decoded, {**OUTPUT_POLICY, "input_peak": peak, "gain": gain,
                     "stored_peak": float(np.max(np.abs(decoded)))}


def verify_output_processing(audio, processing):
    if not processing or any(processing.get(k) != v for k, v in OUTPUT_POLICY.items()):
        raise ValueError("缺少一致的 PCM16 输出规则")
    peak = processing["input_peak"]
    expected_gain = 0.8 / peak if peak > 1 else 1.0
    stored_peak = float(np.max(np.abs(audio)))
    if (processing["gain"] != expected_gain or processing["stored_peak"] != stored_peak
            or abs(stored_peak - peak * expected_gain) > 1 / 32768):
        raise ValueError("峰值归一化或量化统计不一致")


def save_audio(path, audio):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".render_", suffix=".wav", dir=path.parent)
    os.close(fd)
    try:
        decoded, _ = finalize_audio(audio)
        codes = np.rint(decoded.astype(np.float64) * 32768).astype(np.int16)
        sf.write(temporary, codes, SR, subtype="PCM_16")
        # mkstemp 默认为 0600；发布音频须允许其他用户和播放器读取。
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()


def active_std(audio):
    array = np.asarray(audio, dtype=np.float64)[None, :]
    selected = array[detect_non_silence(array)]
    value = float(np.std(selected))
    if not np.isfinite(value) or value <= 1e-10:
        raise ValueError("混合分量没有有效活动段能量")
    return value


def verify_asset(root, reference):
    audio = read_mono(root / reference["file"])
    if (sf.info(root / reference["file"]).subtype != "PCM_16"
            or len(audio) != reference["frames"] or audio_hash(audio) != reference["audio_sha256"]):
        raise ValueError(f"冻结素材校验失败: {reference['file']}")
    verify_output_processing(audio, reference.get("storage_processing"))
    return audio


def interference_audio(root, reference, frames):
    audio = read_mono(root / reference["clean_file"])
    if audio_hash(audio) != reference["source_audio_sha256"]:
        raise ValueError("干扰说话人素材发生改变")
    indices = (np.arange(frames) + reference["start_sample"]) % len(audio)
    return audio[indices]


def read_dry_source(row, root):
    """输入仿真始终从干声出发，不能从早期响应目标再次卷积。"""
    clean = read_mono(root / row.get("source_clean_file", row["clean_file"]))
    expected = row.get("source_clean_audio_sha256", row["clean_audio_sha256"])
    if audio_hash(clean) != expected or len(clean) != row["frames"]:
        raise ValueError(f"干声源被更改: {row['utt_id']}")
    return clean


def convolve_with_history(audio, rir, history=None):
    """完整因果卷积后按原时间轴取 N 点；历史必须覆盖 M-1 点。"""
    if history is None:
        return fftconvolve(audio, rir, mode="full")[:len(audio)].astype(np.float32)
    if len(history) != len(rir) - 1:
        raise ValueError("混响历史长度与 RIR 不一致")
    return fftconvolve(np.concatenate((history, audio)), rir, mode="full")[
        len(history):len(history) + len(audio)].astype(np.float32)


def load_reverb_kernel(step, root):
    rir = verify_asset(root, step["asset"])
    if "rir_peak_normalization" in step:
        normalization = step["rir_peak_normalization"]
        divisor = float(np.max(np.abs(rir)) + 1e-5)
        if (normalization["policy"] != "global_abs_peak" or normalization["epsilon"] != 1e-5
                or normalization["divisor"] != divisor):
            raise ValueError("RIR 峰值归一化记录与冻结素材不一致")
        rir = rir / np.float32(divisor)
    return rir


def render_target(row, root, record_processing=False):
    """只给目标说话人施加早期 RIR；不包含干扰、噪声或其他失真。"""
    dry = read_dry_source(row, root)
    recipe = row.get("target_recipe")
    if recipe is None:
        return dry
    step = next(s for s in row["recipe"]["steps"] if s["name"] == "reverberation")
    rir = load_reverb_kernel(step, root).copy()
    if recipe["type"] == "early_rir" and recipe["early_frames"] == round(0.05 * SR):
        rir[recipe["early_frames"]:] = 0
    elif recipe["type"] == "peak_after_rir":
        rir, end = peak_after_rir(rir, recipe["peak_sample"], recipe["target_after_peak_ms"], SR)
        if end != recipe["end_sample_exclusive"]:
            raise ValueError("峰后目标 RIR 的终点不一致")
    else:
        raise ValueError("未知早期目标规则")
    history = verify_asset(root, recipe["history"]) * recipe["history"].get("scale", 1.0)
    target, processing = finalize_audio(convolve_with_history(dry, rir, history))
    if record_processing:
        row["target_processing"] = processing
    elif processing != row.get("target_processing"):
        raise ValueError("早期响应目标的保存记录与重建结果不一致")
    return target


def apply_recipe(row, root, record_gains=False):
    clean = read_dry_source(row, root)
    noisy = clean.copy()
    for step in row["recipe"]["steps"]:
        operation = step["name"]
        if operation in ("noise", "interference"):
            additive = (verify_asset(root, step["asset"]) if operation == "noise"
                        else interference_audio(root, step["source"], len(clean)))
            if record_gains:
                step["gain"] = 10 ** (-step["ratio_db"] / 20) * active_std(noisy) / (active_std(additive) + 1e-10)
                step["signal_active_std"] = active_std(noisy)
                step["additive_active_std"] = active_std(additive)
            noisy = (noisy.astype(np.float64) + additive.astype(np.float64) * step["gain"]).astype(np.float32)
        elif operation == "reverberation":
            rir = load_reverb_kernel(step, root)
            if "history" in step:
                history = verify_asset(root, step["history"]) * step["history"].get("scale", 1.0)
                noisy = convolve_with_history(noisy, rir, history)
            else:
                noisy = convolve_with_history(noisy, rir)
        elif operation == "bandwidth_limitation":
            noisy = bandwidth_limitation(noisy[None, :], SR, step["fs_new"], step["resampler"])[0]
        elif operation == "clipping":
            if record_gains:
                lower, upper = np.quantile(noisy, [step["min_quantile"], step["max_quantile"]])
                step["lower_threshold"], step["upper_threshold"] = float(lower), float(upper)
            noisy = clipping(noisy[None, :], step["min_quantile"], step["max_quantile"])[0]
        elif operation == "packet_loss":
            noisy = packet_loss(noisy.copy()[None, :], SR, step["packet_indices"], step["packet_duration_ms"])[0]
        else:
            raise ValueError(f"未知失真: {operation}")
        noisy = np.asarray(noisy, dtype=np.float32)
        if noisy.shape != clean.shape or not np.isfinite(noisy).all():
            raise ValueError(f"失真后长度或数值异常: {row['utt_id']} {operation}")
    noisy, processing = finalize_audio(noisy)
    if record_gains:
        row["output_processing"] = processing
    elif processing != row.get("output_processing"):
        raise ValueError("输出归一化或量化记录与重建结果不一致")
    return noisy


def save_manifests(root, rows):
    write_jsonl(root / "metadata.jsonl", rows)
    for condition in CONDITIONS:
        selected = [r for r in rows if r["task"] == condition]
        write_jsonl(root / condition / "manifest.jsonl", selected)


def render_one(job):
    row, data_root, output_root, overwrite = job
    source_root, destination_root = Path(data_root), Path(output_root)
    if row.get("target_recipe"):
        target_path = destination_root / row["clean_file"]
        if target_path.exists() and not overwrite:
            if (sf.info(target_path).subtype != "PCM_16"
                    or audio_hash(read_mono(target_path)) != row["clean_audio_sha256"]):
                raise ValueError(f"已有 target 与配方不同: {target_path}")
        else:
            target = render_target(row, source_root)
            if audio_hash(target) != row["clean_audio_sha256"]:
                raise ValueError("早期响应目标重放失败")
            save_audio(target_path, target)
    path = destination_root / row["noisy_file"]
    if path.exists() and not overwrite:
        previous = read_mono(path)
        if (sf.info(path).subtype != "PCM_16" or len(previous) != row["frames"]
                or audio_hash(previous) != row["noisy_audio_sha256"]):
            raise ValueError(f"已有 noisy 与配方不同，需明确指定 --overwrite: {path}")
        return "reused"
    audio = apply_recipe(row, source_root)
    if audio_hash(audio) != row["noisy_audio_sha256"]:
        raise ValueError(f"配方重放结果不同；检查软件版本和素材: {row['utt_id']} {row['task']}")
    save_audio(path, audio)
    return "written"


def render(args):
    manifest = args.manifest or args.root / "metadata.jsonl"
    data_root = args.root.resolve()
    output_root = (args.output_dir or data_root).resolve()
    rows = [r for r in read_jsonl(manifest) if not args.conditions or r["task"] in args.conditions]
    if not rows:
        raise ValueError("没有待生成的配方")
    if args.limit is not None:
        rows = rows[:args.limit]
    counts = Counter()
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [(r, str(data_root), str(output_root), args.overwrite) for r in rows]
        for number, status in enumerate(pool.map(render_one, jobs), 1):
            counts[status] += 1
            if number % 50 == 0 or number == len(rows):
                print(f"重放 {number}/{len(rows)}: {dict(counts)}", flush=True)
    output_root.mkdir(parents=True, exist_ok=True)
    write_json(output_root / "render_summary.json", {"manifest": str(manifest), "count": len(rows), **counts})


def verify_rir_balance(rows, balance):
    """核对实测/模拟样本配额、逐语料均衡及同一干声的互补分配。"""
    counts, by_condition, by_dataset, by_utterance, corpora = (Counter() for _ in range(5))
    measured_sources = set()
    for row in rows:
        steps = [s for s in row["recipe"]["steps"] if s["name"] == "reverberation"]
        if not steps:
            continue
        asset = steps[0]["asset"]
        kind, corpus = asset.get("rir_type"), asset.get("rir_corpus")
        valid = {"simulated": {"SLR26", "SLR28"}, "measured": {"ACE-Challenge"}}
        if kind not in valid or corpus not in valid[kind]:
            raise ValueError("RIR 实测/模拟标签与来源不匹配")
        if not asset["source_file"].startswith(f"RIR/{corpus}/"):
            raise ValueError("RIR 数据集标签与源文件路径不匹配")
        counts[kind] += 1
        by_condition[(row["task"], kind)] += 1
        by_dataset[(row["dataset"], row["task"], kind)] += 1
        by_utterance[(row["utt_id"], kind)] += 1
        corpora[(row["task"], corpus)] += 1
        if kind == "measured":
            selection = asset.get("source_selection", {})
            if (selection.get("benchmark") != "EARS-Reverb_v2" or selection.get("split") != "test"
                    or selection.get("manifest_sha256") != balance["measured_test_manifest_sha256"]):
                raise ValueError("ACE 素材缺少 EARS-Reverb 测试集来源记录")
            measured_sources.add((asset["source_file"], asset["source_channel"]))
    if counts != balance["total_counts"]:
        raise ValueError("RIR 实测/模拟总配额不正确")
    expected = {(condition, kind): n for condition, kinds in balance["condition_counts"].items()
                for kind, n in kinds.items()}
    if by_condition != expected:
        raise ValueError("各失真条件的 RIR 实测/模拟配额不正确")
    for dataset, condition, _ in by_dataset:
        if abs(by_dataset[(dataset, condition, "simulated")] - by_dataset[(dataset, condition, "measured")]) > 1:
            raise ValueError("语音来源内的 RIR 实测/模拟分配不均衡")
    if balance.get("paired_conditions_complementary"):
        for utt_id, _ in by_utterance:
            if by_utterance[(utt_id, "simulated")] != 1 or by_utterance[(utt_id, "measured")] != 1:
                raise ValueError("同一干声在两类条件中应各用一次模拟和实测 RIR")
    if len(measured_sources) != counts["measured"]:
        raise ValueError("ACE 源文件与通道组合重复")
    return {"total_counts": dict(counts),
            "condition_counts": {c: {k: by_condition[(c, k)] for k in counts}
                                 for c in balance["condition_counts"]},
            "speech_dataset_counts": {"/".join(key): n for key, n in sorted(by_dataset.items())},
            "corpus_counts": {"/".join(key): n for key, n in sorted(corpora.items())},
            "unique_measured_file_channel_pairs": len(measured_sources)}


def validate_clean_manifest(root, rows, cleans):
    """校验六字段干声清单；复用配方中已有的固定音频校验值。"""
    dry_references = {}
    for row in rows:
        if row.get("target_recipe"):
            continue
        key = row["utt_id"]
        previous = dry_references.setdefault(key, row)
        fields = ("dataset", "spk_id", "frames", "clean_file_sha256", "clean_audio_sha256")
        if any(previous[field] != row[field] for field in fields):
            raise ValueError(f"同一干声的配方引用不一致: {key}")
    if len({clean["utt_id"] for clean in cleans}) != len(cleans):
        raise ValueError("干声清单包含重复的样本 ID")
    if set(dry_references) != {clean["utt_id"] for clean in cleans}:
        raise ValueError("干声清单与配方的样本 ID 不一致")
    verified = []
    for clean in cleans:
        reference = dry_references[clean["utt_id"]]
        if (clean["sample_rate"] != SR
                or any(clean[field] != reference[field] for field in ("dataset", "spk_id", "frames"))
                or Path(clean["clean_file"]).name != Path(reference["clean_file"]).name):
            raise ValueError(f"干声清单与配方不一致: {clean['utt_id']}")
        path = root / clean["clean_file"]
        if file_hash(path) != reference["clean_file_sha256"]:
            raise ValueError("clean target 与发布配方不一致")
        audio = read_mono(path)
        if (len(audio) != clean["frames"] or not 8 * SR <= len(audio) <= 12 * SR
                or sf.info(path).subtype != "PCM_16"
                or audio_hash(audio) != reference["clean_audio_sha256"]):
            raise ValueError("clean target 波形、格式或长度与发布配方不一致")
        # 以下值只在内存中用于统一目标核对，不重复写入干声清单。
        verified.append({**clean, "sha256": reference["clean_file_sha256"],
                         "clean_audio_sha256": reference["clean_audio_sha256"],
                         "peak": float(np.max(np.abs(audio)))})
    return verified


def verify(args):
    root = args.root.resolve()
    rows = read_jsonl(root / "metadata.jsonl")
    cleans = read_jsonl(root / "clean_manifest.jsonl")
    config = json.loads((root / "degradation_config.json").read_text())
    if config.get("output_policy") != OUTPUT_POLICY or config["noisy_subtype"] != "PCM_16":
        raise ValueError("发布配置与 PCM16 输出规则不一致")
    preprocessing = config.get("clean_preprocessing")
    if len(cleans) != 125 or len(rows) != 875:
        raise ValueError("要求 125 条 clean 与 875 条 noisy")
    cleans = validate_clean_manifest(root, rows, cleans)
    clean_by_id = {clean["utt_id"]: clean for clean in cleans}
    canonical_clean_files = {str(root / r["clean_file"]) for r in cleans}
    if {str(p) for p in (root / "clean").glob("*.wav")} != canonical_clean_files:
        raise ValueError("统一 clean 目录与清单不一致")
    counts = Counter((r["dataset"], r["task"]) for r in rows)
    if counts != {(d, c): 25 for d in DATASETS for c in CONDITIONS}:
        raise ValueError("语料或失真类别配额不正确")
    rir_balance = verify_rir_balance(rows, config["rir_balance"]) if config.get("rir_balance") else None
    expected = {str(root / r["noisy_file"]) for r in rows}
    actual = {str(p) for condition in CONDITIONS for p in (root / condition / "noisy").rglob("*.wav")}
    if expected != actual:
        raise ValueError("noisy 文件集合与 manifest 不同")
    for condition in CONDITIONS:
        expected_targets = {str(root / r["clean_file"]) for r in rows if r["task"] == condition}
        actual_targets = {str(p) for p in (root / condition / "clean").glob("*.wav")}
        if expected_targets != actual_targets:
            raise ValueError(f"{condition} 的 clean 文件集合与清单不同")
    assets, sampled, replay_checks = set(), set(), 0
    noise_counts = Counter()
    peak_above_one = 0
    for row in rows:
        canonical = clean_by_id[row["utt_id"]]
        if config.get("random_head_crop") is False and (
                row["frames"] != canonical["frames"] or "pair_head_crop" in row):
            raise ValueError("当前发布版本要求原时长，不能包含随机头部裁剪")
        expected_policy = config.get("target_policies", {}).get(row["task"], config["target_policy"])
        if row["target_policy"] != expected_policy:
            raise ValueError("条件 target 与目标协议不一致")
        if row.get("target_recipe"):
            if row["target_recipe"]["type"] == "peak_after_rir":
                recipe = row["target_recipe"]
                step = next(s for s in row["recipe"]["steps"] if s["name"] == "reverberation")
                asset = step["asset"]
                actual_peak = int(np.argmax(np.abs(verify_asset(root, asset))))
                if (recipe["target_after_peak_ms"] != config["target_after_peak_ms"]
                        or recipe["peak_sample"] != actual_peak or asset["peak_sample"] != actual_peak
                        or asset.get("normalization", {}).get("parameters") != config["rir_normalization"]):
                    raise ValueError("规范化 RIR、峰值点位或峰后目标参数与配置不同")
                if config.get("rir_start_policy") == "absolute_peak_inclusive":
                    crop = asset.get("peak_start_crop", {})
                    removed = crop.get("removed_prefix_frames", -1)
                    if (actual_peak != 0 or removed < 0
                            or crop.get("parent_peak_sample") != removed
                            or crop.get("parent_frames", 0) - removed != asset["frames"]
                            or crop.get("policy") != "drop_prefix_before_first_absolute_peak"):
                        raise ValueError("RIR 未从最大绝对峰开始，或峰前删除记录不完整")
            if (row.get("source_clean_file") != canonical["clean_file"]
                    or row.get("source_clean_audio_sha256") != canonical["clean_audio_sha256"]
                    or audio_hash(render_target(row, root)) != row["clean_audio_sha256"]):
                raise ValueError("早期响应目标或干声源重放校验失败")
            verify_output_processing(read_mono(root / row["clean_file"]), row["target_processing"])
        elif (row["clean_file_sha256"] != canonical["sha256"]
                or row["clean_audio_sha256"] != canonical["clean_audio_sha256"]):
            raise ValueError("干声目标与统一 clean 不一致")
        if file_hash(root / row["clean_file"]) != row["clean_file_sha256"]:
            raise ValueError(f"条件 target 与发布清单不同: {row['clean_file']}")
        target_audio = read_mono(root / row["clean_file"])
        if len(target_audio) != row["frames"] or audio_hash(target_audio) != row["clean_audio_sha256"]:
            raise ValueError("条件 target 波形或长度错误")
        if not Path(row["clean_file"]).name.startswith(row["dataset"] + "_"):
            raise ValueError("文件名缺少数据集前缀")
        path = root / row["noisy_file"]
        info = sf.info(path)
        noisy = read_mono(path)
        if info.subtype != "PCM_16" or len(noisy) != row["frames"] or audio_hash(noisy) != row["noisy_audio_sha256"]:
            raise ValueError(f"noisy 波形校验失败: {path}")
        verify_output_processing(noisy, row.get("output_processing"))
        peak_above_one += int(float(np.max(np.abs(noisy))) > 1)
        steps = row["recipe"]["steps"]
        names = [s["name"] for s in steps]
        required = {"denoising": {"noise"}, "dereverberation": {"reverberation"},
                    "interference": {"interference"}, "bandwidth_limitation": {"bandwidth_limitation"},
                    "clipping": {"clipping"}, "packet_loss": {"packet_loss"},
                    "combined": {"interference", "reverberation", "noise", "bandwidth_limitation", "clipping", "packet_loss"}}[row["task"]]
        if set(names) != required or len(names) != len(required):
            raise ValueError("实际失真种类与条件不匹配")
        for step in steps:
            if "history" in step:
                history = verify_asset(root, step["history"])
                if len(history) != step["asset"]["frames"] - 1:
                    raise ValueError("混响历史长度与 RIR 不一致")
            if "asset" in step and step["asset"]["file"] not in assets:
                verify_asset(root, step["asset"])
                assets.add(step["asset"]["file"])
            if step["name"] == "noise":
                noise_counts[(row["dataset"], row["task"], step["asset"]["corpus"])] += 1
            if step["name"] in ("noise", "interference"):
                actual_ratio = 20 * math.log10(step["signal_active_std"] / (step["gain"] * step["additive_active_std"]))
                if abs(actual_ratio - step["ratio_db"]) > 0.01:
                    raise ValueError("活动段 SNR/SIR 与配方不一致")
            if step["name"] == "interference" and step["source"]["spk_id"] == row["spk_id"]:
                raise ValueError("干扰说话人与目标相同")
            if step["name"] == "packet_loss":
                indices = sorted(step["packet_indices"])
                runs, run, previous = [], 0, -2
                for index in indices:
                    run = run + 1 if index == previous + 1 else 1
                    runs.append(run)
                    previous = index
                requested = round(row["plr"] * row["frames"] / 320)
                if len(set(indices)) != requested or max(runs, default=0) > 10:
                    raise ValueError("实际丢包数量或连续长度不符合配方")
                if row["task"] == "packet_loss":
                    for index in indices:
                        if np.any(noisy[index * 320:(index + 1) * 320]):
                            raise ValueError("丢包位置没有置零")
        # 每个数据集×条件至少重放一条；额外覆盖每种噪声和联合失真顺序。
        keys = {(row["dataset"], row["task"]),
                (row["task"], row.get("noise_corpus"), tuple(names))}
        if getattr(args, "full_replay", False) or not keys <= sampled:
            repeated = apply_recipe(row, root)
            if audio_hash(repeated) != audio_hash(noisy):
                raise ValueError("从 manifest 重放与磁盘波形不一致")
            sampled.update(keys)
            replay_checks += 1
    for dataset in DATASETS:
        for condition in ("denoising", "combined"):
            numbers = [noise_counts[(dataset, condition, corpus)] for corpus in ("DEMAND", "WHAM", "NoiseX92")]
            if min(numbers) < 8 or max(numbers) > 9:
                raise ValueError("三套噪声未在各数据集中均衡抽样")
    wavs = list(root.rglob("*.wav"))
    for path in wavs:
        info = sf.info(path)
        if info.samplerate != SR or info.channels != 1 or info.subtype != "PCM_16":
            raise ValueError(f"WAV 格式未统一为 16 kHz 单声道 PCM16: {path}")
        if not path.stat().st_mode & 0o004:
            raise ValueError(f"WAV 未允许其他用户读取: {path}")
    if peak_above_one or any(r["peak"] > 1 for r in cleans):
        raise ValueError("发布波形仍存在超过 1 的峰值")
    report = {"all_checks_passed": True, "layout": LAYOUT_VERSION, "clean_count": 125, "noisy_count": 875,
              "clean_matches_published_manifest": True,
              "early_target_count": sum(bool(r.get("target_recipe")) for r in rows),
              "early_50ms_target_count": sum(r.get("target_recipe", {}).get("type") == "early_rir" for r in rows),
              "peak_after_ms_counts": dict(Counter(str(r["target_recipe"]["target_after_peak_ms"])
                  for r in rows if r.get("target_recipe", {}).get("type") == "peak_after_rir")),
              "rir_start_policy": config.get("rir_start_policy"),
              "rir_peak_sample_counts": dict(Counter(str(s["asset"]["peak_sample"])
                  for r in rows for s in r["recipe"]["steps"] if s["name"] == "reverberation")),
              "early_targets_replay_checked": sum(bool(r.get("target_recipe")) for r in rows),
              "target_count": len(rows),
              "random_head_crop": config.get("random_head_crop"),
              "history_asset_count": len(list((root / "history").rglob("*.wav"))),
              "peak_normalized_early_target_count": sum(r.get("target_processing", {}).get("gain", 1) < 1 for r in rows),
              "clean_preprocessing": preprocessing,
              "audio_subtype": "PCM_16", "sample_rate": SR, "wav_path_count": len(wavs),
              "all_wavs_world_readable": True,
              "peak_normalized_noisy_count": sum(r["output_processing"]["gain"] < 1 for r in rows),
              "clean_peak_above_one_count": sum(r["peak"] > 1 for r in cleans),
              "replay_checked": replay_checks,
              "asset_count": len(assets), "noisy_peak_above_one_count": peak_above_one,
              "counts": {f"{d}/{c}": n for (d, c), n in counts.items()},
              "noise_counts": {f"{d}/{c}/{n}": total for (d, c, n), total in noise_counts.items()}}
    if rir_balance is not None:
        report["rir_balance"] = rir_balance
    write_json(root / "verification.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
