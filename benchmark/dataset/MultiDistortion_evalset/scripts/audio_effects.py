"""MultiDistortion（MD）数据集的失真处理、活动段检测及干声高通函数。
"""

import random
import numpy as np
import scipy.signal
import librosa


def peak_after_rir(rir, peak_sample, milliseconds=5.0, sample_rate=16000):
    """冻结的峰后目标规则：保留 [0, peak+ms)，不改变幅度或核长度。"""
    milliseconds = float(milliseconds)
    if not np.isfinite(milliseconds) or not 0 < milliseconds <= 50:
        raise ValueError("target_after_peak_ms 必须大于 0 且不超过 50 ms")
    if int(peak_sample) != peak_sample or not 0 <= peak_sample < len(rir):
        raise ValueError("RIR 峰值点位越界或不是整数")
    end = min(len(rir), int(peak_sample) + max(1, round(milliseconds * sample_rate / 1000)))
    target = np.asarray(rir, np.float32).copy()
    target[end:] = 0
    return target, end


def conservative_rir(rir, threshold_ratio=0.01):
    """保留首末两个严格高于阈值的采样点及其间全部响应，起点对齐到零。"""
    rir = np.asarray(rir, dtype=np.float32)
    if (rir.ndim != 1 or not len(rir) or not np.isfinite(rir).all()
            or not 0 < threshold_ratio < 1 or not np.any(rir)):
        raise ValueError("RIR 必须是非零、有限值的单声道波形，阈值比例在 (0, 1) 内")
    amplitude = float(np.max(np.abs(rir)))
    above = np.flatnonzero(np.abs(rir) > threshold_ratio * amplitude)
    start, end = int(above[0]), int(above[-1]) + 1
    return rir[start:end].copy(), {
        "threshold_ratio": threshold_ratio, "source_peak_amplitude": amplitude,
        "start_sample": start, "end_sample_exclusive": end,
        "source_frames": len(rir), "peak_sample": int(np.argmax(np.abs(rir))),
        "policy": "first_and_last_abs_strictly_above_ratio",
    }


def highpass_clean(audio, sample_rate=16000, cutoff_hz=70.0):
    """用单向二阶 Butterworth 高通处理整条 clean，返回 float32 波形。"""
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("高通输入必须为非空、有限值的单声道波形")
    sos = scipy.signal.butter(2, cutoff_hz, btype="highpass", fs=sample_rate, output="sos")
    initial_state = scipy.signal.sosfilt_zi(sos) * audio[0]
    filtered, _ = scipy.signal.sosfilt(sos, audio, zi=initial_state)
    return filtered.astype(np.float32)


def framing(
    x,
    frame_length: int = 512,
    frame_shift: int = 256,
    centered: bool = True,
    padded: bool = True,
):
    if x.size == 0:
        raise ValueError("Input array size is zero")
    if frame_length < 1:
        raise ValueError("frame_length must be a positive integer")
    if frame_length > x.shape[-1]:
        raise ValueError("frame_length is greater than input length")
    if 0 >= frame_shift:
        raise ValueError("frame_shift must be greater than 0")

    if centered:
        pad_shape = [(0, 0) for _ in range(x.ndim - 1)] + [
            (frame_length // 2, frame_length // 2)
        ]
        x = np.pad(x, pad_shape, mode="constant", constant_values=0)

    if padded:
        # Pad to integer number of windowed segments
        # I.e make x.shape[-1] = frame_length + (nseg-1)*nstep,
        #  with integer nseg
        nadd = (-(x.shape[-1] - frame_length) % frame_shift) % frame_length
        pad_shape = [(0, 0) for _ in range(x.ndim - 1)] + [(0, nadd)]
        x = np.pad(x, pad_shape, mode="constant", constant_values=0)

    # Created strided array of data segments
    if frame_length == 1 and frame_length == frame_shift:
        result = x[..., None]
    else:
        shape = x.shape[:-1] + (
            (x.shape[-1] - frame_length) // frame_shift + 1,
            frame_length,
        )
        strides = x.strides[:-1] + (frame_shift * x.strides[-1], x.strides[-1])
        result = np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides)
    return result


def detect_non_silence(
    x: np.ndarray,
    threshold: float = 0.01,
    frame_length: int = 1024,
    frame_shift: int = 512,
    window: str = "boxcar",
) -> np.ndarray:
    """Power based voice activity detection.

    Args:
        x: (Channel, Time)
    >>> x = np.random.randn(1000)
    >>> detect = detect_non_silence(x)
    >>> assert x.shape == detect.shape
    >>> assert detect.dtype == np.bool
    """
    if x.shape[-1] < frame_length:
        return np.full(x.shape, fill_value=True, dtype=np.bool)

    if x.dtype.kind == "i":
        x = x.astype(np.float64)
    # framed_w: (C, T, F)
    framed_w = framing(
        x,
        frame_length=frame_length,
        frame_shift=frame_shift,
        centered=False,
        padded=True,
    )
    framed_w *= scipy.signal.get_window(window, frame_length).astype(framed_w.dtype)
    # power: (C, T)
    # power = (framed_w**2).mean(axis=-1)
    power = framed_w.var(axis=-1)
    # mean_power: (C, 1)
    mean_power = np.mean(power, axis=-1, keepdims=True)
    if np.all(mean_power == 0):
        return np.full(x.shape, fill_value=True, dtype=np.bool)
    # detect_frames: (C, T)
    detect_frames = power / mean_power > threshold
    # detects: (C, T, F)
    detects = np.broadcast_to(
        detect_frames[..., None], detect_frames.shape + (frame_shift,)
    )
    # detects: (C, TF)
    detects = detects.reshape(*detect_frames.shape[:-1], -1)
    # detects: (C, TF)
    return np.pad(
        detects,
        [(0, 0)] * (x.ndim - 1) + [(0, x.shape[-1] - detects.shape[-1])],
        mode="edge",
    )


def bandwidth_limitation(speech_sample, fs: int, fs_new: list, res_type="soxr_hq"):
    """Apply the bandwidth limitation distortion to the input signal.

    Args:
        speech_sample (np.ndarray): a single speech sample (1, Time)
        fs (int): sampling rate in Hz
        fs_new (int): effective sampling rate in Hz
        res_type (str): resampling method

    Returns:
        ret (np.ndarray): bandwidth-limited speech sample (1, Time)
    """
    opts = {"res_type": res_type}
    if fs == fs_new:
        return speech_sample
    assert fs > fs_new, (fs, fs_new)
    ret = librosa.resample(speech_sample, orig_sr=fs, target_sr=fs_new, **opts)
    # resample back to the original sampling rate
    ret = librosa.resample(ret, orig_sr=fs_new, target_sr=fs, **opts)
    return ret[:, : speech_sample.shape[1]]


def clipping(speech_sample, min_quantile = 0.1, max_quantile = 0.9):
    """Apply the clipping distortion to the input signal.

    Args:
        speech_sample (np.ndarray): a single speech sample (1, Time)
        min_quantile (float): lower bound on the quantile of samples to be clipped
        max_quantile (float): upper bound on the quantile of samples to be clipped

    Returns:
        ret (np.ndarray): clipped speech sample (1, Time)
    """
    q = np.array([min_quantile, max_quantile])
    min_, max_ = np.quantile(speech_sample, q, axis=-1, keepdims=False)
    # per-channel clipping
    ret = np.stack(
        [
            np.clip(speech_sample[i], min_[i], max_[i])
            for i in range(speech_sample.shape[0])
        ],
        axis=0,
    )
    return ret


def get_packet_loss_indices(
    speech_length, fs, packet_duration_ms, packet_loss_rate, max_continuous_packet_loss
):
    """Returns a list of indices (of packets) that are zeroed out."""

    # speech duration in ms and the number of packets
    speech_duration_ms = speech_length / fs * 1000
    num_packets = int(speech_duration_ms // packet_duration_ms)

    # calculate the packet loss duration
    packet_loss_duration_ms = packet_loss_rate * speech_duration_ms

    # calculate the number of packets to be zeroed out
    num_packet_loss = min(
        num_packets,
        int(round(packet_loss_duration_ms / packet_duration_ms, 0)),
    )
    if num_packet_loss <= 0:
        return []

    # Choose a feasible number of loss runs, then distribute all lost packets
    # between them. Runs are separated by at least one retained packet so the
    # configured continuous-loss limit is also respected after placement.
    min_num_runs = int(np.ceil(num_packet_loss / max_continuous_packet_loss))
    max_num_runs = min(num_packet_loss, num_packets - num_packet_loss + 1)
    if min_num_runs > max_num_runs:
        raise ValueError(
            "packet loss rate is too high to satisfy max_continuous_packet_loss"
        )
    expected_run_length = (max_continuous_packet_loss + 1) / 2
    num_runs = min(
        max_num_runs,
        max(min_num_runs, int(round(num_packet_loss / expected_run_length))),
    )

    packet_loss_lengths = [1] * num_runs
    remaining_packet_loss = num_packet_loss - num_runs
    while remaining_packet_loss > 0:
        available_runs = [
            idx
            for idx, length in enumerate(packet_loss_lengths)
            if length < max_continuous_packet_loss
        ]
        run_idx = random.choice(available_runs)
        max_increment = min(
            max_continuous_packet_loss - packet_loss_lengths[run_idx],
            remaining_packet_loss,
        )
        increment = random.randint(1, max_increment)
        packet_loss_lengths[run_idx] += increment
        remaining_packet_loss -= increment
    random.shuffle(packet_loss_lengths)

    num_retained_packets = num_packets - num_packet_loss
    extra_retained_packets = num_retained_packets - (num_runs - 1)
    gap_extras = np.random.multinomial(
        extra_retained_packets,
        np.full(num_runs + 1, 1 / (num_runs + 1)),
    )
    gaps = gap_extras.tolist()
    for idx in range(1, num_runs):
        gaps[idx] += 1

    packet_loss_indices = []
    packet_idx = gaps[0]
    for run_idx, run_length in enumerate(packet_loss_lengths):
        packet_loss_indices.extend(range(packet_idx, packet_idx + run_length))
        packet_idx += run_length + gaps[run_idx + 1]

    return packet_loss_indices


def packet_loss(
    speech_sample, fs: int, packet_loss_indices: list, packet_duration_ms: int = 20
):
    for idx in packet_loss_indices:
        start = idx * packet_duration_ms * fs // 1000
        end = (idx + 1) * packet_duration_ms * fs // 1000
        speech_sample[:, start:end] = 0

    return speech_sample
