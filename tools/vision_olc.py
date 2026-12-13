"""Measure EfficientDet-Lite0 video inference without parallel worker processes."""

import argparse
import collections
import statistics
import sys
import threading
import time
from pathlib import Path


def _rss_bytes():
    if sys.platform == "win32":
        import ctypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t)]
        value = Counters()
        value.cb = ctypes.sizeof(value)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if not ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(value), value.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return int(value.WorkingSetSize)
    import resource
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(usage * (1024 if usage < 10**9 else 1))


def measure(video_path: Path, model_path: Path):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Video açılamadı: {video_path}")
    source_fps = float(cap.get(cv2.CAP_PROP_FPS))
    detector = vision.ObjectDetector.create_from_options(vision.ObjectDetectorOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path),
                                        delegate=python.BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.VIDEO, max_results=10, score_threshold=0.3))
    latencies = []
    rss_samples = []
    rss_stop = threading.Event()
    classes = collections.Counter()
    index = 0
    started = time.perf_counter()

    def sample_rss():
        while not rss_stop.wait(0.05):
            rss_samples.append(_rss_bytes())

    sampler = threading.Thread(target=sample_rss, name="vision-rss-sampler", daemon=True)
    sampler.start()
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frame_start = time.perf_counter()
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect_for_video(image, round(index * 1000 / source_fps)
                                               if source_fps > 0 else index * 33)
            latencies.append((time.perf_counter() - frame_start) * 1000.0)
            for detection in result.detections:
                if detection.categories:
                    classes[detection.categories[0].category_name] += 1
            index += 1
    finally:
        rss_stop.set()
        sampler.join()
        cap.release()
        detector.close()
    elapsed = time.perf_counter() - started
    return {"source_fps": source_fps, "processed_fps": index / elapsed if elapsed else 0.0,
            "frames": index, "elapsed_seconds": elapsed,
            "mean_latency_ms": statistics.fmean(latencies) if latencies else 0.0,
            "max_latency_ms": max(latencies, default=0.0),
            "mean_rss_bytes": int(statistics.fmean(rss_samples)) if rss_samples else 0,
            "peak_rss_bytes": max(rss_samples, default=0), "classes": classes}


def main(argv=None):
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=root / "data" / "ornek.mp4")
    parser.add_argument("--model", type=Path, default=root / "efficientdet_lite0.tflite")
    parser.add_argument("--output", type=Path, default=root / "docs" / "VISION_OLCUM.md")
    args = parser.parse_args(argv)
    if not args.video.is_file():
        print(f"Video bulunamadı: {args.video}")
        print("Ölçüm için dosyayı data/ornek.mp4 konumuna koyup betiği yeniden çalıştırın.")
        return 2
    if not args.model.is_file():
        print(f"Model bulunamadı: {args.model}. Önce lisansı doğrulanmış yerel model dosyasını yerleştirin.")
        return 2
    try:
        result = measure(args.video, args.model)
    except Exception as error:
        print(f"Ölçüm başlatılamadı: {type(error).__name__}: {error}")
        return 1
    classes = "\n".join(f"- {name}: {count}" for name, count in sorted(result["classes"].items())) or "- Algılama yok"
    report = (
        "# Görme ölçümü\n\n"
        f"- Video: `{args.video}`\n"
        f"- Model: `{args.model}`\n"
        f"- Kaynak FPS: {result['source_fps']:.3f}\n"
        f"- İşlenen FPS: {result['processed_fps']:.3f}\n"
        f"- Kare sayısı: {result['frames']}\n"
        f"- Ölçüm süresi: {result['elapsed_seconds']:.3f} s\n"
        f"- Kare başına gecikme ortalama / en yüksek: {result['mean_latency_ms']:.3f} / {result['max_latency_ms']:.3f} ms\n"
        f"- Ortalama / en yüksek RSS: {result['mean_rss_bytes']} / {result['peak_rss_bytes']} bayt\n\n"
        "## Algılanan sınıf sayıları\n\n" + classes + "\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
