"""Profile a compatible 640px ONNX detector, or opt in to a local webcam preview."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort

NAMES = ["boxes", "scores", "class_ids"]
INPUT = (1, 3, 640, 640)
SHAPES = ((1, 8400, 4), (1, 8400), (1, 8400))
PROVIDERS = {"cpu": "CPUExecutionProvider", "htp": "QNNExecutionProvider"}


def check_graph(session):
    inputs = session.get_inputs()
    outputs = {node.name: node for node in session.get_outputs()}
    if (len(inputs) != 1 or inputs[0].name != "image" or inputs[0].type != "tensor(float)"
            or tuple(inputs[0].shape) != INPUT or set(outputs) != set(NAMES)
            or any(tuple(outputs[n].shape) != shape for n, shape in zip(NAMES, SHAPES))):
        raise ValueError("Expected the 640px three-output detector described in README.md")


def session_for(path, backend, profile_prefix, htp_library=None):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.enable_profiling = True
    opts.profile_file_prefix = str(profile_prefix)
    target = PROVIDERS[backend]
    if target not in ort.get_available_providers():
        raise RuntimeError(f"Missing {target}. Check your ONNX Runtime installation.")
    providers = [target]
    if backend == "htp":
        # Explicit HTP backend. Registering QNN alone does not prove hardware execution.
        lib = htp_library or Path(ort.__file__).parent / "capi" / "QnnHtp.dll"
        if not lib.is_file():
            raise FileNotFoundError("Set --htp-library to a trusted QnnHtp.dll")
        opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        providers = [(target, {"backend_path": str(lib.resolve())})]
    session = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
    session.disable_fallback()
    if target not in session.get_providers():
        raise RuntimeError(f"Session did not register the requested {target}")
    check_graph(session)
    return session


def check_profile(events, backend):
    observed = {event.get("args", {}).get("provider") for event in events
                if event.get("cat") == "Node"}
    observed.discard(None)
    if observed != {PROVIDERS[backend]}:
        raise RuntimeError(f"Expected only {PROVIDERS[backend]} node events, saw {observed}")
    return sorted(observed)


def run_once(session, tensor):
    feed = {"image": tensor}
    start = perf_counter_ns()
    result = session.run(NAMES, feed)
    elapsed = (perf_counter_ns() - start) / 1e6
    if any(not np.isfinite(value).all() for value in result):
        raise ValueError("Detector produced non-finite values")
    return result, elapsed


def measure(path, backend, warmup, repeats, htp_library=None):
    with TemporaryDirectory() as folder:
        session = session_for(path, backend, Path(folder) / "ort", htp_library)
        blank = np.zeros(INPUT, dtype=np.float32)
        for _ in range(warmup):
            run_once(session, blank)
        durations = [run_once(session, blank)[1] for _ in range(repeats)]
        profile = Path(session.end_profiling())
        events = json.loads(profile.read_text(encoding="utf-8"))
        providers = check_profile(events, backend)
    with path.open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    return session, {
        "model_sha256": fingerprint,
        "onnxruntime": ort.__version__,
        "backend": backend,
        "profiled_node_providers": providers,
        "intra_op_threads": 2,
        "input": "all-zero float32 [1,3,640,640]",
        "scope": "session.run only, ORT profiling enabled",
        "warmup": warmup,
        "runs": repeats,
        "p50_ms": round(float(np.median(durations)), 3),
        "p95_ms": round(float(np.percentile(durations, 95)), 3),
        "samples_ms": [round(value, 5) for value in durations],
    }


def preview(session, backend):
    import cv2
    from vision import detect, draw, preprocess

    camera = cv2.VideoCapture(0)
    try:
        if not camera.isOpened():
            raise RuntimeError("Camera unavailable")
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Camera read failed")
            outputs, ms = run_once(session, preprocess(frame))
            height, width = frame.shape[:2]
            detections = detect(outputs, width, height)
            screen = draw(frame, detections, backend.upper(), ms)
            cv2.imshow("Detector | q to exit", screen)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--backend", choices=PROVIDERS, default="cpu")
    parser.add_argument("--htp-library", type=Path, help="QnnHtp.dll from your QNN installation")
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--output", type=Path, help="Optional JSON timing report")
    parser.add_argument("--camera", action="store_true", help="Open webcam after the profiled run")
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 0:
        parser.error("Set --runs >= 1 and --warmup >= 0")
    instance, report = measure(args.model, args.backend, args.warmup, args.runs, args.htp_library)
    print(json.dumps({k: v for k, v in report.items() if k != "samples_ms"}, indent=2))
    if args.output:
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(report, output, indent=2)
            output.write("\n")
    if args.camera:
        preview(instance, args.backend)
