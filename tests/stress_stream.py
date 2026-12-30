"""Reproducible streaming benchmark. Run after make bpe. No corpus file needed."""
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryFile
from threading import Event, Thread
from time import monotonic
from test_bpe import PROGRAMS, wire


def measure(command, block, total, target):
    # Only small models are produced. Spool diagnostics separately so a noisy
    # failure never blocks either end of the pipe.
    stop = Event()
    peak = [0]

    def sample(pid):
        path = Path(f"/proc/{pid}/status")
        while not stop.wait(0.01):
            try:
                for line in path.read_text().splitlines():
                    if line.startswith("VmHWM:"):
                        peak[0] = max(peak[0], int(line.split()[1]))
            except OSError:
                return

    with TemporaryFile() as errors, TemporaryFile() as output:
        t0 = monotonic()
        with subprocess.Popen(command + ["train-stream", str(target), "2"],
                              stdin=subprocess.PIPE, stdout=output, stderr=errors) as child:
            thread = Thread(target=sample, args=(child.pid,), daemon=True)
            thread.start()
            try:
                with child.stdin:
                    for start in range(0, total, len(block)):
                        child.stdin.write(block[:total - start])
                code = child.wait(timeout=240)
            except BaseException:
                child.kill()
                raise
            finally:
                stop.set()
                thread.join()
        elapsed = monotonic() - t0
        output.seek(0)
        errors.seek(0)
        stderr = errors.read()
        if code or stderr:
            raise RuntimeError((code, stderr[:500]))
        return output.read(), round(elapsed, 4), peak[0] or None


def main():
    cases = [
        # Odd length across thousands of native and Python blocks. Known merges.
        ("single_run", b"a" * 65521, 64 * 2**20 + 1, 266,
         wire([(97, 97)] + [(i, i) for i in range(256, 263)])),
        # This case is long enough to exceed the old training work budget.
        ("multilingual", "naïve café 界 café\tone two three\n".encode() * 1024,
         8 * 2**20 + 17, 276, None),
        ("all_bytes", bytes(range(256)) * 256, 2 * 2**20 + 77, 262, None),
    ]
    rows = []
    for name, block, size, target, expected in cases:
        for language, cmd in PROGRAMS.items():
            data, elapsed, peak = measure(cmd, block, size, target)
            if expected is None:
                expected = data
            if data != expected or not data.startswith(b"BPE1"):
                raise AssertionError((name, language, data[:100]))
            rows.append(dict(case=name, language=language, input_bytes=size,
                             requested_vocab=target, learned_vocab=256 + (len(data) - 12)//4,
                             seconds=elapsed, sampled_peak_KiB=peak,
                             model_sha256=sha256(data).hexdigest()))
            print(name, language, elapsed, peak, file=sys.stderr, flush=True)
    print(json.dumps(dict(platform=platform.system(), machine=platform.machine(),
                          python=platform.python_version(), results=rows), indent=2))


if __name__ == "__main__":
    main()
