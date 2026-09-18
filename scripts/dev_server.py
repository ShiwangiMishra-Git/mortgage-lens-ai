"""Local development launcher: restart only its own app child on source changes.

Run from the same configured Terminal as app.py. Environment is inherited by
normal subprocess launch, never inspected or serialized. Do not use on Spaces.
"""
from pathlib import Path
import ast
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def signature():
    paths = [ROOT / 'app.py', *sorted((ROOT / 'underwriting').glob('*.py'))]
    return tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in paths)


def stop(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def main():
    child = None
    try:
        while True:
            before = signature()
            child = subprocess.Popen([sys.executable, str(ROOT / 'app.py')], cwd=ROOT)
            print('Development app started; source edits trigger a restart.', flush=True)
            while child.poll() is None:
                current = signature()
                if current != before:
                    try:
                        for name, _, _ in current:
                            ast.parse(Path(name).read_text(), filename=name)
                    except SyntaxError:
                        # Keep the healthy child while a multi-file edit is incomplete.
                        print('Incomplete source edit; keeping the current app until corrected.', flush=True)
                        before = current
                    else:
                        break
                time.sleep(1)
            if child.poll() is not None:
                return child.returncode  # Do not loop on occupied ports/startup failures.
            # Let a multi-file edit settle before restarting. Sessions are temporary.
            stop(child)
            while True:
                before = signature()
                time.sleep(2)
                if signature() == before:
                    break
    except KeyboardInterrupt:
        return 0
    finally:
        if child is not None:
            stop(child)


if __name__ == '__main__':
    raise SystemExit(main())
