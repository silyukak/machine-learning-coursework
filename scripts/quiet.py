"""Linux. Ограничить группу вычислений примерно третью одного логического CPU."""
import os
import signal
import subprocess
import sys
import time

if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    os.nice(15)
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    with subprocess.Popen([sys.executable, *sys.argv[1:]], start_new_session=True) as job:
        try:
            while job.poll() is None:
                time.sleep(.04)
                if job.poll() is not None:
                    break
                os.killpg(job.pid, signal.SIGSTOP)
                time.sleep(.08)
                os.killpg(job.pid, signal.SIGCONT)
        finally:
            if job.poll() is None:
                os.killpg(job.pid, signal.SIGCONT)
                os.killpg(job.pid, signal.SIGTERM)
        sys.exit(job.returncode)
