"""Run train.py unchanged, but print every Trainer.log() dict as one timestamped JSON line (LOGJSON).

Measurement-only harness code: it does not change any computation. With ADEPT_L2_STEP=K set it also installs the
L2 checks from scripts/tpu/l2_checks.py. At the end it dumps state.log_history to <output_dir>/log_history.json.
Usage: python3 scripts/run_logged.py <train.py args...>   (run from the code directory)
"""
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())
import transformers  # noqa: E402

_orig_log = transformers.Trainer.log
_instances = []


def _log(self, logs):
    if self not in _instances:
        _instances.append(self)
    rec = {"global_step": self.state.global_step, "time": time.time()}
    for k, v in logs.items():
        try:
            rec[k] = float(v) if not isinstance(v, (list, dict, str)) else v
        except Exception:
            rec[k] = str(v)
    print("LOGJSON " + json.dumps(rec), flush=True)
    return _orig_log(self, logs)


transformers.Trainer.log = _log

if os.environ.get("ADEPT_L2_STEP"):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tpu"))
    import l2_checks  # noqa: E402
    from src.trainer import PEFTSeq2SeqTrainer  # noqa: E402

    l2_checks.install(PEFTSeq2SeqTrainer)

import train  # noqa: E402

if __name__ == "__main__":
    t_start = time.time()
    try:
        train.main()
    finally:
        for tr in _instances:
            try:
                with open(os.path.join(tr.args.output_dir, "log_history.json"), "w") as f:
                    json.dump(tr.state.log_history, f, default=str)
            except Exception as e:
                print("LOGJSON_DUMP_FAILED", e)
        print(f"WRAPPER_TOTAL_SECONDS {time.time() - t_start:.2f}", flush=True)
