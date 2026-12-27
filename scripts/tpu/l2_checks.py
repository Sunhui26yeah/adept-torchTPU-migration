"""L2 measurement harness (no computation change). Installed by scripts/run_logged.py when ADEPT_L2_STEP=K is set.

At optimizer step K (HF Trainer `state.global_step` when `training_step` is entered):
  (c) records the device type of every model parameter and buffer, every optimizer-state tensor and every batch
      tensor after _prepare_inputs, plus the float32 matmul precision and parameter dtypes;
  (a) runs a TorchDispatchMode audit over steps K..K+4 (whole loop iterations: forward, backward, clipping, optimizer
      and scheduler steps, Trainer bookkeeping), counting every ATen op by whether it touches a CPU tensor, plus host
      syncs (aten::_local_scalar_dense, TPU->CPU copies) with the source line that issued them; and a torch.profiler
      trace of steps K+10..K+13;
  (d) prints the number of examples consumed by every evaluation / prediction and the number of non-finite values.
Output: L2JSON lines in the log and <output_dir>/l2_checks.json.
"""
import json
import os
import traceback
from collections import Counter

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

K = int(os.environ.get("ADEPT_L2_STEP", "0"))
AUDIT_STEPS = 5
PROF_START, PROF_STEPS = K + 10, 4


def _devs(tensors):
    return sorted({t.device.type for t in tensors if isinstance(t, torch.Tensor)})


class _Audit(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = Counter()
        self.cpu_ops = Counter()
        self.syncs = Counter()
        self.origins = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        name = str(func.overloadpacket.__name__)
        ins = [a for a in tree_flatten((args, kwargs))[0] if isinstance(a, torch.Tensor)]
        outs = [a for a in tree_flatten(out)[0] if isinstance(a, torch.Tensor)]
        self.ops[name] += 1
        in_devs, out_devs = set(_devs(ins)), set(_devs(outs))
        sync = name == "_local_scalar_dense"
        if "cpu" in in_devs or "cpu" in out_devs or sync:
            if sync:
                kind = "sync"
            elif "cpu" in in_devs and "tpu" in out_devs:
                kind = "h2d"
            elif "tpu" in in_devs and "cpu" in out_devs:
                kind = "d2h"
            else:
                kind = "cpu"
            self.cpu_ops[f"{name}[{kind}]"] += 1
            fr = [f for f in traceback.extract_stack()[:-1] if "/torch/" not in f.filename or "/torch/optim/" in f.filename]
            if fr:
                self.origins[f"{name}[{kind}] @ {os.path.basename(fr[-1].filename)}:{fr[-1].lineno} {fr[-1].name}"] += 1
            if kind in ("d2h", "sync"):
                self.syncs[f"{name}[{kind}]"] += 1
        return out


def install(trainer_cls):
    state = {"audit": None, "prof": None, "report": {}}
    orig_step, orig_prep, orig_eval = trainer_cls.training_step, trainer_cls._prepare_inputs, trainer_cls.evaluation_loop

    def emit(self, key, val):
        state["report"][key] = val
        print("L2JSON " + json.dumps({key: val}, default=str), flush=True)
        try:
            with open(os.path.join(self.args.output_dir, "l2_checks.json"), "w") as f:
                json.dump(state["report"], f, default=str, indent=1)
        except Exception:
            pass

    def prep(self, inputs):
        out = orig_prep(self, inputs)
        if self.model.training and self.state.global_step == K and "batch_devices" not in state["report"]:
            emit(self, "batch_devices", {k: v.device.type for k, v in out.items() if isinstance(v, torch.Tensor)})
        return out

    def step(self, model, inputs):
        gs = self.state.global_step
        if gs == K and state["audit"] is None:
            groups = {"model_params": list(model.parameters()), "model_buffers": list(model.buffers()),
                      "optimizer_state": [t for st in self.optimizer.state.values() for t in st.values() if isinstance(t, torch.Tensor)]}
            emit(self, "param_devices", {g: dict(Counter(t.device.type for t in ts)) for g, ts in groups.items()})
            emit(self, "optimizer_state_non_tensor", sorted({k for st in self.optimizer.state.values() for k, t in st.items() if not isinstance(t, torch.Tensor)}))
            emit(self, "matmul_precision", torch.get_float32_matmul_precision())
            emit(self, "dtypes", {"params": dict(Counter(str(p.dtype) for p in model.parameters())),
                                  "trainable": dict(Counter(str(p.dtype) for p in model.parameters() if p.requires_grad))})
            emit(self, "optim_semantics", {"groups": [{"lr": g["lr"], "n": len(g["params"]), "weight_decay": g.get("weight_decay"),
                                                       "eps": g.get("eps"), "betas": g.get("betas")} for g in self.optimizer.param_groups],
                                           "optimizer": type(self.optimizer).__name__,
                                           "max_grad_norm": self.args.max_grad_norm,
                                           "train_batch_size": self._train_batch_size,
                                           "grad_accum": self.args.gradient_accumulation_steps,
                                           "scheduler": type(self.lr_scheduler).__name__})
            state["audit"] = _Audit()
            state["audit"].__enter__()
        elif state["audit"] is not None and gs == K + AUDIT_STEPS and "audit" not in state["report"]:
            a = state["audit"]
            a.__exit__(None, None, None)
            emit(self, "audit", {"steps": [K, K + AUDIT_STEPS - 1], "total_ops": sum(a.ops.values()),
                                 "ops_touching_cpu": dict(a.cpu_ops), "host_syncs": dict(a.syncs),
                                 "cpu_op_origins": dict(a.origins)})
        if gs == PROF_START and state["prof"] is None:
            state["prof"] = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True)
            state["prof"].__enter__()
        elif state["prof"] is not None and gs == PROF_START + PROF_STEPS and "profiler" not in state["report"]:
            p = state["prof"]
            p.__exit__(None, None, None)
            path = os.path.join(self.args.output_dir, "profiler_trace.json")
            p.export_chrome_trace(path)
            ka = p.key_averages()
            emit(self, "profiler", {"steps": [PROF_START, PROF_START + PROF_STEPS - 1], "trace": path,
                                    "top_ops": [(e.key, e.count) for e in sorted(ka, key=lambda e: -e.count)[:40]],
                                    "local_scalar_dense": sum(e.count for e in ka if e.key == "aten::_local_scalar_dense")})
        return orig_step(self, model, inputs)

    def ev(self, dataloader, description, prediction_loss_only=None, ignore_keys=None, metric_key_prefix="eval"):
        out = orig_eval(self, dataloader, description, prediction_loss_only, ignore_keys, metric_key_prefix)
        preds = out.predictions
        bad = None
        if isinstance(preds, np.ndarray) and preds.dtype.kind == "f":
            bad = int((~np.isfinite(preds)).sum())
        print("L2JSON " + json.dumps({"eval_examples": out.num_samples, "dataset_len": len(dataloader.dataset),
                                      "prefix": metric_key_prefix, "eval_nonfinite": bad,
                                      "loss_finite": bool(np.isfinite(out.metrics.get(f"{metric_key_prefix}_loss", 0.0))),
                                      "global_step": self.state.global_step}), flush=True)
        return out

    trainer_cls.training_step, trainer_cls._prepare_inputs, trainer_cls.evaluation_loop = step, prep, ev
