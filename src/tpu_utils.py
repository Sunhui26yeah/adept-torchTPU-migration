"""TorchTPU device selection for the transformers 4.34 Trainer used by ADePT."""
import torch


def use_tpu_device(training_args):
    """Make the TorchTPU device the Trainer's and Accelerate's device, and match the original matmul precision.

    transformers 4.34 / accelerate 0.24 know CUDA, MPS, XPU, NPU, CPU and torch_xla, not TorchTPU. With no CUDA they
    resolve to the CPU. We overwrite the cached `TrainingArguments.device` (used by the Trainer to place the model and
    by `_prepare_inputs`) and Accelerate's shared `PartialState.device` (copied by the Trainer's `Accelerator`, which
    places the prepared model and every batch), so that both point at `tpu`. This must run before the Trainer is built.

    The original GPU run (torch 2.4 on an L4) multiplies float32 matrices in full float32 (CUDA default:
    `allow_tf32=False`, precision "highest"); TorchTPU defaults to "medium" (one bfloat16 pass), so we request "highest".
    """
    import torch_tpu  # noqa: F401  registers the 'tpu' device (torch also autoloads it)
    from accelerate.state import PartialState

    _ = training_args.device  # resolve once (CPU), creating Accelerate's PartialState
    tpu = torch.device("tpu")
    PartialState().device = tpu  # shared state: every PartialState/AcceleratorState created later sees it
    setattr(training_args, "__cached__setup_devices", tpu)
    torch.set_float32_matmul_precision("highest")
    # The Trainer's NaN/Inf filter (`torch.isnan(tr_loss_step) or torch.isinf(tr_loss_step)`, transformers 4.34
    # trainer.py) branches in Python on a device value: a forced device-to-host sync in every step. It only decides
    # whether a step's loss enters the *logged* running loss (training is unaffected), so turning it off changes
    # nothing unless the loss is non-finite, which the L2(e) check rules out.
    training_args.logging_nan_inf_filter = False
    return training_args.device
