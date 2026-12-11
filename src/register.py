from functools import partial
import ultralytics.nn.modules as nn_modules
import ultralytics.nn.modules.block as nn_block
import ultralytics.nn.tasks as nn_tasks
from ultralytics.utils.loss import E2ELoss, v8PoseLoss
from ultralytics.utils.ops import make_divisible

from .dlka import D_LKA
from .kbc_loss import KBCPoseLoss26

_ORIG_PARSE_MODEL = nn_tasks.parse_model
_REGISTERED = False
_KBC_WEIGHT = 0.1


def _patched_parse_model(d, ch, verbose=True):
    """Resolve input channels for D_LKA when YAML passes empty args []."""
    scales = d.get("scales")
    scale = d.get("scale")
    if scales:
        if not scale:
            scale = next(iter(scales.keys()))
        _, width, max_channels = scales[scale]
    else:
        width = d.get("width_multiple", 1.0)
        max_channels = float("inf")

    prev_c = ch
    for section in ("backbone", "head"):
        for layer in d.get(section, []):
            _, _, module_name, args = layer
            if module_name == "D_LKA" and len(args) == 0:
                layer[3] = [prev_c]
            elif len(args) > 0 and isinstance(args[0], int):
                prev_c = make_divisible(min(args[0], max_channels) * width, 8)

    return _ORIG_PARSE_MODEL(d, ch, verbose=verbose)


def _kbc_init_criterion(self):
    """Inject KBCPoseLoss26 into YOLO26 PoseModel while preserving standard checkpoint pickling."""
    if getattr(self, "end2end", False):
        return E2ELoss(self, partial(KBCPoseLoss26, lambda_kbc=_KBC_WEIGHT))
    return v8PoseLoss(self)


def register_yolo26n_dcg(kbc_weight: float = 0.1) -> None:
    """Register D_LKA and KBC loss into Ultralytics at runtime without modifying site-packages."""
    global _REGISTERED, _KBC_WEIGHT
    _KBC_WEIGHT = float(kbc_weight)

    # 1. Register D_LKA across module namespaces (enables YAML parsing & loading weights/yolo26n-dcg.pt)
    nn_block.D_LKA = D_LKA
    nn_modules.D_LKA = D_LKA
    nn_tasks.D_LKA = D_LKA

    # 2. Wrap parse_model once to support `[-1, 1, D_LKA, []]`
    if not _REGISTERED:
        nn_tasks.parse_model = _patched_parse_model
        nn_tasks.PoseModel.init_criterion = _kbc_init_criterion
        _REGISTERED = True
