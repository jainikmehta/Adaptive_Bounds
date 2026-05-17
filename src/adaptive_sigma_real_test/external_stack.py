import importlib.util
import os
import sys
from types import SimpleNamespace


REQUIRED_MODULES = [
    "constants",
    "utils_setup",
    "utils_nmpc",
    "utils_predictors",
    "utils_RL_agent",
]


def resolve_external_path(path: str) -> str:
    if not path:
        raise RuntimeError("external_stack_path is empty")

    candidates = []

    if os.path.isabs(path):
        candidates.append(path)
    else:
        cwd = os.getcwd()
        candidates.append(os.path.abspath(os.path.join(cwd, path)))
        candidates.append(os.path.abspath(path))

    # package-root-relative fallback
    this_dir = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.abspath(os.path.join(this_dir, "..", path)))
    candidates.append(os.path.abspath(os.path.join(this_dir, "..", "..", path)))

    checked = []
    for cand in candidates:
        checked.append(cand)
        if os.path.isdir(cand):
            return cand

    raise RuntimeError(
        f"Could not resolve external stack path from: {path}. Checked:\n" + "\n".join(checked)
    )


def _load_module_from_file(module_name: str, module_file: str):
    if not os.path.isfile(module_file):
        raise FileNotFoundError(module_file)

    spec = importlib.util.spec_from_file_location(module_name, module_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create import spec for {module_name} from {module_file}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_stack(external_stack_path: str):
    stack_dir = resolve_external_path(external_stack_path)

    # allow any internal imports inside the adaptive_sigma code
    if stack_dir not in sys.path:
        sys.path.insert(0, stack_dir)

    loaded = {}
    errors = {}

    for name in REQUIRED_MODULES:
        module_file = os.path.join(stack_dir, f"{name}.py")
        try:
            loaded[name] = _load_module_from_file(name, module_file)
        except Exception as exc:
            errors[name] = str(exc)

    if errors:
        msg = (
            f"Could not import the adaptive-sigma simulation stack from {stack_dir}. "
            f"Missing or broken modules:\n"
        )
        msg += "\n".join(f"{k}: {v}" for k, v in errors.items())
        raise RuntimeError(msg)

    return SimpleNamespace(
        stack_dir=stack_dir,
        constants=loaded["constants"],
        utils_setup=loaded["utils_setup"],
        utils_nmpc=loaded["utils_nmpc"],
        utils_predictors=loaded["utils_predictors"],
        utils_RL_agent=loaded["utils_RL_agent"],
    )
