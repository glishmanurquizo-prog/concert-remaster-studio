import ast
import sys
from functools import cache
from pathlib import Path
from types import ModuleType


@cache
def load_engine() -> ModuleType:
    """Load only the local engine definitions before the Modal deployment boundary."""
    path = Path(__file__).with_name("modal_app.py")
    tree = ast.parse(path.read_bytes(), filename=str(path))
    definitions = []
    for node in tree.body:
        if isinstance(node, ast.Import) and any(alias.name == "modal" for alias in node.names):
            continue
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "app" for t in node.targets
        ):
            break
        definitions.append(node)
    else:
        raise RuntimeError("No se encontró el límite del motor de inferencia")
    tree.body = definitions
    if any(
        isinstance(n, ast.Name)
        and n.id == "modal"
        or isinstance(n, ast.ImportFrom)
        and n.module == "modal"
        for n in ast.walk(tree)
    ):
        raise RuntimeError("El motor requiere Modal")
    engine = ModuleType("core.vsr_cloud._inference_engine")
    engine.__file__ = str(path)
    sys.modules[engine.__name__] = engine
    try:
        exec(compile(tree, str(path), "exec"), engine.__dict__)
    except BaseException:
        sys.modules.pop(engine.__name__, None)
        raise
    return engine
