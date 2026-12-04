import ast
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[2] / "app"

ALLOWED_APP_IMPORTS: dict[str, set[str]] = {
    "core": {"core"},
    "schemas": set(),
    "security": {"core"},
    "integrations": {"core", "security", "integrations"},
    "agent": {"core", "schemas", "integrations", "agent"},
    "api": {"core", "schemas", "security", "integrations", "agent", "api"},
}

FORBIDDEN_THIRD_PARTY: dict[str, set[str]] = {
    "core": {"fastapi", "starlette", "langchain", "langchain_core", "langchain_google_genai", "langgraph", "httpx", "jwt"},
    "schemas": {"fastapi", "starlette", "langchain", "langchain_core", "langchain_google_genai", "langgraph", "httpx", "jwt", "pydantic_settings"},
    "security": {"fastapi", "starlette", "httpx", "langchain", "langchain_core", "langchain_google_genai", "langgraph"},
    "integrations": {"fastapi", "starlette", "langgraph"},
    "agent": {"fastapi", "starlette"},
}

AGENT_ORDER = [
    "message_utils",
    "state",
    "prompts",
    "tool_effects",
    "runtime",
    "tools",
    "input_builder",
    "output_mapper",
    "nodes",
    "graph",
    "service",
]


def _collect_imports(file_path: Path) -> set[str]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    return imports


def test_init_files_have_no_reexports() -> None:
    for init_file in APP_ROOT.rglob("__init__.py"):
        assert _collect_imports(init_file) == set(), f"{init_file} must not re-export imports"


def test_layer_import_boundaries() -> None:
    for py_file in sorted(APP_ROOT.rglob("*.py")):
        rel = py_file.relative_to(APP_ROOT)
        if rel.name == "__init__.py":
            continue

        imports = _collect_imports(py_file)
        if rel == Path("main.py"):
            for mod in imports:
                top = mod.split(".")[0]
                if top == "app":
                    layer = mod.split(".")[1]
                    assert layer in {"api", "core"}, f"main.py cannot import app.{layer}"
                else:
                    assert top in {"fastapi"}, f"main.py should not import third-party {top}"
            continue

        layer = rel.parts[0]
        assert layer in ALLOWED_APP_IMPORTS, f"Unexpected top-level package app/{layer}"

        for mod in imports:
            top = mod.split(".")[0]
            if top == "app":
                target_layer = mod.split(".")[1]
                assert target_layer in ALLOWED_APP_IMPORTS[layer], (
                    f"{rel}: app.{layer} is not allowed to import app.{target_layer} ({mod})"
                )
            else:
                forbidden = FORBIDDEN_THIRD_PARTY.get(layer, set())
                assert top not in forbidden, f"{rel}: app.{layer} must not import {top}"


def test_integrations_subpackages_are_independent() -> None:
    integrations_dir = APP_ROOT / "integrations"
    for py_file in sorted(integrations_dir.rglob("*.py")):
        rel = py_file.relative_to(integrations_dir)
        if rel.name == "__init__.py" or len(rel.parts) < 2:
            continue
        subpkg = rel.parts[0]
        for mod in _collect_imports(py_file):
            if mod.startswith("app.integrations."):
                target_subpkg = mod.split(".")[2]
                assert target_subpkg == subpkg, (
                    f"app/integrations/{rel} must not depend on sibling app.integrations.{target_subpkg}"
                )


def test_agent_internal_dag_order() -> None:
    agent_dir = APP_ROOT / "agent"
    rank = {name: idx for idx, name in enumerate(AGENT_ORDER)}
    for py_file in sorted(agent_dir.glob("*.py")):
        if py_file.name == "__init__.py":
            continue
        module_name = py_file.stem
        assert module_name in rank, f"Unexpected module app/agent/{py_file.name}"
        for mod in _collect_imports(py_file):
            if mod.startswith("app.agent."):
                target_mod = mod.split(".")[2]
                assert rank[target_mod] < rank[module_name], (
                    f"app/agent/{py_file.name} imports app.agent.{target_mod} which is not strictly to its left"
                )
