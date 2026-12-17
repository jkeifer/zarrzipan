import ast
import re
import subprocess
import sys
import sysconfig

from importlib.metadata import packages_distributions, requires
from importlib.util import find_spec
from pathlib import Path


def _normalize(name: str) -> str:
    return re.sub(r'[-_.]+', '-', name).lower()


def test_console_script_runs():
    script = Path(sysconfig.get_path('scripts')) / 'zarrzipan'
    result = subprocess.run([script, '--help'], capture_output=True, text=True)  # noqa: S603
    assert result.returncode == 0, result.stderr
    assert 'compare' in result.stdout


def test_cli_imports_are_declared_requirements():
    # A module that is only installed transitively can vanish under the CLI.
    declared = {
        _normalize(re.match(r'[\w.-]+', requirement).group())
        for requirement in requires('zarrzipan')
    }
    providers = packages_distributions()

    source = Path(find_spec('zarrzipan.cli').origin).read_text()
    imported = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            imported.add(node.module.split('.')[0])

    undeclared = {
        module
        for module in imported - sys.stdlib_module_names - {'zarrzipan'}
        if declared.isdisjoint(_normalize(dist) for dist in providers.get(module, []))
    }
    assert not undeclared
