"""Check the reviewer environment, file inventory and extracted research definitions."""
import ast
import subprocess
import importlib.metadata
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def definitions(path: Path) -> dict[str, str]:
    text = path.read_text(encoding='utf-8')
    result = {}
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        else:
            continue
        result[name] = ast.get_source_segment(text, node)
    return result


def main() -> None:
    if sys.version_info[:2] != (3, 13):
        raise SystemExit('Use the CPython 3.13 environment created by make setup.')
    for filename in ('requirements-submission.txt', 'requirements-demo.txt'):
        for line in (ROOT/filename).read_text().splitlines():
            if not line or line.startswith('#'):
                continue
            name, pin = line.split('==')
            try:
                version = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                version = 'missing'
            if version != pin:
                raise SystemExit(f'{name}: expected {pin}, found {version}. Run make setup.')
    subprocess.run(['sha256sum', '--quiet', '-c', 'PACKAGE.sha256'], cwd=ROOT, check=True)
    excerpts = definitions(ROOT/'scripts/probe_and_freeze.py')
    original = {}
    for module in ('e1_l_probe.py','e1_p.py'):
        original.update(definitions(ROOT/'science/training'/module))
    if not excerpts or any(original.get(k) != v for k,v in excerpts.items()):
        raise SystemExit('Probe or freeze excerpt differs from the historical definition.')
    print(f'Environment pins, package file hashes and {len(excerpts)} historical definitions checked.')


if __name__ == '__main__':
    main()
