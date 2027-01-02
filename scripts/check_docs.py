"""Check local handbook links and Python entry points without running the examples."""

import ast
import re
import shlex
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"\[[^\]\n]*\]\(([^()\s]+)\)")
COMMAND = re.compile(r"(?:^|\x60)python (?:-m ([\w.]+)|([\w/]+\.py))\b")
EXTERNAL = {"http", "https"}
TOOLS = {"pip", "pytest", "ruff", "uvicorn", "venv"}


def relative_target(source, target):
    parsed = urlsplit(target)
    if parsed.scheme in EXTERNAL:
        return
    if parsed.scheme or parsed.netloc:
        raise ValueError(f"unexpected URL {target}")
    if not parsed.path:
        return
    path = (source.parent / unquote(parsed.path)).resolve()
    if not path.is_relative_to(ROOT) or not path.exists():
        raise ValueError(f"broken local path {target}")


def entrypoint(module, script):
    if module in TOOLS:
        return
    if script:
        path = ROOT / script
    else:
        package = ROOT.joinpath(*module.split("."))
        path = package / "__main__.py" if package.is_dir() else package.with_suffix(".py")
    if not path.is_file() or not path.resolve().is_relative_to(ROOT):
        raise ValueError(f"missing Python entry point {module or script}")
    if "__main__" not in path.read_text(encoding="utf-8"):
        raise ValueError(f"{module or script} is not an executable module")


def check(source):
    code = None
    errors = []
    for number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        try:
            if line.startswith("```"):
                if code is None:
                    code = (line[3:].strip(), [])
                else:
                    if code[0] == "python":
                        ast.parse("\n".join(code[1]))
                    code = None
                continue
            if code is not None:
                code[1].append(line)
            else:
                for target in LINK.findall(line):
                    relative_target(source, target)
            for module, script in COMMAND.findall(line):
                entrypoint(module, script)
            if line.startswith("python -m pytest "):
                for target in shlex.split(line):
                    if target.startswith("tests/"):
                        relative_target(ROOT / "README.md", target.split("::")[0])
        except (ValueError, SyntaxError) as exc:
            errors.append(f"{source.relative_to(ROOT)}:{number}: {exc}")
    if code is not None:
        errors.append(f"{source.relative_to(ROOT)}: unclosed fenced code block")
    return errors


def main():
    sources = [
        ROOT / "README.md",
        ROOT / "skills/README.md",
        *sorted((ROOT / "docs").rglob("*.md")),
    ]
    errors = [error for source in sources for error in check(source)]
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"Checked {len(sources)} manuals, local links, Python examples and entry points.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
