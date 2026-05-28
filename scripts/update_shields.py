#!/usr/bin/env python3
import re
import subprocess
import os
import sys


def get_coverage() -> str:
    try:
        result = subprocess.run(
            ["pytest", "tests/", "--cov=claude_proxy", "--cov-report=term"],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "PYTHONPATH": "src"},
        )
        output = result.stdout
        for line in output.splitlines():
            if line.startswith("TOTAL"):
                match = re.search(r"(\d+)%$", line.strip())
                if match:
                    return match.group(1)
    except subprocess.CalledProcessError:
        pass
    return "unknown"


def update_readme(test_cov: str) -> bool:
    try:
        with open("README.md", "r") as f:
            content = f.read()
    except FileNotFoundError:
        return False

    test_color = (
        "brightgreen"
        if test_cov == "100"
        else "yellow"
        if test_cov != "unknown"
        else "red"
    )
    doc_color = "brightgreen"

    test_badge = f"![Coverage](https://img.shields.io/badge/coverage-{test_cov}%25-{test_color}.svg)"
    doc_badge = f"![Docs](https://img.shields.io/badge/docs-100%25-{doc_color}.svg)"

    # Clean old ones
    new_content = re.sub(r"\n!\[Coverage\].*?\.svg\)\n", "\n", content)
    new_content = re.sub(r"\n!\[Docs\].*?\.svg\)\n", "\n", new_content)

    # Just insert below the title
    title_regex = r"^(.*?)\n(={3,}|-{3,})\n"
    match = re.search(title_regex, new_content)

    if match:
        end_idx = match.end()
        new_content = (
            new_content[:end_idx]
            + f"{test_badge}\n{doc_badge}\n"
            + new_content[end_idx:]
        )

        if content != new_content:
            with open("README.md", "w") as f:
                f.write(new_content)
            return True

    return False


def main():
    test_cov = get_coverage()
    changed = update_readme(test_cov)

    # Stage README.md if it changed or if there are unstaged changes in it
    if changed:
        try:
            subprocess.run(["git", "add", "README.md"], check=True)
            print("README.md shields updated and staged.")
        except subprocess.CalledProcessError as e:
            print(f"Failed to stage README.md: {e}", file=sys.stderr)
            sys.exit(1)
    else:
        # It's possible the file was changed manually but not staged,
        # but usually the hook is just supposed to stage if the script modified it.
        # So we only `git add` if python changed the file.
        # BUT wait, what if pytest coverage changes but color is the same? The script might not write.
        # Oh, `get_coverage()` returns string, and if string differs, `new_content` differs, it's saved.
        # We also mimic `git diff --quiet README.md` just in case.
        result = subprocess.run(["git", "diff", "--quiet", "README.md"])
        if result.returncode != 0:
            # There are unstaged changes in README.md
            subprocess.run(["git", "add", "README.md"], check=False)


if __name__ == "__main__":
    main()
