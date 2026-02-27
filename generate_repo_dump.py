"""
generate_repo_dump.py

Generates a single text file (repo_contents.txt) containing the raw content
of every file in this repository, excluding git internals and byte-compiled
cache directories.

Usage:
    python generate_repo_dump.py
"""

import os

# Directories to skip entirely
SKIP_DIRS = {".git", ".ipynb_checkpoints", "__pycache__"}

# Output file name (placed at the repo root)
OUTPUT_FILE = "repo_contents.txt"

SEPARATOR = "=" * 72


def collect_files(root: str, skip_files: set):
    """Yield (relative_path, absolute_path) for every file under *root*.

    Files whose absolute path is in *skip_files* are excluded.
    Results are sorted globally so that files from different sub-directories
    appear in a consistent, predictable order.
    """
    entries = []
    for dirpath, dirnames, filenames in os.walk(root):
        # Prune directories we want to skip (modifying in-place prevents descent)
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for filename in filenames:
            abs_path = os.path.abspath(os.path.join(dirpath, filename))
            if abs_path in skip_files:
                continue
            rel_path = os.path.relpath(abs_path, root)
            entries.append((rel_path, abs_path))
    return sorted(entries, key=lambda x: x[0])


def main():
    repo_root = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.abspath(os.path.join(repo_root, OUTPUT_FILE))

    files = collect_files(repo_root, skip_files={output_path})

    with open(output_path, "w", encoding="utf-8") as out:
        out.write("QMB_sim Repository — Full Source Dump\n")
        out.write(f"Generated from: {repo_root}\n")
        out.write(f"Total files: {len(files)}\n")
        out.write(SEPARATOR + "\n\n")

        for rel_path, abs_path in files:

            out.write(f"FILE: {rel_path}\n")
            out.write(SEPARATOR + "\n")
            try:
                with open(abs_path, "r", encoding="utf-8", errors="replace") as f:
                    out.write(f.read())
            except Exception as exc:
                out.write(f"[Could not read file: {exc}]\n")
            out.write("\n" + SEPARATOR + "\n\n")

    print(f"Done. Output written to: {output_path}")


if __name__ == "__main__":
    main()
