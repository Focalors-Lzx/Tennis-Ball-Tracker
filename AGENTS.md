# Repository Guidelines

## Project Structure & Module Organization
- `main.py` holds the current application entry point and example logic.
- No dedicated `tests/`, `src/`, or `assets/` directories are present yet; add them when the project grows (e.g., `tests/` for automated checks).

## Build, Test, and Development Commands
- `python main.py`: run the script locally.
- There is no build system or test runner configured yet. If you introduce one, document it here with the exact command (e.g., `pytest` or `python -m pytest`).

## Coding Style & Naming Conventions
- Follow standard Python conventions (PEP 8) for readability.
- Indentation: 4 spaces per level; avoid tabs.
- Naming: `snake_case` for functions and variables, `PascalCase` for classes, `UPPER_SNAKE_CASE` for constants.
- Keep modules small and focused; prefer one clear responsibility per file when expanding beyond `main.py`.

## Testing Guidelines
- No tests are present today. If you add tests, place them under `tests/` and name them `test_*.py` to work with common Python tooling.
- Include unit tests for new logic and regression tests for bug fixes.

## Commit & Pull Request Guidelines
- This repository is not currently a Git repository, so there is no commit history to infer conventions.
- If Git is added, use short, imperative commit subjects (e.g., “Add ball detection loop”).
- For pull requests, include a clear description of changes, linked issues if applicable, and screenshots or logs when behavior changes.

## Agent Notes
- Keep instructions and examples in this file up to date as the project adds tooling or structure.
