# radiantarray

Periodic method of moments for printed phased-array elements, plus sweeps, coupling, a design
search and exports to the antenna stack. Read `docs/theory.md` before changing the solver and
`docs/validation.md` for what is known about its accuracy.

## Commands

```bash
uv sync --all-extras --group dev
uv run pytest                          # everything, about a minute
uv run pytest -m "not consumers"       # without the packages that read the exports
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run mkdocs build --strict
uv run python examples/validate_published.py
```

`.venv` is a symlink to `~/.venvs/radiantarray`: virtual environments break inside iCloud folders.

## Rules

- Conventions are fixed: `exp(+jωt)`, SI, radians inside, boresight +z, cell phase
  `exp(-j k_t·r)`, Ludwig-3. Each module in `interop/` converts for its consumer.
- Numbers in the docs come from `examples/validate_published.py`, an example or a named test.
  Change the code, rerun, then change the number.
- Never loosen a tolerance to pass. A missed bar is a strict `xfail` that states the miss, and a
  "no" in `docs/validation.md`.
- Power balance and reciprocity hold by construction. Do not present them as accuracy.
- A port gap has a physical width. Never derive it from the mesh.
- Warnings are errors in tests. Refine the mesh or catch the specific warning.
- The repository is public. `*.local.md` files and paper PDFs stay out of git.

## Traps

- A module and an exported function must not share a name: importing `radiantarray.connected_slot`
  as a module would replace the function of that name.
- Blind spots are narrow. A 2 degree grid steps over the one of PUMA Table IV, so finish a design
  with `verify`. Predictions from the layers alone are a hint; the metal moves and adds spots.
- hatchling 1.32 writes metadata that twine rejects; the pin in `pyproject.toml` is deliberate.
