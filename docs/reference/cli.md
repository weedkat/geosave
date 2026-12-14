# CLI

## geosave create

From the folder that will hold your project, run the following with the
[base install](../get-started/install.md).

```bash
geosave create landcover
cd landcover
```

This creates `main.py`, `README.md`, `.env.example`, `.gitignore` and the
empty `configs/`, `data/` and `artifacts/` directories.

```text
geosave create [OPTIONS] NAME
```

| Argument | Meaning |
| --- | --- |
| `NAME` | New or empty workspace directory |
| `--force` | Permit unrelated files in an existing directory. Conflicts with any of the four workspace files still stop creation. |

Use the `ml` extra to run `main.py`. Add a [training table](../guides/train.md#the-table)
and [configuration](../guides/train.md#the-config) before launching the first fit.
