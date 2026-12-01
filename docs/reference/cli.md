# CLI

## geosave create

Create an editable workspace from one task and training method.

```text
geosave create [OPTIONS] [NAME]

Arguments:
  NAME           Directory to create the workspace in.

Options:
  -t, --task     Task to generate, or blank.
  -m, --method   Training method for the task.
  --copy-training / --library-training
                 Copy the method's Lightning code into training/, or use it
                 from the library (the default with --task).
  --force        Allow unrelated files in the destination.
```

Without `--task`, the command asks for the task, the method and where the
training code lives.
