# Prediction lifecycle

<ol class="gs-flow">
<li><strong>Inputs</strong>Supply observations</li>
<li><strong>Pipeline</strong>Run the workflow</li>
<li><strong>Output</strong>Inspect the result</li>
</ol>

```python title="With a pipeline that accepts a region"
print(pipeline)

output = pipeline(region=region)
```

A pipeline defines the inputs it accepts, the operations it runs and the
result it returns. A [custom pipeline](../guides/develop.md#supply-application-inputs)
can call another pipeline and interpret its result. For example,
[notebook 04](../examples/04_pipeline.md) turns tree probabilities into a forest mask.

## Preparation

The [built-in raster pipelines](../reference/ml.md#raster-inputs) offer two
ways to supply observations. Both use the release's preprocessing recipe.

```text
region  → acquire → materialize ─┐
                                 ├→ preprocess → predict
rasters → use supplied data ─────┘
```

Products acquire observations. Preprocessing determines the model inputs,
including their names, band order and units. A release can apply the same
recipe to [files or a region](../guides/pipeline.md).

## From observations to predictions

The task determines what a prediction represents. An image classifier
returns one class per group of observations. A dense model predicts at
each pixel. See [output types and shapes](../reference/ml.md#task-outputs).

Inspect a result in memory or call its [publication method](../guides/pipeline.md#publish-the-result)
to save it. The same pipeline can produce many results with different
inputs and execution settings.
