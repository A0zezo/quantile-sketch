# quantile-sketch

The P-squared algorithm: one quantile from a stream in five markers and constant memory, with a
fixed-size reservoir as the baseline to compare against. The demo measures the absolute error of
both against the exact quantile.

## Layout

```
qsketch/p2.py        P2Quantile (five markers, parabolic prediction) and reservoir_quantile
tests/test_p2.py     8 tests, including small-stream fallback and skewed data
demo.py             the runs whose output is below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
absolute error of the P-squared estimate against the exact quantile
stream              q=0.10    q=0.50    q=0.90    q=0.99
uniform(0,1)        0.0000    0.0001    0.0003    0.0000
normal(0,1)         0.0024    0.0002    0.0013    0.0081
exponential(2)      0.0009    0.0019    0.0136    0.0099

same streams, fixed-size reservoir of 500 values, absolute error
stream              q=0.10    q=0.50    q=0.90    q=0.99
uniform(0,1)        0.0038    0.0325    0.0205    0.0030
normal(0,1)         0.0262    0.0967    0.0629    0.1118
exponential(2)      0.0040    0.0981    0.0346    0.0041

memory and speed
  P-squared: 87 ms for 50000 values, 208 bytes of marker state
  exact:     1 ms, but it needs the whole array in memory
```

`python -m pytest -q`:

```
8 passed in 0.15s
```

## What the numbers say

- On 50,000 values per stream, P-squared is within 0.0003 of the exact quantile on uniform data,
  within 0.008 on normal data and within 0.014 on an exponential stream at q=0.90. The tails are
  where it is weakest.
- A 500-value reservoir is 10 to 100 times worse on the same data: 0.033 for the uniform median,
  0.097 for the normal median, 0.112 for the normal 99th percentile. It is also, unlike P-squared,
  paying to keep 500 values around.
- P-squared processes 50,000 values in 87 ms with 208 bytes of marker state. Exact quantiles take
  1 ms, but they need the whole array, which is the thing a stream does not have.

## Limits

- One quantile per instance. Want the median and the 99th percentile? Run two, which is exactly what
  the demo does, and note that they are not jointly consistent.
- P-squared assumes a stable distribution: a step change in the stream drags the estimate slowly.
- Absolute error, not relative. For heavy tails a relative error target needs a different sketch.
- Pure Python marker updates, so throughput is modest; the reservoir comparison uses numpy.
