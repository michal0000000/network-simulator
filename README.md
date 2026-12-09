# network_simulator

Tiny energy propagation simulator. One entry, configurable hidden layers, one output.

Values are randomly split between nodes (sum preserved). Each node deducts tax, then runs its hooks. Hooks can consume or modify energy. Output is the remaining energy after all deductions.

## Install

No dependencies. Just copy `network_simulator.py`.

## Basic usage

```python
from network_simulator import Network

net = Network(3, 4, 2, tax_rate=0.01, seed=42)
result = net.run(100.0)

print(result["input"])
print(result["output"])
print(result["total_tax"])
print(result["total_time"])
```

## Hooks

Hooks run when a node receives energy. Signature: `fn(node)`.

```python
import time

net.add_hook(
    lambda node: time.sleep(node.received_value * 0.01),
    layer=1,
    index=0
)
```

Hooks can also consume energy:

```python
def consume(node):
    node.output_value -= 5.0

net.add_hook(consume, layer=2)
```

Attach hooks using:

- `net.add_hook(fn)` — all nodes
- `net.add_hook(fn, layer=1)` — entire layer
- `net.add_hook(fn, layer=1, index=0)` — one node
- `net.add_hook(fn, layer="entry")` — named node

## Audit

Every node has `node.audit`, containing events such as `receive`, `tax`, `hook`, `process` and `split_send`.

The complete audit is also available in:

```python
result["audit"]
```

## Configuration

```python
Network(3, 4, 2, tax_rate=0.01, seed=42)
```

- Positional arguments define hidden layer sizes (any number of layers).
- `tax_rate` applies to every node.
- `seed` makes random splits reproducible.

## Result

`run()` returns:

- `input`
- `output`
- `total_tax`
- `total_time`
- `node_time_sum`
- `audit`

## Run demo

```bash
python3 network_simulator.py
```