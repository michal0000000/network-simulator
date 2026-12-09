
from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

"""
poznamky k implementacii:
- math.fsum() pouzity na presnejsie scitavanie float hodnot a obmedzenie zaokruhlovacich chyb
- random_split() zachovava celkovu hodnotu pri rozdelovani energie
- seed umoznuje reprodukovatelne nahodne rozdelenie
"""

def random_split(total: float, n: int, rng: random.Random) -> list[float]:
    """Split total into n parts whose sum equals total (within float precision)."""
    if n <= 0:
        raise ValueError("n must be >= 1")
    if n == 1:
        return [float(total)]

    cuts = sorted(rng.random() for _ in range(n - 1))
    parts = []
    prev = 0.0

    for c in cuts:
        parts.append(total * (c - prev))
        prev = c

    parts.append(total * (1.0 - prev))
    parts[-1] += total - math.fsum(parts)

    return [float(p) for p in parts]

@dataclass
class AuditEntry:
    event: str
    value: float = 0.0
    duration_s: float = 0.0
    tax: float = 0.0
    detail: str = ""
    t_wall: float = field(default_factory=time.time)

class Node:
    """One node. Hooks can modify output_value to consume or add energy."""

    def __init__(self, name: str, tax_rate: float = 0.0):
        self.name = name
        self.tax_rate = tax_rate
        self.received_value = 0.0
        self.output_value = 0.0
        self.consumed_tax = 0.0
        self.hook_consumption = 0.0
        self.audit: list[AuditEntry] = []
        self._hooks: list[Hook] = []

    def add_hook(self, fn: Hook) -> Hook:
        self._hooks.append(fn)
        return fn

    def clear_hooks(self) -> None:
        self._hooks.clear()

    def reset(self) -> None:
        """Reset per-run state. Hooks are preserved."""
        self.received_value = 0.0
        self.output_value = 0.0
        self.consumed_tax = 0.0
        self.hook_consumption = 0.0
        self.audit = []

    def _log(self, event, value=0.0, duration_s=0.0, tax=0.0, detail=""):
        e = AuditEntry(
            event,
            float(value),
            float(duration_s),
            float(tax),
            detail,
        )
        self.audit.append(e)
        return e

    def _compute_tax(self, value: float) -> float:
        # Negative energy does not generate a tax credit.
        tax = max(0.0, float(value)) * self.tax_rate
        self._log(
            "tax",
            value=value,
            tax=tax,
            detail=f"rate={self.tax_rate}",
        )
        return tax

    def receive(self, value: float) -> float:
        """Receive energy, deduct tax, execute hooks, return remaining energy."""
        t0 = time.perf_counter()

        self.received_value = float(value)
        self.output_value = float(value)

        self._log(
            "receive",
            value=value,
            detail=f"total_received={self.received_value}",
        )

        # Tax is deducted before hooks execute.
        self.consumed_tax = self._compute_tax(value)
        self.output_value -= self.consumed_tax

        for hook in self._hooks:
            before = self.output_value

            h0 = time.perf_counter()
            hook(self)

            self.hook_consumption += before - self.output_value

            self._log(
                "hook",
                value=self.output_value,
                duration_s=time.perf_counter() - h0,
                detail=getattr(hook, "__name__", "hook"),
            )

        self._log(
            "process",
            value=self.output_value,
            duration_s=time.perf_counter() - t0,
        )

        return self.output_value

class Network:
    """
    Network topology:
        entry -> hidden layers -> output

    Each node:
        1. Receives aggregated energy.
        2. Pays tax.
        3. Executes hooks.
        4. Distributes remaining energy.

    Hooks control their own energy consumption/modification.

    Output is the final output node balance after all taxes
    and hook modifications.
    """

    def __init__(self, *hidden_sizes: int, tax_rate: float = 0.01, seed=None):
        if not hidden_sizes or any(n < 1 for n in hidden_sizes):
            raise ValueError("need >= 1 hidden layer, each with >= 1 node")

        if not 0.0 <= tax_rate <= 1.0:
            raise ValueError("tax_rate must be in [0, 1]")

        self.tax_rate = tax_rate
        self.rng = random.Random(seed)

        self.entry = Node("entry", tax_rate)

        self.hidden = [
            [Node(f"hidden{l}_{i}", tax_rate) for i in range(n)]
            for l, n in enumerate(hidden_sizes, start=1)
        ]

        self.output = Node("output", tax_rate)

        self.layers = [[self.entry], *self.hidden, [self.output]]

        self._by_name = {
            node.name: node for node in self.all_nodes()
        }

    def add_hook(self, fn: Hook, layer=None, index=None) -> list[Hook]:
        """
        Attach hooks.

        add_hook(fn)                       -> every node
        add_hook(fn, layer=2)              -> entire hidden layer 2
        add_hook(fn, layer=2, index=0)     -> one node
        add_hook(fn, layer=2, index=[0,3])-> selected nodes
        add_hook(fn, layer=2, index=slice(1, None))
        add_hook(fn, layer=0)              -> entry
        add_hook(fn, layer=-1)             -> output
        add_hook(fn, layer="hidden1_0")    -> named node
        """
        if layer is None:
            if index is not None:
                raise ValueError("index requires a layer")
            nodes = self.all_nodes()

        elif isinstance(layer, str):
            nodes = [self._by_name[layer]]

        else:
            row = self.layers[layer]

            if index is None:
                nodes = row
            elif isinstance(index, int):
                nodes = [row[index]]
            elif isinstance(index, slice):
                nodes = row[index]
            else:
                nodes = [row[i] for i in index]

        return [node.add_hook(fn) for node in nodes]

    def all_nodes(self) -> list[Node]:
        return [node for layer in self.layers for node in layer]

    def run(self, value: float) -> dict:
        value = float(value)

        if not (math.isfinite(value) and value > 0):
            raise ValueError("entry node requires a positive finite float")

        nodes = self.all_nodes()

        for node in nodes:
            node.reset()

        wall0 = time.perf_counter()

        last = len(self.layers) - 1
        inbox: list[list[float]] = [[value]]

        for l, layer in enumerate(self.layers):
            nxt = (
                [[] for _ in self.layers[l + 1]]
                if l < last
                else None
            )

            for node, contribs in zip(layer, inbox):
                received = math.fsum(contribs)

                if l > 0:
                    node._log(
                        "aggregate",
                        value=received,
                        detail=f"contributions={contribs}",
                    )

                # Actually process the node.
                node.receive(received)

                if nxt is None:
                    continue

                t0 = time.perf_counter()

                parts = random_split(
                    node.output_value,
                    len(nxt),
                    self.rng,
                )

                node._log(
                    "split_send",
                    value=node.output_value,
                    duration_s=time.perf_counter() - t0,
                    detail=f"parts={parts}",
                )

                for j, part in enumerate(parts):
                    nxt[j].append(part)

            inbox = nxt

        total_time = time.perf_counter() - wall0

        total_hook_consumption = math.fsum(
            node.hook_consumption for node in nodes
        )

        total_tax = math.fsum(
            node.consumed_tax for node in nodes
        )

        node_time = math.fsum(
            event.duration_s
            for node in nodes
            for event in node.audit
            if event.event in ("process", "split_send")
        )

        return {
            "input": value,
            "output": self.output.output_value,
            "total_time": total_time,
            "node_time_sum": node_time,
            "total_tax": total_tax,
            "total_hook_consumption": total_hook_consumption,
            "audit": {
                node.name: [
                    asdict(event) for event in node.audit
                ]
                for node in nodes
            },
        }

if __name__ == "__main__":

    def slow(node: Node) -> None:
        time.sleep(max(0.0, node.received_value) * 0.001)

    def consume_energy(node: Node) -> None:
        node.output_value -= 2.0

    net = Network(3, 4, 2, 5, seed=42)

    net.add_hook(
        lambda node: print(
            f"{node.name}: {node.received_value:.4f}"
        )
    )

    net.add_hook(slow, layer=2)
    net.add_hook(slow, layer=3, index=[0, 1])
    net.add_hook(consume_energy, layer=1, index=0)

    result = net.run(100.0)

    print(f"input={result['input']}")
    print(f"output={result['output']}")
    print(f"total_time={result['total_time']:.4f}s")
    print(f"node_time_sum={result['node_time_sum']:.4f}s")
    print(f"total_hook_consumption={result['total_hook_consumption']:.4f}")
    print(f"total_tax={result['total_tax']:.4f}")
