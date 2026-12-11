"""CPU check: a pytree type registered after compiling makes torch.compile recompile, and
dream.PytreeFreeze prevents it. This is what froze the dream at the first chat change: klein's
libraries (transformers, diffusers) register ~107 output types when imported, and the dream's
graphs guard on torch.utils._pytree.SUPPORTED_NODES.

    .venv/Scripts/python tests/graph_keeper_check.py      -> prints FREEZE OK
"""
from __future__ import annotations

import dataclasses
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402
import torch.utils._pytree as pt  # noqa: E402

from oneiro.dream import PytreeFreeze  # noqa: E402

compiles = 0


def counting_backend(gm, example_inputs):
    global compiles
    compiles += 1
    return gm.forward


def make_fn():
    @torch.compile(backend=counting_backend, fullgraph=True)
    def fn(d):  # walks a pytree inside the graph, as the dream's code does
        return sum(t.sum() for t in pt.tree_leaves(d))
    return fn


def late_type(name):
    @dataclasses.dataclass
    class Out:
        x: torch.Tensor
    Out.__name__ = Out.__qualname__ = name
    Out.__module__ = "transformers.fake_outputs"
    return Out


def main() -> None:
    global compiles
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    d = {"a": torch.ones(3), "b": [torch.ones(2), torch.ones(4)]}

    # 1. without the freeze: a later registration recompiles
    fn = make_fn()
    fn(d)
    n0 = compiles
    pt.register_dataclass(late_type("LateOutputA"))
    fn(d)
    print(f"without freeze: {compiles - n0} recompile(s) after a late registration")
    assert compiles - n0 == 1, "expected the guard on the pytree registry to fire (torch changed?)"

    # 2. with the freeze: late registrations from other libraries are skipped, no recompile
    torch._dynamo.reset()
    compiles = 0
    fn = make_fn()
    fn(d)
    freeze = PytreeFreeze()
    n0 = compiles
    late = late_type("LateOutputB")
    pt.register_dataclass(late)
    pt.register_pytree_node(late_type("LateOutputC"), lambda o: ([o.x], None), lambda xs, c: None)
    fn(d)
    fn(d)
    print(f"with freeze: {compiles - n0} recompile(s); skipped {freeze.skipped}")
    assert compiles == n0, "freeze did not stop the recompile"
    assert late not in pt.SUPPORTED_NODES and len(freeze.skipped) == 2
    # torch's own types still register
    own = late_type("TorchOwn")
    own.__module__ = "torch.fake"
    pt.register_dataclass(own)
    assert own in pt.SUPPORTED_NODES
    freeze.undo()
    assert pt._private_register_pytree_node is not freeze._register
    print("FREEZE OK")


if __name__ == "__main__":
    main()
