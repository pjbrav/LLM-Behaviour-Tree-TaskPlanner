"""Compile a validated :class:`Plan` into a py_trees 2.x behaviour tree bound to a robot."""

from __future__ import annotations

from typing import Any, Literal, Protocol

import py_trees

from btplanner.schema import (
    ActionNode,
    ConditionNode,
    DecoratorNode,
    Node,
    Plan,
    SelectorNode,
    SequenceNode,
)

StepResult = Literal["running", "success", "failure"]


class RobotInterface(Protocol):
    """What a leaf needs from the robot (the PyBullet robot, or a fake in tests)."""

    def start_action(self, name: str, params: dict[str, Any], node_path: str) -> None: ...

    def step_action(self) -> StepResult: ...

    def cancel_action(self) -> None: ...

    def check_condition(self, name: str, params: dict[str, Any]) -> bool: ...


_STATUS = {
    "running": py_trees.common.Status.RUNNING,
    "success": py_trees.common.Status.SUCCESS,
    "failure": py_trees.common.Status.FAILURE,
}


class ActionBehaviour(py_trees.behaviour.Behaviour):
    def __init__(self, node: ActionNode, robot: RobotInterface, path: str) -> None:
        super().__init__(name=f"{node.name}({_fmt(node.params)})")
        self.node, self.robot, self.path = node, robot, path

    def initialise(self) -> None:
        self.robot.start_action(self.node.name, dict(self.node.params), self.path)

    def update(self) -> py_trees.common.Status:
        return _STATUS[self.robot.step_action()]

    def terminate(self, new_status: py_trees.common.Status) -> None:
        if new_status == py_trees.common.Status.INVALID:
            self.robot.cancel_action()


class ConditionBehaviour(py_trees.behaviour.Behaviour):
    def __init__(self, node: ConditionNode, robot: RobotInterface) -> None:
        super().__init__(name=f"{node.name}?({_fmt(node.params)})")
        self.node, self.robot = node, robot

    def update(self) -> py_trees.common.Status:
        ok = self.robot.check_condition(self.node.name, dict(self.node.params))
        return py_trees.common.Status.SUCCESS if ok else py_trees.common.Status.FAILURE


def _fmt(params: dict[str, Any]) -> str:
    return ", ".join(f"{v}" for v in params.values())


def compile_node(node: Node, robot: RobotInterface, path: str = "root") -> py_trees.behaviour.Behaviour:
    if isinstance(node, SequenceNode):
        seq = py_trees.composites.Sequence(name="sequence", memory=True)
        seq.add_children([compile_node(c, robot, f"{path}/{i}") for i, c in enumerate(node.children)])
        return seq
    if isinstance(node, SelectorNode):
        sel = py_trees.composites.Selector(name="selector", memory=True)
        sel.add_children([compile_node(c, robot, f"{path}/{i}") for i, c in enumerate(node.children)])
        return sel
    if isinstance(node, DecoratorNode):
        child = compile_node(node.child, robot, f"{path}/child")
        n = node.n or 1
        if node.decorator == "inverter":
            return py_trees.decorators.Inverter(name="inverter", child=child)
        if node.decorator == "force_success":
            return py_trees.decorators.FailureIsSuccess(name="force_success", child=child)
        if node.decorator == "retry":
            return py_trees.decorators.Retry(name=f"retry x{n}", child=child, num_failures=n)
        return py_trees.decorators.Repeat(name=f"repeat x{n}", child=child, num_success=n)
    if isinstance(node, ConditionNode):
        return ConditionBehaviour(node, robot)
    return ActionBehaviour(node, robot, path)


def compile_plan(plan: Plan, robot: RobotInterface) -> py_trees.trees.BehaviourTree:
    return py_trees.trees.BehaviourTree(root=compile_node(plan.root, robot))


def run_tree(tree: py_trees.trees.BehaviourTree, max_ticks: int = 20000) -> py_trees.common.Status:
    """Tick until the root leaves RUNNING (or the tick budget is spent)."""
    for _ in range(max_ticks):
        tree.tick()
        status = tree.root.status
        if status != py_trees.common.Status.RUNNING:
            return status
    tree.interrupt()
    return py_trees.common.Status.FAILURE
