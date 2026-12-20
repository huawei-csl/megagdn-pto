"""Offline signature-compatibility unit tests for vllm_patch/chunk_gated_delta_rule.py.

Verifies that every call from ``vllm_patch/chunk_gated_delta_rule.py`` into
``megagdn_pto.kernel_libs`` and ``megagdn_pto.mega_kernel`` binds cleanly
against the target function's real signature without requiring NPU/CANN or
``torch_npu`` to be installed.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent
KERNEL_LIBS_PATH = REPO_ROOT / "megagdn_pto" / "kernel_libs.py"
MEGA_KERNEL_PATH = REPO_ROOT / "megagdn_pto" / "mega_kernel.py"
VLLM_PATCH_GDN_PATH = REPO_ROOT / "vllm_patch" / "chunk_gated_delta_rule.py"

EXPECTED_RUNNERS = {
    "run_chunk_cumsum": KERNEL_LIBS_PATH,
    "run_scaled_dot_kkt": KERNEL_LIBS_PATH,
    "run_wy_fast": KERNEL_LIBS_PATH,
    "run_chunk_h": KERNEL_LIBS_PATH,
    "run_chunk_o": KERNEL_LIBS_PATH,
    "run_mega_kernel": MEGA_KERNEL_PATH,
}


def _signature_from_funcdef(node: ast.FunctionDef) -> inspect.Signature:
    """Build an ``inspect.Signature`` from an ``ast.FunctionDef`` without importing."""
    args = node.args
    params: list[inspect.Parameter] = []

    positional = list(args.posonlyargs) + list(args.args)
    num_pos_defaults = len(args.defaults)
    first_default_idx = len(positional) - num_pos_defaults
    num_posonly = len(args.posonlyargs)

    for idx, arg in enumerate(positional):
        kind = (
            inspect.Parameter.POSITIONAL_ONLY
            if idx < num_posonly
            else inspect.Parameter.POSITIONAL_OR_KEYWORD
        )
        default = (
            None
            if idx >= first_default_idx
            else inspect.Parameter.empty
        )
        params.append(inspect.Parameter(arg.arg, kind, default=default))

    if args.vararg is not None:
        params.append(
            inspect.Parameter(args.vararg.arg, inspect.Parameter.VAR_POSITIONAL)
        )

    for arg, kw_default in zip(args.kwonlyargs, args.kw_defaults):
        default = (
            None
            if kw_default is not None
            else inspect.Parameter.empty
        )
        params.append(
            inspect.Parameter(
                arg.arg,
                inspect.Parameter.KEYWORD_ONLY,
                default=default,
            )
        )

    if args.kwarg is not None:
        params.append(
            inspect.Parameter(args.kwarg.arg, inspect.Parameter.VAR_KEYWORD)
        )

    return inspect.Signature(params)


def _extract_signatures(path: Path) -> dict[str, inspect.Signature]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    sigs: dict[str, inspect.Signature] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            sigs[node.name] = _signature_from_funcdef(node)
    return sigs


def _find_calls(path: Path, target_names: set[str]) -> list[tuple[str, int, ast.Call]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[str, int, ast.Call]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in target_names:
                found.append((node.func.id, node.lineno, node))
    return sorted(found, key=lambda item: item[1])


class TestVllmPatchGdnSignatures(unittest.TestCase):
    def test_all_gdn_runner_calls_match_signatures(self) -> None:
        sigs_by_file = {
            KERNEL_LIBS_PATH: _extract_signatures(KERNEL_LIBS_PATH),
            MEGA_KERNEL_PATH: _extract_signatures(MEGA_KERNEL_PATH),
        }

        calls = _find_calls(VLLM_PATCH_GDN_PATH, set(EXPECTED_RUNNERS))
        called_names = {name for name, _, _ in calls}
        self.assertEqual(
            called_names,
            set(EXPECTED_RUNNERS),
            f"Expected calls to all GDN runners {sorted(EXPECTED_RUNNERS)}, "
            f"found {sorted(called_names)}",
        )

        errors: list[str] = []
        for name, lineno, call in calls:
            src_file = EXPECTED_RUNNERS[name]
            sig = sigs_by_file[src_file][name]

            if any(isinstance(a, ast.Starred) for a in call.args):
                self.fail(f"{name} at line {lineno} uses *args unpacking")
            if any(kw.arg is None for kw in call.keywords):
                self.fail(f"{name} at line {lineno} uses **kwargs unpacking")

            pos_args = [object() for _ in call.args]
            kw_args = {kw.arg: object() for kw in call.keywords if kw.arg is not None}
            try:
                sig.bind(*pos_args, **kw_args)
            except TypeError as exc:
                errors.append(
                    f"{VLLM_PATCH_GDN_PATH.name}:{lineno} {name}(...) -> {exc}"
                )

        if errors:
            self.fail(
                "Signature mismatch(es) between vllm_patch/chunk_gated_delta_rule.py "
                "and megagdn_pto:\n  " + "\n  ".join(errors)
            )


if __name__ == "__main__":
    unittest.main()
