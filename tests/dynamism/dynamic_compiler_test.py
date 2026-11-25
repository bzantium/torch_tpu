# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU unit tests for DynamicCompiler and DynamicTpuCompiledExecutable."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import copy
import sys
import types
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._dynamo.backends import common as dynamo_common
from torch_tpu._internal.compile import compiler
from torch_tpu._internal.compile.dynamic import dynamic_compiler
from torch_tpu._internal.compile.dynamic import dynamic_executable
from torch_tpu._internal.compile.dynamic import sym_bounds_manager
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils


class _FakeCompiledArtifact(compiler.CompiledArtifact):

  def __call__(
      self,
      inputs: Sequence[Any],
      output_shapes: Any = None,
  ) -> tuple[torch.Tensor]:
    del output_shapes
    scalar_tensor, weight = inputs
    return (weight + scalar_tensor.to(weight.dtype),)

  def __reduce__(self):
    return (_FakeCompiledArtifact, ())


class _FakeStaticCompiler(compiler.StaticCompiler):

  def __init__(self):
    super().__init__(async_compile=False)

  def __call__(
      self,
      graph_module: torch.fx.GraphModule,
      example_inputs: Sequence[Any],
      **kwargs: Any,
  ) -> compiler.CompiledArtifact:
    del graph_module, example_inputs, kwargs
    return _FakeCompiledArtifact()


class DynamicCompilerTest(seed_test_utils.RepeatableTest):

  def test_zero_element_dynamic_input_check_is_guard_free(self):
    seen: dict[str, Any] = {}

    def fw_compiler(graph_module, example_inputs):
      shape_env = next(
          x.node.shape_env
          for x in example_inputs
          if isinstance(x, torch.SymInt)
      )
      guards_before = set(shape_env.guards)
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python backend error.
          NotImplementedError,
          r"Zero-element dynamic input tensor.*dynamic=False",
      ):
        dynamic_compiler.DynamicCompiler()(graph_module, list(example_inputs))
      seen["guards_before"] = guards_before
      seen["guards_after"] = set(shape_env.guards)
      return graph_module

    @torch.compile(backend=dynamo_common.aot_autograd(fw_compiler=fw_compiler))
    def fn(x):
      return x * 2 + 1

    x = torch.zeros((0, 6), dtype=torch.int64)
    # Leave upper bound unset so SymBoundsManager.add_bound_checks would add
    # a guard onto shape_env.guards if reached before validation.
    torch._dynamo.mark_dynamic(x, 1)
    fn(x)

    self.assertEqual(seen["guards_after"], seen["guards_before"])

  def test_validate_dynamic_example_inputs(self):
    seen: dict[str, bool] = {}

    def fw_compiler(graph_module, example_inputs):
      traced = list(example_inputs)
      sym = next(x for x in traced if isinstance(x, torch.SymInt))
      dyn_nonzero = next(x for x in traced if isinstance(x, torch.Tensor))
      static_zero = torch.zeros((0, 4), dtype=torch.float32)

      # Static zero-element tensors, scalars, None, and non-zero dynamic tensors
      # pass validation without raising.
      dynamic_executable.validate_dynamic_example_inputs(
          [None, sym, static_zero, 2.5, dyn_nonzero]
      )

      fake_mode = torch._guards.detect_fake_mode(traced)
      with fake_mode:
        dyn_zero = torch.empty((0, sym), dtype=torch.float32)
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python backend error.
          NotImplementedError,
          r"Zero-element dynamic input tensor at position 2 \(shape \[0, s",
      ):
        dynamic_executable.validate_dynamic_example_inputs(
            [static_zero, dyn_nonzero, dyn_zero]
        )
      seen["ran"] = True
      return graph_module

    @torch.compile(
        backend=dynamo_common.aot_autograd(fw_compiler=fw_compiler),
        dynamic=True,
    )
    def fn(x):
      return x + 1

    fn(torch.ones((4, 8)))
    self.assertTrue(seen["ran"])

  def _make_mixed_executables(self):
    out: dict[str, Any] = {}

    def fw_compiler(graph_module, example_inputs):
      traced = list(example_inputs)
      sym = next(x for x in traced if isinstance(x, torch.SymInt))
      dyn_x = next(x for x in traced if isinstance(x, torch.Tensor))
      shape_env = sym.node.shape_env
      bounds = sym_bounds_manager.SymBoundsManager(
          traced
      ).get_fallback_symbol_bounds()
      mixed_inputs = [None, sym, dyn_x, 0.5, torch.ones(3)]
      bounded_inputs, input_bounds = (
          dynamic_compiler._create_bounded_model_inputs(mixed_inputs, bounds)  # pylint: disable=protected-access
      )
      spec = dynamic_executable.BucketCompilationSpec(
          symbol_bounds=bounds,
          graph_module=graph_module,
          bounded_model_inputs=bounded_inputs,
          model_input_bounds=input_bounds,
      )
      guards_before = len(shape_env.guards)
      for key, use_in_graph in (
          ("in_graph", True),
          ("pad_subgraph", False),
      ):
        exe = dynamic_executable.DynamicTpuCompiledExecutable(
            static_compiler=_FakeStaticCompiler(),
            example_inputs=mixed_inputs,
            bucket_specs=[spec],
            output_sym_shapes=[],
            is_fwd=True,
            view_arg_indices=set(),
            use_pad_real_to_static=use_in_graph,
        )
        exe._backend_device = torch.device("cpu")  # pylint: disable=protected-access
        out[key] = exe
      out["guards_added"] = len(shape_env.guards) - guards_before
      return graph_module

    @torch.compile(
        backend=dynamo_common.aot_autograd(fw_compiler=fw_compiler),
        dynamic=True,
    )
    def fn(x):
      return x + 1

    fn(torch.ones((4, 8)))
    return out["in_graph"], out["pad_subgraph"], out["guards_added"]

  def test_dynamic_executable_input_packing_plan(self):
    exe_in_graph, exe_pad_subgraph, guards_added = (
        self._make_mixed_executables()
    )
    self.assertEqual(guards_added, 0)
    self.assertEqual(exe_in_graph._dynamic_target_indices, {1})  # pylint: disable=protected-access
    self.assertEqual(exe_pad_subgraph._dynamic_target_indices, {1})  # pylint: disable=protected-access
    self.assertEqual(exe_in_graph._static_tensor_map, [(2, 1), (4, 3)])  # pylint: disable=protected-access
    self.assertEmpty(exe_in_graph._dynamic_tensor_map)  # pylint: disable=protected-access
    self.assertEqual(exe_pad_subgraph._static_tensor_map, [(4, 3)])  # pylint: disable=protected-access
    self.assertEqual(exe_pad_subgraph._dynamic_tensor_map, [(0, 1)])  # pylint: disable=protected-access

    meta_dyn = torch.empty((4, 8), device="meta")
    stat_y = torch.ones(3)
    in_graph_inputs = exe_in_graph._get_model_inputs(  # pylint: disable=protected-access
        [None, 4, meta_dyn, 0.5, stat_y]
    )
    self.assertIs(in_graph_inputs[1], meta_dyn)
    self.assertIs(in_graph_inputs[3], stat_y)

    padded_dyn = torch.empty((16, 8), device="meta")
    subgraph_inputs = exe_pad_subgraph._get_model_inputs(  # pylint: disable=protected-access
        [None, 4, meta_dyn, 0.5, stat_y], [padded_dyn]
    )
    self.assertIs(subgraph_inputs[1], padded_dyn)

  @parameterized.named_parameters(
      ("in_graph_pad", True),
      ("pad_subgraph", False),
  )
  def test_dynamic_executable_symint_only_call(
      self, use_pad_real_to_static: bool
  ):
    holder: dict[str, Any] = {}

    def fw_compiler(graph_module, example_inputs):
      traced = list(example_inputs)
      sym = next(x for x in traced if isinstance(x, torch.SymInt))
      bounds = sym_bounds_manager.SymBoundsManager(
          traced
      ).get_fallback_symbol_bounds()
      sym_only_inputs = [sym, torch.ones(3)]
      sym_bounded, sym_input_bounds = (
          dynamic_compiler._create_bounded_model_inputs(sym_only_inputs, bounds)  # pylint: disable=protected-access
      )
      sym_spec = dynamic_executable.BucketCompilationSpec(
          symbol_bounds=bounds,
          graph_module=graph_module,
          bounded_model_inputs=sym_bounded,
          model_input_bounds=sym_input_bounds,
      )
      sym_exe = dynamic_executable.DynamicTpuCompiledExecutable(
          static_compiler=_FakeStaticCompiler(),
          example_inputs=sym_only_inputs,
          bucket_specs=[sym_spec],
          output_sym_shapes=[],
          is_fwd=True,
          view_arg_indices=set(),
          use_pad_real_to_static=use_pad_real_to_static,
      )
      sym_exe._backend_device = torch.device("cpu")  # pylint: disable=protected-access
      holder["sym_exe"] = sym_exe
      return graph_module

    @torch.compile(
        backend=dynamo_common.aot_autograd(fw_compiler=fw_compiler),
        dynamic=True,
    )
    def fn(x):
      return x + 1

    fn(torch.ones((4, 8)))
    (got_out,) = holder["sym_exe"](5, torch.ones(3))
    utils.assert_close(got_out, torch.full((3,), 6.0))

  def test_dynamic_executable_runtime_validation_errors(self):
    exe_in_graph, _, _ = self._make_mixed_executables()
    stat_y = torch.ones(3)
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Internal runtime check.
        ValueError,
        "CPU tensors are not supported in dynamic shapes compilation",
    ):
      exe_in_graph(None, 4, torch.ones((4, 8), device="cpu"), 0.5, stat_y)

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Internal runtime check.
        NotImplementedError,
        r"Zero-element dynamic input tensor at position 2 \(shape \[0, 8\]\)",
    ):
      exe_in_graph(None, 4, torch.empty((0, 8), device="meta"), 0.5, stat_y)

  @parameterized.named_parameters(
      ("in_tree_google3", None, True),
      ("oss_0_0_50", "0.0.50", False),
      ("oss_0_0_53_1", "0.0.53.1", False),
      ("oss_0_0_54", "0.0.54", True),
      ("oss_0_0_55", "0.0.55", True),
  )
  def test_supports_wide_pad_real_to_static_by_libtpu_version(
      self,
      version: str | None,
      expected: bool,
  ):
    fake_libtpu = (
        None if version is None else types.SimpleNamespace(__version__=version)
    )
    with mock.patch.dict(sys.modules, {"libtpu": fake_libtpu}):
      self.assertEqual(
          dynamic_compiler.supports_wide_pad_real_to_static(), expected
      )

  def test_can_use_pad_real_to_static_across_dtypes_and_versions(self):
    # pylint: disable=protected-access
    seen: dict[str, bool] = {}
    wide_dtypes = (
        torch.int64,
        torch.float64,
        torch.complex64,
        torch.complex128,
    )
    narrow_dtypes = (torch.bfloat16, torch.float32, torch.int32, torch.bool)

    def fw_compiler(graph_module, example_inputs):
      traced = list(example_inputs)
      sym = next(x for x in traced if isinstance(x, torch.SymInt))
      fake_mode = torch._guards.detect_fake_mode(traced)
      with fake_mode:
        dyn_by_dtype = {
            dtype: torch.empty((sym, 4), dtype=dtype)
            for dtype in (*wide_dtypes, *narrow_dtypes)
        }
        static_i64 = torch.empty((2, 4), dtype=torch.int64)

      for version, wide_supported in (
          (None, True),
          ("0.0.53.1", False),
          ("0.0.54", True),
      ):
        fake_libtpu = (
            None
            if version is None
            else types.SimpleNamespace(__version__=version)
        )
        with mock.patch.dict(sys.modules, {"libtpu": fake_libtpu}):
          for dtype in wide_dtypes:
            self.assertEqual(
                dynamic_compiler._can_use_pad_real_to_static(
                    [dyn_by_dtype[dtype]]
                ),
                wide_supported,
            )
          for dtype in narrow_dtypes:
            self.assertTrue(
                dynamic_compiler._can_use_pad_real_to_static(
                    [dyn_by_dtype[dtype]]
                )
            )
          self.assertTrue(
              dynamic_compiler._can_use_pad_real_to_static(
                  [static_i64, sym, 1.0]
              )
          )
      seen["ran"] = True
      return graph_module

    @torch.compile(
        backend=dynamo_common.aot_autograd(fw_compiler=fw_compiler),
        dynamic=True,
    )
    def fn(x):
      return x + 1

    fn(torch.ones((4, 8)))
    self.assertTrue(seen["ran"])

  def _make_gm_with_output(self, out_val: Any) -> torch.fx.GraphModule:
    graph = torch.fx.Graph()
    out_node = graph.placeholder("out")
    out_node.meta["val"] = out_val
    graph.output((out_node,))
    return torch.fx.GraphModule(torch.nn.Module(), graph)

  @parameterized.named_parameters(
      ("2d_aligned_below_2gib", 524280, lambda s: (s, 1024)),
      ("1d_below_2gib", 524287 * 1024, lambda s: (s,)),
      ("3d_below_2gib", 262136, lambda s: (2, s, 1024)),
      ("compact_2nd_minor_1_512mib", 1048576, lambda s: (s, 1, 128)),
      ("compact_2nd_minor_2_1gib", 1048576, lambda s: (s, 2, 128)),
      ("tall_narrow_128mib", 4194304, lambda s: (s, 8)),
      ("2d_transpose_avoids_2gib", 524288, lambda s: (s, 897)),
      ("zero_dim_dynamic_tensor", 524288, lambda s: (s, 0)),
  )
  def test_validate_wide_dynamic_plane_bounds_allows_under_2gib(
      self,
      max_bound: int,
      shape_fn: Callable[[torch.SymInt], tuple[int | torch.SymInt, ...]],
  ):
    # pylint: disable=protected-access
    seen: dict[str, bool] = {}
    wide_dtypes = (
        torch.int64,
        torch.float64,
        torch.complex64,
        torch.complex128,
    )
    narrow_dtypes = (torch.bfloat16, torch.float32, torch.int32)

    def fw_compiler(graph_module, example_inputs):
      traced = list(example_inputs)
      sym = next(x for x in traced if isinstance(x, torch.SymInt))
      fake_mode = torch._guards.detect_fake_mode(traced)
      bounds = sym_bounds_manager.SymBoundsManager(
          traced
      ).get_fallback_symbol_bounds()
      with fake_mode:
        dyn_by_dtype = {
            dtype: torch.empty(shape_fn(sym), dtype=dtype)
            for dtype in (*wide_dtypes, *narrow_dtypes)
        }
        static_small = torch.empty((2, 4), dtype=torch.float32)

      small_out_gm = self._make_gm_with_output(static_small)
      guards_before = set(sym.node.shape_env.guards)
      for dtype in wide_dtypes:
        wide_out_gm = self._make_gm_with_output(dyn_by_dtype[dtype])
        dynamic_compiler._validate_wide_dynamic_plane_bounds(
            [dyn_by_dtype[dtype]], small_out_gm, bounds
        )
        dynamic_compiler._validate_wide_dynamic_plane_bounds(
            [dyn_by_dtype[torch.float32]], wide_out_gm, bounds
        )
      for dtype in narrow_dtypes:
        narrow_gm = self._make_gm_with_output(dyn_by_dtype[dtype])
        dynamic_compiler._validate_wide_dynamic_plane_bounds(
            [dyn_by_dtype[dtype]], narrow_gm, bounds
        )
      seen["guards_unchanged"] = set(sym.node.shape_env.guards) == guards_before
      return graph_module

    @torch.compile(backend=dynamo_common.aot_autograd(fw_compiler=fw_compiler))
    def fn(x):
      return x + 1

    x = torch.ones(4)
    torch._dynamo.mark_dynamic(x, 0, min=2, max=max_bound)
    fn(x)
    self.assertTrue(seen["guards_unchanged"])

  @parameterized.named_parameters(
      ("2d_exact_2gib", 524288, lambda s: (s, 1024)),
      ("2d_minor_tile_pads_to_2gib", 524288, lambda s: (s, 1017)),
      ("2d_second_minor_tile_pads_to_2gib", 524287, lambda s: (s, 1024)),
      ("1d_chunk_pads_to_2gib", 536870000, lambda s: (s,)),
      ("compact_2nd_minor_4_2gib", 1048576, lambda s: (s, 4, 128)),
      ("3d_second_minor_tile_pads_to_2gib", 58255, lambda s: (9, s, 1024)),
  )
  def test_validate_wide_dynamic_plane_bounds_rejects_at_or_over_2gib(
      self,
      max_bound: int,
      shape_fn: Callable[[torch.SymInt], tuple[int | torch.SymInt, ...]],
  ):
    # pylint: disable=protected-access
    seen: dict[str, bool] = {}
    wide_dtypes = (
        torch.int64,
        torch.float64,
        torch.complex64,
        torch.complex128,
    )
    narrow_dtypes = (torch.bfloat16, torch.float32, torch.int32)

    def fw_compiler(graph_module, example_inputs):
      traced = list(example_inputs)
      sym = next(x for x in traced if isinstance(x, torch.SymInt))
      fake_mode = torch._guards.detect_fake_mode(traced)
      bounds = sym_bounds_manager.SymBoundsManager(
          traced
      ).get_fallback_symbol_bounds()
      with fake_mode:
        dyn_by_dtype = {
            dtype: torch.empty(shape_fn(sym), dtype=dtype)
            for dtype in (*wide_dtypes, *narrow_dtypes)
        }
        static_small = torch.empty((2, 4), dtype=torch.float32)

      small_out_gm = self._make_gm_with_output(static_small)
      guards_before = set(sym.node.shape_env.guards)
      for dtype in wide_dtypes:
        wide_out_gm = self._make_gm_with_output(dyn_by_dtype[dtype])
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python backend error.
            NotImplementedError,
            r"Dynamic input tensor.*2 GiB.*dynamic=False",
        ):
          dynamic_compiler._validate_wide_dynamic_plane_bounds(
              [dyn_by_dtype[dtype]], small_out_gm, bounds
          )
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python backend error.
            NotImplementedError,
            r"Dynamic output tensor.*2 GiB.*dynamic=False",
        ):
          dynamic_compiler._validate_wide_dynamic_plane_bounds(
              [dyn_by_dtype[torch.float32]], wide_out_gm, bounds
          )
      for dtype in narrow_dtypes:
        narrow_gm = self._make_gm_with_output(dyn_by_dtype[dtype])
        dynamic_compiler._validate_wide_dynamic_plane_bounds(
            [dyn_by_dtype[dtype]], narrow_gm, bounds
        )
      seen["guards_unchanged"] = set(sym.node.shape_env.guards) == guards_before
      return graph_module

    @torch.compile(backend=dynamo_common.aot_autograd(fw_compiler=fw_compiler))
    def fn(x):
      return x + 1

    x = torch.ones(4)
    torch._dynamo.mark_dynamic(x, 0, min=2, max=max_bound)
    fn(x)
    self.assertTrue(seen["guards_unchanged"])

  def test_validate_wide_dynamic_plane_bounds_respects_device_and_pjrt_layouts(
      self,
  ):
    # pylint: disable=protected-access
    seen: dict[str, bool] = {}

    def fw_compiler(graph_module, example_inputs):
      traced = list(example_inputs)
      sym = next(x for x in traced if isinstance(x, torch.SymInt))
      fake_mode = torch._guards.detect_fake_mode(traced)
      bounds = sym_bounds_manager.SymBoundsManager(
          traced
      ).get_fallback_symbol_bounds()
      with fake_mode:
        tall_narrow = torch.empty((sym * 8, 8), dtype=torch.int64)
        padded_minor = torch.empty((sym, 897), dtype=torch.int64)
        compact_3 = torch.empty((sym * 2, 3, 128), dtype=torch.int64)
        one_d = torch.empty((sym * 1024,), dtype=torch.int64)
        static_small = torch.empty((2, 4), dtype=torch.float32)

      small_out_gm = self._make_gm_with_output(static_small)
      guards_before = set(sym.node.shape_env.guards)

      # Explicit _tpu_device_layout overrides default layout choice.
      tall_narrow._tpu_device_layout = [0, 1]
      dynamic_compiler._validate_wide_dynamic_plane_bounds(
          [tall_narrow], small_out_gm, bounds
      )
      tall_narrow._tpu_device_layout = [1, 0]
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python backend error.
          NotImplementedError,
          r"Dynamic input tensor.*\[4194304, 8\].*2147483648 bytes",
      ):
        dynamic_compiler._validate_wide_dynamic_plane_bounds(
            [tall_narrow], small_out_gm, bounds
        )

      padded_minor._tpu_device_layout = [0, 1]
      dynamic_compiler._validate_wide_dynamic_plane_bounds(
          [padded_minor], small_out_gm, bounds
      )
      padded_minor._tpu_device_layout = [1, 0]
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python backend error.
          NotImplementedError,
          r"Dynamic input tensor.*\[524288, 897\].*2147483648 bytes",
      ):
        dynamic_compiler._validate_wide_dynamic_plane_bounds(
            [padded_minor], small_out_gm, bounds
        )

      # Compact 2nd-minor padding rounds 3 -> 4 sublanes under [2, 1, 0].
      compact_3._tpu_device_layout = [2, 1, 0]
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python backend error.
          NotImplementedError,
          r"Dynamic input tensor.*\[1048576, 3, 128\].*2147483648 bytes",
      ):
        dynamic_compiler._validate_wide_dynamic_plane_bounds(
            [compact_3], small_out_gm, bounds
        )

      one_d._tpu_device_layout = [0]
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python backend error.
          NotImplementedError,
          r"Dynamic input tensor.*\[536870912\].*2147483648 bytes",
      ):
        dynamic_compiler._validate_wide_dynamic_plane_bounds(
            [one_d], small_out_gm, bounds
        )

      # PJRT get_default_layout PyLayout tuples (with tiles) take precedence
      # over the CPU fallback when _tpu_device_layout is absent.
      tall_narrow._tpu_device_layout = None
      padded_minor._tpu_device_layout = None
      compact_3._tpu_device_layout = None
      one_d._tpu_device_layout = None
      with mock.patch.object(
          dynamic_compiler.tpu_torch_compile,
          "get_default_layout",
          return_value=([0, 1], [[8, 128]], 0),
      ):
        dynamic_compiler._validate_wide_dynamic_plane_bounds(
            [tall_narrow], small_out_gm, bounds
        )
      with mock.patch.object(
          dynamic_compiler.tpu_torch_compile,
          "get_default_layout",
          return_value=([1, 0], [[-1, 128]], 0),
      ):
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python backend error.
            NotImplementedError,
            r"Dynamic input tensor.*\[524288, 897\].*2147483648 bytes",
        ):
          dynamic_compiler._validate_wide_dynamic_plane_bounds(
              [padded_minor], small_out_gm, bounds
          )
      with mock.patch.object(
          dynamic_compiler.tpu_torch_compile,
          "get_default_layout",
          return_value=([0], [[1024]], 0),
      ):
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python backend error.
            NotImplementedError,
            r"Dynamic input tensor.*\[536870912\].*2147483648 bytes",
        ):
          dynamic_compiler._validate_wide_dynamic_plane_bounds(
              [one_d], small_out_gm, bounds
          )

      seen["guards_unchanged"] = set(sym.node.shape_env.guards) == guards_before
      return graph_module

    @torch.compile(backend=dynamo_common.aot_autograd(fw_compiler=fw_compiler))
    def fn(x):
      return x + 1

    x = torch.ones(4)
    torch._dynamo.mark_dynamic(x, 0, min=2, max=524288)
    fn(x)
    self.assertTrue(seen["guards_unchanged"])

  def test_wide_dynamic_plane_fence_in_dynamic_compiler_is_guard_free(self):
    # pylint: disable=protected-access
    seen: dict[str, Any] = {}

    def clone_gm(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
      cloned = torch.fx.GraphModule(gm, copy.deepcopy(gm.graph))
      cloned.meta = copy.copy(gm.meta)
      return cloned

    def fw_input_check(graph_module, example_inputs):
      traced = list(example_inputs)
      sym = next(x for x in traced if isinstance(x, torch.SymInt))
      fake_mode = torch._guards.detect_fake_mode(traced)
      bucketed = sym_bounds_manager.SymBoundsManager(
          traced
      ).get_bucketed_symbol_bounds([], num_buckets=2, bucket_step=128)
      merged = dynamic_compiler.SymbolBounds.merge_bounds(bucketed)
      with fake_mode:
        huge_static_i64 = torch.empty((524288, 1024), dtype=torch.int64)
        small_dyn_i64 = torch.empty((sym, 8), dtype=torch.int64)

      guards_before = set(sym.node.shape_env.guards)
      # Static huge wide tensors and bucket-0 (< 2 GiB) bounds pass validation.
      dynamic_compiler._validate_wide_dynamic_plane_bounds(
          [huge_static_i64, small_dyn_i64], graph_module, merged
      )
      dynamic_compiler._validate_wide_dynamic_plane_bounds(
          traced, graph_module, bucketed[0]
      )
      # DynamicCompiler checks merged_symbol_bounds BEFORE add_bound_checks.
      dc = dynamic_compiler.DynamicCompiler(num_buckets=2)
      dc.static_compiler = _FakeStaticCompiler()
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python backend error.
          NotImplementedError,
          r"Dynamic input tensor with dtype torch\.int64.*\[524288, 1024\]"
          r".*2147483648 bytes",
      ):
        dc(clone_gm(graph_module), list(traced))
      seen["input_guards_unchanged"] = (
          set(sym.node.shape_env.guards) == guards_before
      )
      return graph_module

    def fw_output_check(graph_module, example_inputs):
      traced = list(example_inputs)
      sym = next(x for x in traced if isinstance(x, torch.SymInt))
      guards_before = set(sym.node.shape_env.guards)
      dc = dynamic_compiler.DynamicCompiler(num_buckets=2)
      dc.static_compiler = _FakeStaticCompiler()
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python backend error.
          NotImplementedError,
          r"Dynamic output tensor with dtype torch\.int64.*\[524288, 1024\]"
          r".*2147483648 bytes",
      ):
        dc(clone_gm(graph_module), list(traced))
      seen["output_guards_unchanged"] = (
          set(sym.node.shape_env.guards) == guards_before
      )
      return graph_module

    @torch.compile(
        backend=dynamo_common.aot_autograd(fw_compiler=fw_input_check)
    )
    def fn_wide_in(x):
      return x[:2] + 1

    @torch.compile(
        backend=dynamo_common.aot_autograd(fw_compiler=fw_output_check)
    )
    def fn_wide_out(x):
      return x.to(torch.int64) + 1

    x_i64 = torch.zeros((4, 1024), dtype=torch.int64)
    torch._dynamo.mark_dynamic(x_i64, 0, min=2, max=524288)
    fn_wide_in(x_i64)

    x_f32 = torch.zeros((4, 1024), dtype=torch.float32)
    torch._dynamo.mark_dynamic(x_f32, 0, min=2, max=524288)
    fn_wide_out(x_f32)

    self.assertTrue(seen["input_guards_unchanged"])
    self.assertTrue(seen["output_guards_unchanged"])


if __name__ == "__main__":
  absltest.main()
