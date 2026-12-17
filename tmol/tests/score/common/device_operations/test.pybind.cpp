#include <tmol/utility/tensor/pybind.h>
#include <tmol/tests/score/common/device_operations/test.hh>

namespace tmol {
template <Device D>
void bind_operations(pybind11::module_& m) {
  using namespace pybind11::literals;
  using Ops = tests::score::common::device_operations::DevOpsTests<D>;

  m.def("test_forall", &Ops::test_forall, "src"_a);
  m.def("test_forall_independent", &Ops::test_forall_independent, "src"_a);
  m.def("test_forall_grouped", &Ops::test_forall_grouped, "src"_a);
  m.def(
      "test_foreach_combination_triple",
      &Ops::test_foreach_combination_triple,
      "src"_a);
  m.def("test_foreach_workgroup", &Ops::test_foreach_workgroup, "src"_a);
  m.def(
      "test_foreach_independent_workgroup",
      &Ops::test_foreach_independent_workgroup,
      "src"_a);
  m.def(
      "test_foreach_pose_workgroup",
      &Ops::test_foreach_pose_workgroup,
      "src"_a);
  m.def("test_scan_inclusive", &Ops::test_scan_inclusive, "src"_a);
  m.def("test_scan_exclusive", &Ops::test_scan_exclusive, "src"_a);
  m.def(
      "test_scan_and_return_total_inclusive",
      &Ops::test_scan_and_return_total_inclusive,
      "src"_a);
  m.def(
      "test_scan_and_return_total_exclusive",
      &Ops::test_scan_and_return_total_exclusive,
      "src"_a);
  m.def("test_reduce", &Ops::test_reduce, "src"_a);
  m.def(
      "test_load_balancing_search",
      &Ops::test_load_balancing_search,
      "exc_scan_offsets"_a,
      "n_work_units_total"_a);
  m.def(
      "test_segmented_scan_inclusive",
      &Ops::test_segmented_scan_inclusive,
      "src"_a,
      "seg_starts"_a);
  m.def(
      "test_segmented_scan_exclusive",
      &Ops::test_segmented_scan_exclusive,
      "src"_a,
      "seg_starts"_a);
  m.def(
      "test_rot_neighbor_indices_from_block_spheres",
      &Ops::test_rot_neighbor_indices_from_block_spheres,
      "pose_stack_block_type"_a,
      "block_spheres"_a,
      "n_rots_for_block"_a,
      "rot_offset_for_block"_a,
      "rot_spheres"_a,
      "lockstep_group_for_block"_a,
      "reach"_a);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  bind_operations<Device::CPU>(m);
#ifdef WITH_CUDA
  bind_operations<Device::CUDA>(m);
#endif
}
}  // namespace tmol
