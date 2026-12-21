#pragma once

#include <tmol/score/elec/potentials/params_types.hh>
#include <tmol/utility/portable/metal_view.hh>
#include <tmol/utility/portable/qualifiers.hh>

namespace tmol {
namespace score {
namespace elec {
namespace potentials {

// Charge layout: per-atom charges with separate inter- and intra-residue
// representative paths. Operand slots follow ElecPreparation.operands in
// tmol_core/scoring/elec.py.
struct AtomPairLayout {
  enum { operands = 7, charged = 1 };

  template <template <typename, int> class View, typename Real>
  struct Tables {
    using Atom = Real;
    using GlobalParams = ElecGlobalParams<Real>;
    enum { ligand_slot = 5 };
    View<Real, 2> charges;
    View<int32_t, 3> paths;
    View<int32_t, 3> intra_paths;
    View<GlobalParams, 1> global_params;

    template <typename F>
    TMOL_HOST_DEVICE_FUNC void visit_views(TMOL_THREAD F& f) {
      f(charges);
      f(paths);
      f(intra_paths);
      f(global_params);
    }

    TMOL_HOST_DEVICE_FUNC int max_atoms() const { return charges.size(1); }

    TMOL_HOST_DEVICE_FUNC TMOL_DEVICE_PTR(Atom)
        atoms(int block, int start) const {
      return &charges[block][start];
    }

    TMOL_HOST_DEVICE_FUNC View<int32_t, 3> intra_path_view() const {
      return intra_paths;
    }

    template <typename Row>
    TMOL_HOST_DEVICE_FUNC decltype(auto) parameter(Row row, int i) const {
      return row[i];
    }

#ifndef __METAL_VERSION__
    template <typename Inputs, typename Size>
    void bind(Inputs in, Size types) {
      charges = in.template v<Real, 2>(0, {types, -1});
      auto const w = charges.size(1);
      paths = in.template v<int32_t, 3>(3, {types, w, w});
      intra_paths = in.template v<int32_t, 3>(4, {types, w, w});
      global_params = in.template v<GlobalParams, 1>(6, {1});
    }
#endif
  };
};

}  // namespace potentials
}  // namespace elec
}  // namespace score
}  // namespace tmol
