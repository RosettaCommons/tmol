#pragma once

#include <tmol/score/ljlk/potentials/params_types.hh>
#include <tmol/utility/portable/metal_view.hh>
#include <tmol/utility/portable/qualifiers.hh>

namespace tmol {
namespace score {
namespace ljlk {
namespace potentials {

// Atom-type layout: per-atom type indices into a shared type parameter table.
// Operand slots follow LJLKPreparation.operands in tmol_core/scoring/ljlk.py.
struct AtomPairLayout {
  enum { operands = 7, charged = 0 };

  template <template <typename, int> class View, typename Real>
  struct Tables {
    using Atom = int32_t;
    using GlobalParams = LJGlobalParams<Real>;
    enum { ligand_slot = 4 };
    View<int32_t, 2> atom_types;
    View<int32_t, 3> paths;
    View<LJLKTypeParams<Real>, 1> type_params;
    View<GlobalParams, 1> global_params;

    template <typename F>
    TMOL_HOST_DEVICE_FUNC void visit_views(TMOL_THREAD F& f) {
      f(atom_types);
      f(paths);
      f(type_params);
      f(global_params);
    }

    TMOL_HOST_DEVICE_FUNC int max_atoms() const { return atom_types.size(1); }

    TMOL_HOST_DEVICE_FUNC TMOL_DEVICE_PTR(Atom)
        atoms(int block, int start) const {
      return &atom_types[block][start];
    }

    TMOL_HOST_DEVICE_FUNC View<int32_t, 3> intra_path_view() const {
      return paths;
    }

    template <typename Row>
    TMOL_HOST_DEVICE_FUNC decltype(auto) parameter(Row row, int i) const {
      return type_params[row[i * atom_types.stride(1)]];
    }

#ifndef __METAL_VERSION__
    template <typename Inputs, typename Size>
    void bind(Inputs in, Size types) {
      atom_types = in.template v<int32_t, 2>(0, {types, -1});
      auto const w = atom_types.size(1);
      paths = in.template v<int32_t, 3>(3, {types, w, w});
      type_params = in.template v<LJLKTypeParams<Real>, 1>(5, {-1});
      global_params = in.template v<GlobalParams, 1>(6, {1});
    }
#endif
  };
};

}  // namespace potentials
}  // namespace ljlk
}  // namespace score
}  // namespace tmol
