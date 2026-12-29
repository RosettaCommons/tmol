"""Parse and import Rosetta hydrogen bond parameters into a minimal YAML subset."""

from functools import reduce
import io
import os

import IPython.lib.pretty
import attr
import pandas

table_schema = {
    k: v.split()
    for k, v in {
        "HBondWeightType": "id name comment",
        "HBAccChemType": "id name name_long comment",
        "HBDonChemType": "id name name_lon comment",
        "HBAccHybridization": "acc_chem_type hybridization comment",
        "HBSeqSep": "id name comment",
        "HybridizationType": "id name comment",
        "HBPoly1D": (
            "id name classic_name dimension xmin xmax min_val max_val "
            "root1 root2 degree " + " ".join(f"c_{n}" for n in range(10, -1, -1))
        ),
        "HBEval": (
            "don_chem_type acc_chem_type separation AHdist_short_fade "
            "AHdist_long_fade cosBAH_fade cosBAH2_fade cosAHD_fade chi_fade "
            "AHdist cosBAH_short cosBAH_long cosBAH2_long cosAHD_short "
            "cosAHD_long weight_type comment"
        ),
        "HBFadeIntervals": "id name junction_type min0 fmin fmax max0 comment",
    }.items()
}

RawParams = attr.make_class("RawParams", list(table_schema))

_TERM_NAMES = tuple(
    "AHdist cosBAH_short cosBAH_long cosBAH2_long cosAHD_short cosAHD_long".split()
)
_ACCEPTOR_HYBRIDIZATIONS = (
    ("sp2_acceptors", "SP2_HYBRID"),
    ("sp3_acceptors", "SP3_HYBRID"),
    ("ring_acceptors", "RING_HYBRID"),
)


def _expand_path(path):
    return os.path.abspath(os.path.expanduser(os.path.expandvars(path)))


@attr.s
class RosettaHBParams:
    target_donors = tuple(
        f"hbdon_{s}" for s in "PBA CXA IMD IME IND AMO GDE GDH AHX HXL H2O".split()
    )
    target_acceptors = tuple(
        f"hbacc_{s}" for s in "PBA CXA CXL IMD IME AHX HXL H2O".split()
    )

    path: str = attr.ib(converter=_expand_path)
    tables: RawParams = attr.ib()
    donor_types: pandas.DataFrame = attr.ib()
    acceptor_types: pandas.DataFrame = attr.ib()
    pair_params: pandas.DataFrame = attr.ib()
    polynomial_parameters: pandas.DataFrame = attr.ib()

    @tables.default
    def _load_tables(self):
        return RawParams(
            **{
                t: pandas.read_csv(f"{self.path}/{t}.csv", header=None, names=cols)
                for t, cols in table_schema.items()
            }
        )

    @donor_types.default
    def _load_donor_types(self):
        df = pandas.merge(
            self.tables.HBDonChemType, pandas.DataFrame({"name": self.target_donors})
        ).drop(["id"], axis="columns")
        assert len(df) == len(self.target_donors)
        return df

    @acceptor_types.default
    def _load_acceptor_types(self):
        df = reduce(
            pandas.merge,
            (
                self.tables.HBAccChemType.drop(["id"], axis="columns"),
                pandas.DataFrame({"name": self.target_acceptors}),
                self.tables.HBAccHybridization[
                    ["acc_chem_type", "hybridization"]
                ].rename(columns={"acc_chem_type": "name"}),
            ),
        )
        assert len(df) == len(self.target_acceptors)
        return df

    @pair_params.default
    def _load_pair_params(self):
        drop_cols = [c for c in self.tables.HBEval.columns if c.endswith("fade")] + [
            "weight_type",
            "separation",
            "comment",
        ]
        df = reduce(
            pandas.merge,
            (
                self.tables.HBEval.drop(drop_cols, axis="columns").drop_duplicates(),
                self.donor_types["name"].to_frame("don_chem_type"),
                self.acceptor_types["name"].to_frame("acc_chem_type"),
            ),
        )
        assert len(df.groupby(["don_chem_type", "acc_chem_type"])) == len(
            self.target_acceptors
        ) * len(self.target_donors)
        return df

    @polynomial_parameters.default
    def _load_polynomial_params(self):
        poly_names = set().union(*(self.pair_params[c].values for c in _TERM_NAMES))
        df = pandas.merge(
            self.tables.HBPoly1D.drop(["id", "classic_name"], axis="columns"),
            pandas.DataFrame({"name": list(poly_names)}),
        )
        for c in _TERM_NAMES:
            merged = pandas.merge(self.pair_params[c].to_frame("name"), df)
            assert len(merged) == len(
                self.pair_params[c]
            ), f"Missing poly parameter set: {c}"
        return df

    def to_yaml(self, outfile=None):
        obuf = None if outfile else io.StringIO()
        p = IPython.lib.pretty.PrettyPrinter(
            output=outfile or obuf, max_width=int(1e6), max_seq_length=int(1e6)
        )

        def emit(t):
            p.break_()
            p.text(t)

        emit("chemical_types:")
        with p.group(2):
            acc = self.acceptor_types
            sections = (
                ("donors", self.donor_types),
                *(
                    (label, acc[acc["hybridization"] == hyb])
                    for label, hyb in _ACCEPTOR_HYBRIDIZATIONS
                ),
            )
            for label, df in sections:
                emit(f"{label}:")
                with p.group(2):
                    for _, row in df.iterrows():
                        emit(f"- {row['name']} #{row['comment']}")

        for label, df in (
            ("polynomial_parameters", self.polynomial_parameters),
            ("pair_parameters", self.pair_params),
        ):
            emit(f"{label}:")
            with p.group(2):
                cols = df.columns
                for r in df.to_dict(orient="records"):
                    emit(f"- {{{', '.join(f'{c}: {r[c]}' for c in cols)}}}")

        return obuf.getvalue() if obuf is not None else None
