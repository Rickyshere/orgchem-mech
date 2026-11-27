"""Lewis-Labeled Graph (LSG) and Dugundji-Ugi Bond-Electron (BE) matrix model."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from rdkit import Chem

from .rdkit_utils import (
    default_valence_electrons,
    make_kekule_working_copy,
    parse_mapped_mol,
    sanitize_reconstructed_mol,
)
from .synkit_adapter import estimate_available_lone_pairs, is_singlet_sextet_diradical


@dataclass
class LewisAtom:
    """Explicit electron-resource state on a single atom node."""

    map_num: int
    atomic_num: int
    symbol: str
    isotope: int
    formal_charge: int
    radical_electrons: int
    implicit_hs: int
    is_aromatic: bool
    total_lp: int
    available_lp: int

    def clone(self) -> "LewisAtom":
        return LewisAtom(
            map_num=self.map_num,
            atomic_num=self.atomic_num,
            symbol=self.symbol,
            isotope=self.isotope,
            formal_charge=self.formal_charge,
            radical_electrons=self.radical_electrons,
            implicit_hs=self.implicit_hs,
            is_aromatic=self.is_aromatic,
            total_lp=self.total_lp,
            available_lp=self.available_lp,
        )


def canonical_edge(u: int, v: int) -> tuple[int, int]:
    """Canonical undirected edge key."""
    return (u, v) if u < v else (v, u)


@dataclass
class LewisGraph:
    """Resource-explicit molecular graph backed by integer Kekule bond orders."""

    atoms: dict[int, LewisAtom] = field(default_factory=dict)
    bonds: dict[tuple[int, int], int] = field(default_factory=dict)
    unmapped_maps: list[int] = field(default_factory=list)
    duplicate_maps: list[int] = field(default_factory=list)
    non_integer_bond_edges: list[tuple[int, int]] = field(default_factory=list)
    non_integer_electron_atoms: list[int] = field(default_factory=list)
    invalid_initial_valence_atoms: list[int] = field(default_factory=list)
    kekulize_skipped: bool = False

    def clone(self) -> "LewisGraph":
        return LewisGraph(
            atoms={k: v.clone() for k, v in self.atoms.items()},
            bonds=dict(self.bonds),
            unmapped_maps=list(self.unmapped_maps),
            duplicate_maps=list(self.duplicate_maps),
            non_integer_bond_edges=list(self.non_integer_bond_edges),
            non_integer_electron_atoms=list(self.non_integer_electron_atoms),
            invalid_initial_valence_atoms=list(self.invalid_initial_valence_atoms),
            kekulize_skipped=self.kekulize_skipped,
        )

    def bond_order(self, u: int, v: int) -> int:
        return self.bonds.get(canonical_edge(u, v), 0)

    def explicit_bond_order_sum(self, map_num: int) -> int:
        total = 0
        for (u, v), order in self.bonds.items():
            if u == map_num or v == map_num:
                total += order
        return total

    def total_bond_order_sum(self, map_num: int) -> int:
        return self.explicit_bond_order_sum(map_num) + self.atoms[map_num].implicit_hs

    def valence_shell_electrons(self, map_num: int) -> int:
        atom = self.atoms[map_num]
        return (
            2 * self.total_bond_order_sum(map_num)
            + 2 * atom.total_lp
            + atom.radical_electrons
        )

    def total_charge(self) -> int:
        return sum(a.formal_charge for a in self.atoms.values())

    def total_radical_electrons(self) -> int:
        return sum(a.radical_electrons for a in self.atoms.values())

    def heavy_atom_counts(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for a in self.atoms.values():
            if a.atomic_num != 1:
                counts[a.atomic_num] = counts.get(a.atomic_num, 0) + 1
        return counts

    def total_hydrogen_count(self) -> int:
        explicit_h = sum(1 for a in self.atoms.values() if a.atomic_num == 1)
        implicit_h = sum(a.implicit_hs for a in self.atoms.values())
        return explicit_h + implicit_h

    def be_matrix(self) -> tuple[list[int], np.ndarray]:
        """Return ``(sorted_map_nums, N x N Dugundji-Ugi BE matrix)``.

        Note: To account for implicit hydrogens consistently when comparing
        states, off-diagonal entries record explicit covalent bond orders
        between mapped atoms, while diagonal entries equal
        ``2 * total_lp + radical_electrons`` (or include implicit C-H bonds as
        part of conserved valence if implicit H counts are unchanged).
        Specifically, ``diag(i) = 2 * total_lp_i + radical_i + 2 * implicit_hs_i``
        Wait: since an implicit H has 1 bond (2 shared electrons, 1 from heavy
        atom + 1 from implicit H), keeping implicit H invariant across a step
        means both ``2 * total_lp + rad`` and ``2 * total_lp + rad + 2 * impl_h``
        preserve ``sum(E - B) == 0``; using ``2 * total_lp + radical_electrons``
        tracks the pure mapped heavy/explicit-H BE matrix.
        """
        keys = sorted(self.atoms.keys())
        idx_of = {k: i for i, k in enumerate(keys)}
        n = len(keys)
        mat = np.zeros((n, n), dtype=int)
        for i, m in enumerate(keys):
            atom = self.atoms[m]
            mat[i, i] = 2 * atom.total_lp + atom.radical_electrons
        for (u, v), order in self.bonds.items():
            iu, iv = idx_of[u], idx_of[v]
            mat[iu, iv] = order
            mat[iv, iu] = order
        return keys, mat

    def to_rdkit_mol(self) -> tuple[Chem.Mol, bool]:
        """Reconstruct a sanitized RDKit molecule from this LewisGraph."""
        rw = Chem.RWMol()
        idx_of: dict[int, int] = {}
        for m in sorted(self.atoms.keys()):
            la = self.atoms[m]
            atom = Chem.Atom(la.atomic_num)
            if m > 0:
                atom.SetAtomMapNum(m)
            if la.isotope > 0:
                atom.SetIsotope(la.isotope)
            atom.SetFormalCharge(la.formal_charge)
            atom.SetNumRadicalElectrons(la.radical_electrons)
            if la.atomic_num != 1:
                atom.SetNumExplicitHs(la.implicit_hs)
                atom.SetNoImplicit(True)
            else:
                atom.SetNoImplicit(True)
            idx_of[m] = rw.AddAtom(atom)

        bond_type_map = {
            1: Chem.BondType.SINGLE,
            2: Chem.BondType.DOUBLE,
            3: Chem.BondType.TRIPLE,
        }
        for (u, v), order in sorted(self.bonds.items()):
            if order <= 0:
                continue
            bt = bond_type_map.get(order)
            if bt is None:
                raise ValueError(f"Unsupported integer bond order {order} on ({u}, {v}).")
            rw.AddBond(idx_of[u], idx_of[v], bt)

        return sanitize_reconstructed_mol(rw)

    @classmethod
    def from_smiles(cls, smiles: str) -> tuple["LewisGraph", Chem.Mol, bool]:
        """Parse mapped SMILES into a LewisGraph plus original RDKit Mol."""
        mol, kek_skipped = parse_mapped_mol(smiles)
        kek_mol, kek_ok = make_kekule_working_copy(mol)
        if not kek_ok:
            kek_skipped = True

        graph = cls(kekulize_skipped=kek_skipped)
        seen_positive: set[int] = set()
        idx_to_key: dict[int, int] = {}
        next_temp_key = -1

        for idx, atom in enumerate(mol.GetAtoms()):
            raw_map = int(atom.GetAtomMapNum())
            if raw_map > 0:
                if raw_map in seen_positive:
                    graph.duplicate_maps.append(raw_map)
                    key = next_temp_key
                    next_temp_key -= 1
                else:
                    seen_positive.add(raw_map)
                    key = raw_map
            else:
                key = next_temp_key
                next_temp_key -= 1
                graph.unmapped_maps.append(idx)
            idx_to_key[idx] = key

        for bond in kek_mol.GetBonds():
            u = idx_to_key[bond.GetBeginAtomIdx()]
            v = idx_to_key[bond.GetEndAtomIdx()]
            bo_float = float(bond.GetBondTypeAsDouble())
            bo_int = int(round(bo_float))
            if abs(bo_float - bo_int) > 1e-6 or bo_int < 1:
                graph.non_integer_bond_edges.append(canonical_edge(u, v))
                bo_int = max(1, bo_int)
            edge = canonical_edge(u, v)
            graph.bonds[edge] = graph.bonds.get(edge, 0) + bo_int

        for idx, orig_atom in enumerate(mol.GetAtoms()):
            key = idx_to_key[idx]
            z = int(orig_atom.GetAtomicNum())
            q = int(orig_atom.GetFormalCharge())
            rad = 0 if is_singlet_sextet_diradical(orig_atom) else int(orig_atom.GetNumRadicalElectrons())
            impl_h = (
                int(orig_atom.GetTotalNumHs(includeNeighbors=False))
                if z != 1
                else 0
            )
            explicit_bo = graph.explicit_bond_order_sum(key)
            ve = default_valence_electrons(z)
            nonbonding = ve - q - rad - explicit_bo - impl_h

            if nonbonding < 0:
                graph.invalid_initial_valence_atoms.append(key)
                total_lp = 0
            elif nonbonding % 2 != 0:
                graph.non_integer_electron_atoms.append(key)
                total_lp = max(0, nonbonding // 2)
            else:
                total_lp = nonbonding // 2

            avail_lp = estimate_available_lone_pairs(orig_atom)
            # Keep available_lp bounded by our exact Kekule total_lp
            avail_lp = max(0, min(avail_lp, total_lp))

            graph.atoms[key] = LewisAtom(
                map_num=key,
                atomic_num=z,
                symbol=orig_atom.GetSymbol(),
                isotope=int(orig_atom.GetIsotope()),
                formal_charge=q,
                radical_electrons=rad,
                implicit_hs=impl_h,
                is_aromatic=bool(orig_atom.GetIsAromatic()),
                total_lp=total_lp,
                available_lp=avail_lp,
            )

        return graph, mol, kek_skipped
