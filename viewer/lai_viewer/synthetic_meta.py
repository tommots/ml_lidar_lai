"""Readable metadata of the synthetic stands: names, species, materials and tree layout.

Pure Python, no I/O. Input: a stand id such as
``stand_4trees_deciduous_dist4m_height15m_dens050_foliage060``. Output:
``parse_stand_name(stand_id)`` -> dict with the stand parameters, the planted trees
(fid, species, stem position) and a readable label; ``short_label`` and
``composition_text`` give compact forms of it.

Checked against the data: it parses all 73 stand ids of the original scans' stands index
``data/v1/voxels_1m/stands_index.csv``; the layout table matches the growpy input CSVs
``<growpy>/data/input/<type>.csv`` and the per-stand CSV copies with 0 mismatches; the species
codes match the LAS ``class_species`` of all 73 stands.

Sources of the tables:
  * species codes (global, identical in every stand): growpy
    ``src/growpy/io/helios_classification.py:30-37`` and Helios
    ``scripts/batch_scan.py:230-241``; LAS ``class_species``
  * material codes: LAS ``class_material`` = first digit of the MTL helios_classification
    (1 leaf / needle, 2 wood = bark + twigs + fruits)
  * species colors: matplotlib tab10 as in the Helios scan reports (``batch_scan.py``),
    so the viewer's legends match those reports
  * tree layout: stem-base positions in the LAS / voxel frame (meters), checked against
    mesh trunk-base vertices and LAS low-stem points
  * composition order: the listing order of the stand compositions in the data-generation
    methods
"""
from __future__ import annotations

import re

# LAS class_species code -> short name used in the viewer (TheGrove preset in brackets)
SPECIES = {
    1: "beech",        # European beech
    2: "oak",          # European oak
    3: "birch",        # Paper birch preset
    4: "maple",        # Sycamore maple
    5: "fir",          # Silver fir (PacificSilverFir twig assets)
    6: "Scots pine",   # Scots pine
}
SPECIES_COLORS = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c", 4: "#d62728", 5: "#9467bd", 6: "#bcbd22"}
MATERIALS = {1: "leaf", 2: "wood"}
MATERIAL_COLORS = {1: "#5fa55a", 2: "#8c6d4f"}

# composition key -> {fid: (species code, stem x, stem y)} in the LAS / voxel frame [m]
TREE_LAYOUT = {
    "2trees_beech":      {1: (1, 2.5, 0.0), 2: (1, -2.5, 0.0)},
    "2trees_maple":      {1: (4, 2.5, 0.0), 2: (4, -2.5, 0.0)},
    "4trees_beechmaple": {1: (1, 0.0, 0.0), 2: (4, 0.0, 5.0), 3: (4, -3.54, -3.54), 4: (4, 3.54, -3.54)},
    "4trees_deciduous":  {1: (1, -2.0, -2.0), 2: (2, 2.0, -2.0), 3: (3, -2.0, 2.0), 4: (4, 2.0, 2.0)},
    "5trees_beechmaple": {1: (4, -5.0, 0.0), 2: (4, 5.0, 0.0), 3: (1, 0.0, 0.0), 4: (4, 0.0, 5.0),
                          5: (4, 0.0, -5.0)},
    "5trees_mixed":      {1: (1, -3.0, 0.0), 2: (3, 3.0, 0.0), 3: (5, 0.0, 0.0), 4: (2, 0.0, 3.0),
                          5: (4, 0.0, -3.0)},
    "6trees_all":        {1: (1, -5.0, 2.5), 2: (6, -5.0, -2.5), 3: (5, 0.0, 2.5), 4: (2, 0.0, -2.5),
                          5: (3, 5.0, 2.5), 6: (4, 5.0, -2.5)},
}
# Species in the listing order of the data-generation methods ("Composition"); also the sort order of compositions
DOC_ORDER = {
    "2trees_beech":      ["beech", "beech"],
    "2trees_maple":      ["maple", "maple"],
    "4trees_beechmaple": ["beech", "maple", "maple", "maple"],
    "4trees_deciduous":  ["beech", "oak", "birch", "maple"],
    "5trees_beechmaple": ["beech", "maple", "maple", "maple", "maple"],
    "5trees_mixed":      ["fir", "beech", "maple", "oak", "birch"],
    "6trees_all":        ["beech", "oak", "birch", "maple", "fir", "Scots pine"],
}
COMPOSITION_RANK = {key: i for i, key in enumerate(DOC_ORDER)}
DEAD_FIDS: dict[str, tuple[int, ...]] = {}  # stand family -> fids of planted trees without points
MESH_SETTINGS = {
    "res32+fine": "res32+fine (light mesh simplification)",
    "res16+coarse": "res16+coarse (stronger mesh simplification, used for the larger trees)",
}

_RX = re.compile(
    r"^stand_(?P<n>\d+)trees_(?P<comp>[a-z]+)_dist(?P<dist>\d+)m_height(?P<h>\d+)m"
    r"_dens(?P<dens>\d{3})(?P<res16>_res16)?_foliage(?P<fol>\d{3})$"
)


def _group(species: list[str]) -> str:
    """['beech', 'maple', 'maple'] -> 'beech, 2 × maple' (runs of equal names are counted)."""
    out, i = [], 0
    while i < len(species):
        j = i
        while j < len(species) and species[j] == species[i]:
            j += 1
        out.append(species[i] if j - i == 1 else f"{j - i} × {species[i]}")
        i = j
    return ", ".join(out)


def _num(x: float) -> str:
    return f"{x:.1f}" if abs(round(x, 1) - x) < 1e-9 else f"{x:.2f}"


def parse_stand_name(stand_id: str) -> dict:
    """Stand parameters, planted trees and a readable label from a stand id (ValueError if unknown)."""
    m = _RX.match(stand_id)
    if not m:
        raise ValueError(f"not a synthetic stand id: {stand_id!r}")
    n = int(m["n"])
    key = f"{n}trees_{m['comp']}"
    if key not in TREE_LAYOUT:
        raise ValueError(f"unknown composition {key!r} in {stand_id!r}")
    dead = DEAD_FIDS.get(stand_id.rsplit("_foliage", 1)[0], ())
    trees = [dict(fid=f, species_code=c, species=SPECIES[c], x=x, y=y, alive=f not in dead)
             for f, (c, x, y) in sorted(TREE_LAYOUT[key].items())]
    if len(trees) != n:
        raise ValueError(f"{stand_id}: layout has {len(trees)} trees, the name says {n}")
    d = dict(
        stand_id=stand_id,
        n_trees=n,                                   # as planted (name / CSV)
        n_trees_present=n - len(dead),               # trees with points and leaf area
        composition_key=key,
        species=DOC_ORDER[key],                      # DOC_ORDER, with repeats
        species_codes_present=sorted({t["species_code"] for t in trees if t["alive"]}),
        trees=trees,
        dead_fids=list(dead),
        spacing_m=int(m["dist"]),
        height_m=int(m["h"]),
        twig_density=int(m["dens"]) / 100.0,
        mesh_setting="res16+coarse" if m["res16"] else "res32+fine",
        foliation_pct=int(m["fol"]),
    )
    d["planted_species_text"] = _group(d["species"])                 # 'beech, 4 × maple'
    grown = [t["species"] for t in sorted(trees, key=lambda t: t["species"] != "beech") if t["alive"]]
    d["grown_species_text"] = _group(grown) if dead else d["planted_species_text"]
    d["composition"] = composition_text(d)
    d["label"] = (f"{d['composition']} · spacing {d['spacing_m']} m · height {d['height_m']} m · "
                  f"twig density {_num(d['twig_density'])} · foliation {d['foliation_pct']} %")
    d["label_long"] = d["label"] + f" · mesh {d['mesh_setting']}"
    d["short_label"] = short_label(d)
    return d


def composition_text(p: dict) -> str:
    """'4 trees (beech, oak, birch, maple)'."""
    head = f"{p['n_trees']} trees ({p['planted_species_text']}"
    if p["dead_fids"]:
        head += f"; only {p['n_trees_present']} grew: {p['grown_species_text']}"
    return head + ")"


def short_label(p: dict) -> str:
    """'4 trees · 15 m · twig 0.5 · foliation 60 %' (twig density keeps the held-out stands unique)."""
    trees = f"{p['n_trees']} trees" + (f" ({p['n_trees_present']} grew)" if p["dead_fids"] else "")
    return (f"{trees} · {p['height_m']} m · twig {_num(p['twig_density'])} · "
            f"foliation {p['foliation_pct']} %")


def trees_text(p: dict) -> str:
    """'tree 1 · beech at (-2.00, -2.00) m; ...' for the alive trees, plus the dead ones if any."""
    def num(v: float) -> str:
        return f"{v:.2f}".replace("-", "\u2212")      # the minus sign, as in the paper
    alive = [f"tree {t['fid']} · {t['species']} at ({num(t['x'])}, {num(t['y'])}) m"
             for t in p["trees"] if t["alive"]]
    text = "; ".join(alive)
    dead = [t for t in p["trees"] if not t["alive"]]
    if dead:
        fids = ", ".join(str(t["fid"]) for t in dead)
        names = _group(sorted({t["species"] for t in dead}))
        text += f"; trees {fids} ({names}) have no points and no leaves"
    return text
