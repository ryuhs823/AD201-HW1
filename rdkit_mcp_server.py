"""Local MCP server exposing RDKit molecular property, extended descriptor, and Lipinski/drug-likeness tools."""

import json
from functools import cache
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, QED, rdMolDescriptors

# Support both mcp v2 (MCPServer) and mcp v1 (FastMCP) import paths
try:
    from mcp.server.mcpserver import MCPServer as _MCPApp
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPApp

# Prevent RDKit C++ parse warnings from cluttering terminal / stdio output
RDLogger.DisableLog("rdApp.*")

mcp = _MCPApp("rdkit-chemical-tools")


def _clean_smiles(smiles: str) -> str:
    """Strip surrounding quotes and sentence-ending punctuation without altering valid SMILES."""
    s = smiles.strip(" \t\r\n?!,;:\"'`")
    # A valid SMILES cannot end with a trailing period (fragment dots require atoms on both sides)
    s = s.rstrip(".")
    return s.strip(" \t\r\n?!,;:\"'`")


@cache
def _parse_mol(smiles: str):
    cleaned = _clean_smiles(smiles)
    if not cleaned:
        return None, cleaned
    mol = Chem.MolFromSmiles(cleaned)
    return mol, cleaned


@cache
def _invalid_response(smiles: str) -> str:
    return json.dumps({
        "valid": False,
        "smiles": smiles,
        "error": "Invalid SMILES string.",
    })


@mcp.tool()
def get_molecular_weight(smiles: str) -> str:
    """Compute the average molecular weight (g/mol) of a molecule from its SMILES string."""
    mol, cleaned = _parse_mol(smiles)
    if mol is None:
        return _invalid_response(cleaned or smiles)
    return json.dumps({
        "valid": True,
        "smiles": cleaned,
        "property": "molecular_weight",
        "label": "Molecular Weight",
        "value": round(float(Descriptors.MolWt(mol)), 3),
        "unit": "g/mol",
    })


@mcp.tool()
def get_logp(smiles: str) -> str:
    """Compute Wildman-Crippen lipophilicity/hydrophobicity (logP) from a SMILES string."""
    mol, cleaned = _parse_mol(smiles)
    if mol is None:
        return _invalid_response(cleaned or smiles)
    return json.dumps({
        "valid": True,
        "smiles": cleaned,
        "property": "logp",
        "label": "Lipophilicity (logP)",
        "value": round(float(Crippen.MolLogP(mol)), 3),
        "unit": "",
    })


@mcp.tool()
def get_tpsa(smiles: str) -> str:
    """Compute topological polar surface area (TPSA, in Å²) from a SMILES string."""
    mol, cleaned = _parse_mol(smiles)
    if mol is None:
        return _invalid_response(cleaned or smiles)
    return json.dumps({
        "valid": True,
        "smiles": cleaned,
        "property": "tpsa",
        "label": "Topological Polar Surface Area (TPSA)",
        "value": round(float(rdMolDescriptors.CalcTPSA(mol)), 3),
        "unit": "Å²",
    })


@mcp.tool()
def get_hbd(smiles: str) -> str:
    """Compute the number of hydrogen bond donors from a SMILES string."""
    mol, cleaned = _parse_mol(smiles)
    if mol is None:
        return _invalid_response(cleaned or smiles)
    return json.dumps({
        "valid": True,
        "smiles": cleaned,
        "property": "hbd",
        "label": "Hydrogen Bond Donors",
        "value": int(Lipinski.NumHDonors(mol)),
        "unit": "",
    })


@mcp.tool()
def get_hba(smiles: str) -> str:
    """Compute the number of hydrogen bond acceptors from a SMILES string."""
    mol, cleaned = _parse_mol(smiles)
    if mol is None:
        return _invalid_response(cleaned or smiles)
    return json.dumps({
        "valid": True,
        "smiles": cleaned,
        "property": "hba",
        "label": "Hydrogen Bond Acceptors",
        "value": int(Lipinski.NumHAcceptors(mol)),
        "unit": "",
    })


@mcp.tool()
def get_rotatable_bonds(smiles: str) -> str:
    """Compute the number of rotatable bonds from a SMILES string."""
    mol, cleaned = _parse_mol(smiles)
    if mol is None:
        return _invalid_response(cleaned or smiles)
    return json.dumps({
        "valid": True,
        "smiles": cleaned,
        "property": "rotatable_bonds",
        "label": "Rotatable Bonds",
        "value": int(Lipinski.NumRotatableBonds(mol)),
        "unit": "",
    })


@mcp.tool()
def get_num_rings(smiles: str) -> str:
    """Compute the total number of rings from a SMILES string."""
    mol, cleaned = _parse_mol(smiles)
    if mol is None:
        return _invalid_response(cleaned or smiles)
    return json.dumps({
        "valid": True,
        "smiles": cleaned,
        "property": "num_rings",
        "label": "Number of Rings",
        "value": int(rdMolDescriptors.CalcNumRings(mol)),
        "unit": "",
    })


@mcp.tool()
def get_num_aromatic_rings(smiles: str) -> str:
    """Compute the number of aromatic rings from a SMILES string."""
    mol, cleaned = _parse_mol(smiles)
    if mol is None:
        return _invalid_response(cleaned or smiles)
    return json.dumps({
        "valid": True,
        "smiles": cleaned,
        "property": "num_aromatic_rings",
        "label": "Number of Aromatic Rings",
        "value": int(rdMolDescriptors.CalcNumAromaticRings(mol)),
        "unit": "",
    })


@mcp.tool()
def get_heavy_atom_count(smiles: str) -> str:
    """Compute the number of heavy (non-hydrogen) atoms from a SMILES string."""
    mol, cleaned = _parse_mol(smiles)
    if mol is None:
        return _invalid_response(cleaned or smiles)
    return json.dumps({
        "valid": True,
        "smiles": cleaned,
        "property": "heavy_atom_count",
        "label": "Heavy Atom Count",
        "value": int(Lipinski.HeavyAtomCount(mol)),
        "unit": "",
    })


@mcp.tool()
def get_fsp3(smiles: str) -> str:
    """Compute the fraction of sp3 hybridized carbons (Fsp3) from a SMILES string."""
    mol, cleaned = _parse_mol(smiles)
    if mol is None:
        return _invalid_response(cleaned or smiles)
    return json.dumps({
        "valid": True,
        "smiles": cleaned,
        "property": "fsp3",
        "label": "Fraction of sp3 Carbons (Fsp3)",
        "value": round(float(rdMolDescriptors.CalcFractionCSP3(mol)), 3),
        "unit": "",
    })


@mcp.tool()
def assess_lipinski_ro5(smiles: str) -> str:
    """Evaluate Lipinski's Rule of 5, Veber's oral bioavailability rules, and QED score."""
    mol, cleaned = _parse_mol(smiles)
    if mol is None:
        return _invalid_response(cleaned or smiles)

    mw = round(float(Descriptors.MolWt(mol)), 3)
    logp = round(float(Crippen.MolLogP(mol)), 3)
    hbd = int(Lipinski.NumHDonors(mol))
    hba = int(Lipinski.NumHAcceptors(mol))
    tpsa = round(float(rdMolDescriptors.CalcTPSA(mol)), 3)
    rot_bonds = int(Lipinski.NumRotatableBonds(mol))
    qed_score = round(float(QED.qed(mol)), 3)

    lipinski_violations = []
    if mw > 500:
        lipinski_violations.append(f"MW ({mw} > 500 g/mol)")
    if logp > 5:
        lipinski_violations.append(f"logP ({logp} > 5)")
    if hbd > 5:
        lipinski_violations.append(f"HBD ({hbd} > 5)")
    if hba > 10:
        lipinski_violations.append(f"HBA ({hba} > 10)")

    veber_violations = []
    if tpsa > 140:
        veber_violations.append(f"TPSA ({tpsa} > 140 Å²)")
    if rot_bonds > 10:
        veber_violations.append(f"Rotatable bonds ({rot_bonds} > 10)")

    return json.dumps({
        "valid": True,
        "smiles": cleaned,
        "property": "lipinski_ro5",
        "label": "Lipinski's Rule of 5 / Drug-Likeness Assessment",
        "qed_score": qed_score,
        "lipinski_pass": len(lipinski_violations) <= 1,
        "lipinski_violation_count": len(lipinski_violations),
        "lipinski_violations": lipinski_violations,
        "veber_pass": len(veber_violations) == 0,
        "veber_violations": veber_violations,
        "descriptors": {
            "molecular_weight": mw,
            "logp": logp,
            "hbd": hbd,
            "hba": hba,
            "tpsa": tpsa,
            "rotatable_bonds": rot_bonds,
        },
    })


if __name__ == "__main__":
    mcp.run(transport="stdio")
