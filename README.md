# RDKit MCP Project - HW2 AD203 Applied Machine Learning

UCSF AICOMPDRUG203

* Arefin Keya
* Hyunsoo Ryu
* Aditi Shankar
* Brandon Walker

## MCP Features
1. Molecular Weight
2. Lipophilicity / Hydrophobicity (logP)
3. Topological polar surface area (TPSA)
4. Number of hydrogen bond donors
5. Number of hydrogen bond acceptors
6. Number of rotatable bonds
7. Number of rings
8. Number of aromatic rings
9. Heavy atom count
10. Fraction of sp3 carbons (Fsp3)
11. Lipinski's rule of 5

The additional features added were "heavy atom count", "fraction of sp3 carbons" and "Lipinski's rule of 5". The heavy atom count and fraction of sp3 carbons are useful additions because they indicate the 3d structure of the molecule and ligand efficiency. Sp3 hybridization makes the molecules have a tetrahedral shape, while the heavy atom count helps the user distinguish if a molecule is good at binding because it really binds well or just because it has many heavy atoms.
The Lipinski's rule of 5 is something that the user is also very likely to ask about, since many drugs are only useful if absorbed, which Lipinski's rules indicate. The features of Lipinski's rule are already encapsulated within some of the other tools, so it is natural to include this. This would make things a little more efficient when asking for all of the checks within Lipinski's rules.

## System Prompts

