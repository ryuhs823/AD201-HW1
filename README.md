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

## System Prompt Design and Tool Routing
We designed two system prompts to separate request interpretation from answer presentation. The first instructs Qwen3-4B to return only structured JSON containing exact user-provided SMILES strings, canonical task names, memory-use flags, and unsupported requests. It lists supported properties, synonyms, and examples covering spelling errors, unusual punctuation, multiple molecules, and conversational follow-ups. It explicitly prohibits calculating values, correcting invalid structures, or converting chemical names into SMILES. The second prompt receives the original question and calculated tool results, then asks the model to present those results in plain text while reasonably matching the user’s tone and preserving the supplied numbers and molecular strings. Requests requiring clarification bypass this second generation step and receive deterministic responses.  

Python parses the generated JSON, retries once if parsing fails, normalizes task names against an explicit allowlist, and resolves molecule–property pairs using the current question and successful conversation context. It checks that proposed molecular strings appear in the user’s text unless permitted memory reuse applies, asks for clarification when references are ambiguous, and retains independently resolved calculations in mixed requests. Each resolved task maps to a named MCP tool, which is invoked with the SMILES argument through a persistent local client–server connection. The returned results identify invalid molecules and supply the calculated values; only successful calculations update memory. Finally, a basic integrity check looks for the expected molecular strings and numerical results in the tone-matched answer, falling back to direct formatting if that check fails. This check reduces some output errors but does not guarantee correct value–molecule pairing or detect every unsupported addition.

