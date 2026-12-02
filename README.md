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

## Additional Features
**Conversation memory.** We added short-term memory so users can ask follow-up questions without repeating the molecule or property. The Python ConversationMemory class stores successful molecule–property pairs and pending clarification state. The parser receives this context, while Python determines whether properties or molecules can be inherited without losing their original pairing. Plural references can reuse multiple remembered molecules; ambiguous singular references trigger clarification, and a bare SMILES response can resolve the pending question. Failed calculations do not overwrite successful context, and reset clears both memory and pending clarification. To try this feature, enter 
- What is the molecular weight of CCO?, then How about for c1ccccc1?, followed by And its TPSA?.
- To test ambiguity handling, calculate properties for both molecules and ask What is its molecular weight?; the agent should ask which molecule you mean.  

**Extended molecular screening: Lipinski reporting, heavy-atom count, and Fsp3.** We expanded the supported task list and MCP routing map with lipinski_ro5, heavy_atom_count, and fsp3, which invoke the server tools assess_lipinski_ro5, get_heavy_atom_count, and get_fsp3. These additions provide a combined Lipinski/Veber/QED screening report and two structural descriptors beyond the eight required properties. The parser recognizes their names and synonyms, and Python sends the resolved SMILES to the corresponding MCP tool rather than asking Qwen to estimate the results. To activate them, enter 
- Check Lipinski rules for CCO. or
- What are the heavy atom count and Fsp3 of CCO and c1ccccc1?.
The latter should return heavy-atom counts of 3 and 6, and Fsp3 values of 1.0 and 0.0, respectively. The screening report is intended to summarize molecular characteristics, not establish safety, efficacy, or oral bioavailability.

**Reflection on Generative AI Use**

We used generative AI as a development and learning aid to explore system prompt design, identify boundary cases, structure JSON parsing and validation, and develop modular tool-routing functions. It also assisted in generating test scenarios and understanding potential failure modes, including malformed model outputs, incorrect SMILES extraction, and ambiguous conversational references. This process reinforced the importance of combining the flexibility of language models with deterministic computational tools and explicit validation rather than relying on generated responses alone for scientific accuracy.
