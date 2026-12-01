import unittest

import Homework2 as hw


def parsed_query(smiles, tasks, use_memory_smiles=False, use_memory_tasks=False):
    return {
        "queries": [{
            "smiles": smiles,
            "tasks": tasks,
            "use_memory_smiles": use_memory_smiles,
            "use_memory_tasks": use_memory_tasks,
        }],
        "unsupported_requests": [],
    }


def parsed_queries(queries):
    return {"queries": queries, "unsupported_requests": []}


class FakeMCPExecutor:
    VALUES = {
        ("CCO", "molecular_weight"): ("Molecular Weight", 46.069, "g/mol"),
        ("CCO", "tpsa"): ("Topological Polar Surface Area (TPSA)", 20.23, "Å²"),
        ("CCO", "hbd"): ("Hydrogen Bond Donors", 1, ""),
        ("c1ccccc1", "molecular_weight"): ("Molecular Weight", 78.114, "g/mol"),
        ("c1ccccc1", "tpsa"): ("Topological Polar Surface Area (TPSA)", 0.0, "Å²"),
        ("c1ccccc1", "hbd"): ("Hydrogen Bond Donors", 0, ""),
        ("CCN", "molecular_weight"): ("Molecular Weight", 45.085, "g/mol"),
        ("CCN", "tpsa"): ("Topological Polar Surface Area (TPSA)", 26.02, "Å²"),
    }

    def __init__(self):
        self.calls = []

    def __call__(self, resolved_calls):
        self.calls.extend(resolved_calls)
        computed = []
        invalid = []
        valid_smiles = []
        valid_tasks = []
        for smi, task in resolved_calls:
            if smi == "XYZ":
                invalid.append(smi)
                continue
            label, value, unit = self.VALUES[(smi, task)]
            computed.append({
                "smiles": smi,
                "property": task,
                "label": label,
                "value": value,
                "unit": unit,
            })
            valid_smiles.append(smi)
            valid_tasks.append(task)
        return computed, invalid, valid_smiles, valid_tasks


class MemoryResolutionTests(unittest.TestCase):
    def run_turn(self, memory, prompt, parsed, executor):
        return hw.build_turn_summary(prompt, parsed, memory, tool_executor=executor)

    def seed_two_molecule_context(self, memory, executor):
        return self.run_turn(
            memory,
            "Calculate molecular weight of CCO and TPSA of c1ccccc1.",
            parsed_queries([
                {
                    "smiles": "CCO",
                    "tasks": ["molecular_weight"],
                    "use_memory_smiles": False,
                    "use_memory_tasks": False,
                },
                {
                    "smiles": "c1ccccc1",
                    "tasks": ["tpsa"],
                    "use_memory_smiles": False,
                    "use_memory_tasks": False,
                },
            ]),
            executor,
        )

    def test_reproduced_sequence(self):
        memory = hw.ConversationMemory()
        executor = FakeMCPExecutor()

        first = self.seed_two_molecule_context(memory, executor)
        self.assertEqual(
            [(r["smiles"], r["property"], r["value"]) for r in first["computed_results"]],
            [("CCO", "molecular_weight", 46.069), ("c1ccccc1", "tpsa", 0.0)],
        )

        second = self.run_turn(
            memory,
            "What are their hydrogen bond donors?",
            parsed_query(None, ["hbd"], use_memory_smiles=True),
            executor,
        )
        self.assertEqual(executor.calls[-2:], [("CCO", "hbd"), ("c1ccccc1", "hbd")])
        self.assertEqual([r["value"] for r in second["computed_results"]], [1, 0])

        third = self.run_turn(
            memory,
            "What is its molecular weight?",
            parsed_query(None, ["molecular_weight"], use_memory_smiles=True),
            executor,
        )
        self.assertEqual(executor.calls[-2:], [("CCO", "hbd"), ("c1ccccc1", "hbd")])
        self.assertIn("Which molecule", third["clarification_request"])
        self.assertIsNotNone(memory.pending_clarification)

        fourth = self.run_turn(
            memory,
            "CCO",
            parsed_query("CCO", [], use_memory_tasks=True),
            executor,
        )
        self.assertEqual(executor.calls[-1], ("CCO", "molecular_weight"))
        self.assertEqual(fourth["computed_results"][0]["value"], 46.069)
        self.assertIsNone(memory.pending_clarification)

    def test_single_remembered_molecule_with_its(self):
        memory = hw.ConversationMemory()
        executor = FakeMCPExecutor()
        self.run_turn(memory, "MW of CCO", parsed_query("CCO", ["molecular_weight"]), executor)

        summary = self.run_turn(
            memory,
            "What is its TPSA?",
            parsed_query(None, ["tpsa"], use_memory_smiles=True),
            executor,
        )
        self.assertIsNone(summary["clarification_request"])
        self.assertEqual(executor.calls[-1], ("CCO", "tpsa"))

    def test_plural_reference_over_two_molecules(self):
        memory = hw.ConversationMemory()
        executor = FakeMCPExecutor()
        self.seed_two_molecule_context(memory, executor)

        self.run_turn(
            memory,
            "What are their hydrogen bond donors?",
            parsed_query(None, ["hbd"], use_memory_smiles=True),
            executor,
        )
        self.assertEqual(executor.calls[-2:], [("CCO", "hbd"), ("c1ccccc1", "hbd")])

    def test_singular_ambiguity_produces_no_calculation_calls(self):
        memory = hw.ConversationMemory()
        executor = FakeMCPExecutor()
        self.seed_two_molecule_context(memory, executor)
        call_count = len(executor.calls)

        summary = self.run_turn(
            memory,
            "What is its molecular weight?",
            parsed_query(None, ["molecular_weight"], use_memory_smiles=True),
            executor,
        )
        self.assertEqual(len(executor.calls), call_count)
        self.assertIn("Which molecule", summary["clarification_request"])

    def test_bare_smiles_resolves_pending_request(self):
        memory = hw.ConversationMemory()
        executor = FakeMCPExecutor()
        self.seed_two_molecule_context(memory, executor)
        self.run_turn(
            memory,
            "What is its molecular weight?",
            parsed_query(None, ["molecular_weight"], use_memory_smiles=True),
            executor,
        )

        summary = self.run_turn(memory, "CCO", parsed_query("CCO", []), executor)
        self.assertEqual(executor.calls[-1], ("CCO", "molecular_weight"))
        self.assertEqual(summary["computed_results"][0]["value"], 46.069)

    def test_explicit_invalid_smiles_not_replaced_by_memory(self):
        memory = hw.ConversationMemory()
        executor = FakeMCPExecutor()
        self.run_turn(memory, "MW of CCO", parsed_query("CCO", ["molecular_weight"]), executor)
        prior_pairs = list(memory.last_pairs)

        summary = self.run_turn(memory, "MW of XYZ", parsed_query("XYZ", ["molecular_weight"]), executor)
        self.assertEqual(executor.calls[-1], ("XYZ", "molecular_weight"))
        self.assertEqual(summary["invalid_smiles"], ["XYZ"])
        self.assertEqual(memory.last_pairs, prior_pairs)

    def test_failed_turn_preserves_successful_memory(self):
        memory = hw.ConversationMemory()
        executor = FakeMCPExecutor()
        self.run_turn(memory, "MW of CCO", parsed_query("CCO", ["molecular_weight"]), executor)
        prior_pairs = list(memory.last_pairs)

        self.run_turn(memory, "asdf", {"queries": [], "unsupported_requests": ["unrecognized input"]}, executor)
        self.assertEqual(memory.last_pairs, prior_pairs)

    def test_mixed_valid_invalid_partial_success_updates_only_successes(self):
        memory = hw.ConversationMemory()
        executor = FakeMCPExecutor()
        summary = self.run_turn(
            memory,
            "MW of CCO and XYZ",
            parsed_queries([
                {
                    "smiles": "CCO",
                    "tasks": ["molecular_weight"],
                    "use_memory_smiles": False,
                    "use_memory_tasks": False,
                },
                {
                    "smiles": "XYZ",
                    "tasks": ["molecular_weight"],
                    "use_memory_smiles": False,
                    "use_memory_tasks": False,
                },
            ]),
            executor,
        )
        self.assertEqual(summary["invalid_smiles"], ["XYZ"])
        self.assertEqual(memory.last_pairs, [("CCO", "molecular_weight")])

    def test_reset_clears_active_and_pending_state(self):
        memory = hw.ConversationMemory()
        executor = FakeMCPExecutor()
        self.seed_two_molecule_context(memory, executor)
        self.run_turn(
            memory,
            "What is its molecular weight?",
            parsed_query(None, ["molecular_weight"], use_memory_smiles=True),
            executor,
        )
        memory.clear()

        summary = self.run_turn(
            memory,
            "What is its TPSA?",
            parsed_query(None, ["tpsa"], use_memory_smiles=True),
            executor,
        )
        self.assertEqual(memory.last_pairs, [])
        self.assertIsNone(memory.pending_clarification)
        self.assertTrue(summary["missing_smiles"])

    def test_explicit_property_overrides_inherited_properties(self):
        memory = hw.ConversationMemory()
        executor = FakeMCPExecutor()
        self.run_turn(memory, "TPSA of CCO", parsed_query("CCO", ["tpsa"]), executor)

        self.run_turn(
            memory,
            "What is the molecular weight of CCO?",
            parsed_query("CCO", ["molecular_weight"]),
            executor,
        )
        self.assertEqual(executor.calls[-1], ("CCO", "molecular_weight"))

    def test_identical_text_cache_context_differs_for_active_memory(self):
        one = hw.ConversationMemory()
        two = hw.ConversationMemory()
        one.update(["CCO"], ["molecular_weight"])
        two.update(["c1ccccc1"], ["molecular_weight"])

        self.assertNotEqual(
            ("What is its TPSA?", one.cache_context_key()),
            ("What is its TPSA?", two.cache_context_key()),
        )

    def test_identical_text_cache_context_differs_for_pending_state(self):
        one = hw.ConversationMemory()
        two = hw.ConversationMemory()
        one.update(["CCO", "c1ccccc1"], ["hbd", "hbd"])
        two.update(["CCO", "c1ccccc1"], ["hbd", "hbd"])
        two.set_pending_smiles_clarification(["molecular_weight"], ["CCO", "c1ccccc1"])

        self.assertNotEqual(
            ("CCO", one.cache_context_key()),
            ("CCO", two.cache_context_key()),
        )

    def test_final_response_generator_cannot_bypass_clarification(self):
        summary = hw.empty_summary()
        summary["clarification_request"] = "Which molecule should I use for molecular_weight?"

        self.assertFalse(hw.verify_response_integrity("I'll choose CCO: 46.069 g/mol", summary))
        self.assertEqual(
            hw.format_deterministic_response(summary),
            "Which molecule should I use for molecular_weight?",
        )

    def test_this_with_explicit_smiles_uses_current_turn_molecule(self):
        memory = hw.ConversationMemory()
        executor = FakeMCPExecutor()
        self.run_turn(memory, "MW of c1ccccc1", parsed_query("c1ccccc1", ["molecular_weight"]), executor)

        summary = self.run_turn(
            memory,
            "What is the molecular weight of this molecule: CCO?",
            parsed_query("CCO", ["molecular_weight"]),
            executor,
        )
        self.assertIsNone(summary["clarification_request"])
        self.assertEqual(executor.calls[-1], ("CCO", "molecular_weight"))

    def test_ambiguous_task_inheritance_does_not_cross_product_pairs(self):
        memory = hw.ConversationMemory()
        executor = FakeMCPExecutor()
        self.seed_two_molecule_context(memory, executor)
        call_count = len(executor.calls)

        summary = self.run_turn(memory, "CCO", parsed_query("CCO", [], use_memory_tasks=True), executor)
        self.assertEqual(len(executor.calls), call_count)
        self.assertIn("Which property", summary["clarification_request"])

    def test_invalid_input_does_not_clear_pending_state(self):
        memory = hw.ConversationMemory()
        executor = FakeMCPExecutor()
        self.seed_two_molecule_context(memory, executor)
        self.run_turn(
            memory,
            "What is its molecular weight?",
            parsed_query(None, ["molecular_weight"], use_memory_smiles=True),
            executor,
        )

        self.run_turn(memory, "MW of XYZ", parsed_query("XYZ", ["molecular_weight"]), executor)
        self.assertIsNotNone(memory.pending_clarification)

    def test_successful_explicit_request_clears_old_pending_state(self):
        memory = hw.ConversationMemory()
        executor = FakeMCPExecutor()
        self.seed_two_molecule_context(memory, executor)
        self.run_turn(
            memory,
            "What is its molecular weight?",
            parsed_query(None, ["molecular_weight"], use_memory_smiles=True),
            executor,
        )

        self.run_turn(memory, "MW of CCN", parsed_query("CCN", ["molecular_weight"]), executor)
        self.assertIsNone(memory.pending_clarification)
        self.assertEqual(memory.last_pairs, [("CCN", "molecular_weight")])

    def test_partial_success_preserved_when_other_request_needs_clarification(self):
        memory = hw.ConversationMemory()
        executor = FakeMCPExecutor()
        self.seed_two_molecule_context(memory, executor)
        original_candidates = list(memory.last_smiles)
        call_count = len(executor.calls)

        summary = self.run_turn(
            memory,
            "Calculate TPSA for CCN, and what is its molecular weight?",
            parsed_queries([
                {
                    "smiles": "CCN",
                    "tasks": ["tpsa"],
                    "use_memory_smiles": False,
                    "use_memory_tasks": False,
                },
                {
                    "smiles": None,
                    "tasks": ["molecular_weight"],
                    "use_memory_smiles": True,
                    "use_memory_tasks": False,
                },
            ]),
            executor,
        )

        turn_calls = executor.calls[call_count:]
        self.assertEqual(turn_calls, [("CCN", "tpsa")])
        self.assertNotIn(("CCO", "molecular_weight"), turn_calls)
        self.assertNotIn(("c1ccccc1", "molecular_weight"), turn_calls)
        self.assertEqual(summary["computed_results"][0]["value"], 26.02)
        self.assertIn("Which molecule", summary["clarification_request"])
        self.assertEqual(memory.last_pairs, [("CCN", "tpsa")])
        self.assertEqual(memory.pending_clarification["candidates"], original_candidates)

        text = hw.format_deterministic_response(summary)
        self.assertIn("Topological Polar Surface Area (TPSA) of CCN: 26.02 Å²", text)
        self.assertIn("Which molecule", text)
        self.assertFalse(hw.verify_response_integrity("I will pick CCO: 46.069 g/mol", summary))


if __name__ == "__main__":
    unittest.main()
