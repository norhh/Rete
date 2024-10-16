import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest


MAIN = Path(__file__).resolve().parents[1] / "main"
sys.path.insert(0, str(MAIN))


@unittest.skipUnless(importlib.util.find_spec("tree_sitter_c"), "requires ranker dependencies")
class RankerDataTest(unittest.TestCase):
    def test_definitions_join_at_branches_and_stop_at_overwrites(self):
        from ranker_data import Language, Parser, examples, tree_sitter_c
        parser = Parser(Language(tree_sitter_c.language()))
        source = b"""int f(int a, int b, int c) {
            int x = 0;
            if (c) {
                x = a;
            } else {
                x = b;
            }
            int z = x + 1;
            x = 7;
            return x + z;
        }"""
        items = list(examples(source, parser, flow=True))
        use = next(item for item in items if item.code == "<mask> + 1")
        ctx = use.context
        chain = ctx.flow.chain(ctx.expression, ctx.scope["x"])
        self.assertEqual({e.line for e in chain.definitions}, {4, 6})
        self.assertEqual(chain.future, ())
        last = next(item for item in items if item.code == "return <mask> + z;")
        ctx = last.context
        chain = ctx.flow.chain(ctx.expression, ctx.scope["x"])
        self.assertEqual([e.line for e in chain.definitions], [9])

    def test_loop_back_edge_and_early_return(self):
        from ranker_data import Language, Parser, examples, tree_sitter_c
        parser = Parser(Language(tree_sitter_c.language()))
        source = b"""int f(int a, int b) {
            int x = a;
            if (b < 0) {
                x = 0;
                return x;
            }
            while (b-- > 0) {
                x += 2;
            }
            return x + a;
        }"""
        items = list(examples(source, parser, flow=True))
        use = next(item for item in items if item.code == "return <mask> + a;")
        ctx = use.context
        chain = ctx.flow.chain(ctx.expression, ctx.scope["x"])
        self.assertEqual({e.line for e in chain.definitions}, {2, 8})
        self.assertIn(b"(b-- > 0)", {g.text for g in chain.guards})

    def test_prompt_and_features_do_not_reveal_masked_expression(self):
        from chain_features import features, masked_prompt
        from ranker_data import source_context
        cases = []
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.c"
            for value in ("a", "b"):
                path.write_text(f"""int f(int a, int b) {{
                    int z = 1;
                    if (a > 0) {{
                        z = {value} + 1;
                    }}
                    return z;
                }}""")
                context = source_context(path, 4, flow=True)
                names = ["a", "b", "z"]
                code = "z = <mask> + 1"
                cases.append((list(features(context, code, names)), masked_prompt(context, code, names)))
        self.assertEqual(*cases)
        self.assertIn("a > 0", cases[0][1])
        self.assertEqual(cases[0][1].count("<mask>"), 1)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "requires ranker dependencies")
    def test_long_names_fit_without_truncating_the_mask(self):
        from roberta_ranker import RobertaRanker
        ranker = RobertaRanker.__new__(RobertaRanker)
        ranker.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=514))
        ranker.tokenizer = SimpleNamespace(
            pad_token_id=1, eos_token_id=2, bos_token_id=0, mask_token_id=3,
            encode=lambda code, add_special_tokens: [4] * 100 + [3] + [4] * 100)
        ranker.name_ids = lambda name: [5] * 14
        ids, positions = ranker.encode("a + <mask>", [str(i) for i in range(30)])
        self.assertEqual(len(ids), 512)
        self.assertEqual(ids.count(3), 1)
        self.assertEqual([ids[p] for p in positions], [2] * 30)

    def test_scoped_type_matching(self):
        from ranker_data import Language, Parser, examples, tree_sitter_c
        parser = Parser(Language(tree_sitter_c.language()))
        source = b"""int global;
        int f(int a, int b, char *p) {
            if (a) {
                int inner = b;
                a = inner + b;
            }
            return a + b;
        }"""
        rows = list(examples(source, parser, typed=True))
        use = next(row for row in rows if row.code == "a = <mask> + b")
        self.assertEqual(use.names, ("a", "b", "global", "inner"))
        self.assertIn("a", use.context.guard_words)
        outside = next(row for row in rows if row.code == "return <mask> + b;")
        self.assertEqual(outside.names, ("a", "b", "global"))

    def test_context_excludes_the_statement_being_ranked(self):
        from ranker_data import source_context
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.c"
            features = []
            for name in ("left", "right"):
                path.write_text(f"""int f(int left, int right) {{
                    int count = left + right;
                    if (count > 0) {{
                        count = {name} +
                            3;
                    }}
                    return count;
                }}""")
                context = source_context(path, 4)
                features.append(list(context.features("count = <mask> + 3", ["left", "right"])))
            self.assertEqual(features[0], features[1])


if __name__ == "__main__":
    unittest.main()
