"""Every import of a sibling module in tools/cuda follows a sys.path.insert of the script's own directory, in
its scope or an enclosing one: the scripts run under python -I, which leaves that directory off sys.path.

    python3 -I -m unittest discover -s tools/cuda -p "test_*.py"
"""

import ast
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
INSERT = "sys.path.insert(0, str(Path(__file__).resolve().parent))"
SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def unplaced(path: Path, siblings: set[str]) -> list[str]:
    """`path`'s imports of `siblings` with no insert before them in their scope or an enclosing one."""
    tree = ast.parse(path.read_text(), str(path))
    scope_of, outer = {}, {id(tree): None}

    def mark(node, scope):
        for child in ast.iter_child_nodes(node):
            scope_of[id(child)] = scope
            if isinstance(child, SCOPES):
                outer[id(child)] = scope
                mark(child, child)
            else:
                mark(child, scope)

    mark(tree, tree)
    inserts = [(n.lineno, scope_of[id(n)]) for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n) == INSERT]
    bad = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names = [a.name.split(".")[0] for a in n.names]
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            names = [n.module.split(".")[0]]
        else:
            continue
        chain, s = [], scope_of[id(n)]
        while s is not None:
            chain.append(s)
            s = outer[id(s)]
        placed = any(line < n.lineno and any(s is c for c in chain) for line, s in inserts)
        bad += [f"{path.name}:{n.lineno} imports {name}" for name in names if name in siblings and not placed]
    return bad


class Imports(unittest.TestCase):
    def test_each_sibling_import_follows_the_insert_of_the_scripts_own_directory(self):
        files = sorted(HERE.glob("*.py"))
        siblings = {f.stem for f in files}
        self.assertIn("encoder_refs", siblings)
        bad = [b for f in files for b in unplaced(f, siblings - {f.stem})]
        self.assertEqual(bad, [])

    def test_an_import_with_no_insert_before_it_in_scope_is_named(self):
        head = "import sys\nfrom pathlib import Path\n"
        cases = [
            ("def cut():\n    from encoder_refs import x\n", ["imports encoder_refs"]),
            (head + INSERT + "\ndef cut():\n    from encoder_refs import x\n", []),
            ("import encoder_refs\n" + head + INSERT + "\n", ["imports encoder_refs"]),
            (head + "def f():\n    " + INSERT + "\ndef g():\n    import encoder_refs\n", ["imports encoder_refs"]),
            (head + "def f():\n    " + INSERT + "\n    import encoder_refs.x\n", []),
            (head + "import numpy\n", []),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for i, (src, want) in enumerate(cases):
                p = Path(tmp) / f"case_{i}.py"
                p.write_text(src)
                got = [b.split(" ", 1)[1] for b in unplaced(p, {"encoder_refs"})]
                self.assertEqual(got, want, src)


if __name__ == "__main__":
    unittest.main()
