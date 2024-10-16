"""Build scoped variable-completion examples from the bundled C sources."""

from dataclasses import dataclass, field
from pathlib import Path
import random

from tree_sitter import Language, Parser
import tree_sitter_c


COREUTILS = (Path(__file__).resolve().parents[2] /
             "eval/coreutils_test/coreutils_c160afe/src")


@dataclass(frozen=True)
class Example:
    code: str
    names: tuple[str, ...]
    target: str
    context: object = field(default=None, compare=False, repr=False)


def declared_name(declarator):
    while declarator is not None:
        if declarator.type == "identifier":
            return declarator.text.decode()
        if declarator.type == "function_declarator":
            return None
        declarator = declarator.child_by_field_name("declarator")
    return None


def examples(source, parser, *, contextual=False, line=None, typed=False, flow=False):
    """Mask a use, retaining only parameters and visible local declarations."""
    if contextual or typed or line is not None or flow:
        from variable_context import Binding, Context, Occurrence, guard_nodes
        contextual = True

    def declare(scope, node, declarator):
        name = declared_name(declarator)
        if name:
            scope[name] = Binding(node, declarator) if contextual else None

    def visit(body, scope):
        stack = [(body, scope, None)]
        active_scope = None
        type_groups = {}
        while stack:
            node, scope, expression = stack.pop()
            kind = node.type
            if kind in ("compound_statement", "for_statement"):
                scope = scope.copy()
            if typed and scope is not active_scope:
                active_scope = scope
                type_groups.clear()
            if line is not None and node.start_point.row < line <= node.end_point.row + 1:
                # Exclude the full expression, even if the repair site spans multiple lines.
                if kind not in ("compound_statement", "for_statement", "if_statement",
                                "while_statement", "do_statement", "switch_statement"):
                    site[0] = Context(scope.copy(), expression or node, guard_nodes(node), line, graph)
            if kind == "declaration":
                type_groups.clear()
                for declarator in node.children_by_field_name("declarator"):
                    declare(scope, node, declarator)
                    value = declarator.child_by_field_name("value")
                    if value is not None:
                        yield from visit(value, scope.copy())
                continue
            if kind in ("comment", "ERROR", "type_definition", "sizeof_expression"):
                continue
            if kind in ("binary_expression", "assignment_expression", "update_expression",
                        "unary_expression", "subscript_expression", "conditional_expression",
                        "return_statement", "call_expression"):
                if expression is None and node.end_byte - node.start_byte <= 180 and not node.has_error:
                    expression = node
            if kind == "identifier" and expression is not None:
                target = node.text.decode()
                if target not in scope:
                    continue
                if contextual:
                    scope[target].occurrences.append(Occurrence(node, expression))
                if line is not None or (not typed and not 2 <= len(scope) <= 30):
                    continue
                masked = (source[expression.start_byte:node.start_byte] + b"<mask>" +
                          source[node.end_byte:expression.end_byte])
                code = " ".join(masked.decode(errors="replace").split())
                if code.count("<mask>") != 1 or "/*" in code or "//" in code:
                    continue
                if typed:
                    # The expected type is supplied by the benchmark, as in Table V.
                    key = scope[target].type_key
                    if key not in type_groups:
                        matched = {name: binding for name, binding in scope.items()
                                   if binding.type_key == key}
                        type_groups[key] = (tuple(sorted(matched)), matched)
                    names, bindings = type_groups[key]
                else:
                    names = tuple(sorted(scope))
                    bindings = scope.copy() if contextual else None
                context = None
                if contextual:
                    context = Context(bindings, expression, guard_nodes(expression), flow=graph)
                yield Example(code, names, target, context)
            stack.extend((child, scope, expression) for child in reversed(node.named_children))

    site = [None]
    globals_in_scope = {}
    for function in parser.parse(source).root_node.named_children:
        if (typed or line is not None) and function.type == "declaration":
            for declarator in function.children_by_field_name("declarator"):
                declare(globals_in_scope, function, declarator)
        if function.type != "function_definition":
            continue
        if line is not None and not function.start_point.row < line <= function.end_point.row + 1:
            continue
        declarator = function.child_by_field_name("declarator")
        while declarator is not None and declarator.type != "function_declarator":
            declarator = declarator.child_by_field_name("declarator")
        if declarator is None:
            continue
        parameters = declarator.child_by_field_name("parameters")
        scope = globals_in_scope.copy()
        for parameter in parameters.named_children:
            declare(scope, parameter, parameter.child_by_field_name("declarator"))
        body = function.child_by_field_name("body")
        graph = None
        if flow:
            from def_use import FunctionFlow
            graph = FunctionFlow(body)
        yield from visit(body, scope)
    if line is not None:
        if site[0] is None:
            raise ValueError(f"line {line} must identify a statement in a C function")
        yield site[0]


def source_context(path, line, *, flow=False):
    parser = Parser(Language(tree_sitter_c.language()))
    return next(examples(Path(path).read_bytes(), parser, contextual=True, line=line, flow=flow))


def split_sources(seed, extended=False):
    """Keep the bundled cp repair case in the test set and split by source file."""
    files = sorted(COREUTILS.rglob("*.c"))
    repair = [path for path in files if path.name in ("cp.c", "copy.c", "cp-hash.c")]
    others = [path for path in files if path not in repair]
    random.Random(seed).shuffle(others)
    size = len(files) // 10
    train = others[2 * size:]
    if extended:
        for directory in ("gl/lib", "gnulib/lib", "gnulib/tests"):
            train.extend(sorted((COREUTILS.parent / directory).rglob("*.c")))
    return {"train": train, "validation": others[:size],
            "test": repair + others[size:2 * size]}


def load_examples(files, seen, *, contextual=False, flow=False):
    parser = Parser(Language(tree_sitter_c.language()))
    result = []
    for path in files:
        for item in examples(path.read_bytes(), parser, contextual=contextual, flow=flow):
            if item not in seen:
                result.append(item)
                seen.add(item)
    return result
