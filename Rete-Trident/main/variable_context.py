"""Variable histories and enclosing conditions for C ranking queries."""

from collections import Counter
from pathlib import Path
import re


IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
OPERATORS = re.compile(r"==|!=|<=|>=|->|&&|\|\||\+\+|--|[-+*%/<>=&|!]")


def guard_nodes(node):
    """Return predicates that enclose this statement, excluding the statement itself."""
    guards = []
    while node.parent is not None:
        parent = node.parent
        if parent.type in ("if_statement", "for_statement", "while_statement", "switch_statement"):
            condition = parent.child_by_field_name("condition")
            if condition is not None and condition.end_byte <= node.start_byte:
                guards.append(condition)
        node = parent
    return tuple(guards)


class Binding:
    """A declaration and the occurrences resolved to it in this lexical scope."""

    def __init__(self, declaration, declarator):
        self.declaration = declaration
        self.declarator = declarator
        self.line = declaration.start_point.row + 1
        typename = declaration.child_by_field_name("type")
        self.typename = typename.text.decode(errors="replace") if typename else ""
        self.parameter = declaration.type == "parameter_declaration"
        depth = 0
        while declarator is not None:
            if declarator.type in ("pointer_declarator", "array_declarator"):
                depth += 1
            declarator = declarator.child_by_field_name("declarator")
        self.pointer = depth > 0
        self.type_key = (" ".join(self.typename.split()), depth)
        self.occurrences = []


class Occurrence:
    def __init__(self, node, expression):
        self.expression = expression
        self.node = node
        self.line = node.start_point.row + 1
        self.start = expression.start_byte
        self.end = expression.end_byte
        self.guards = guard_nodes(expression)
        self.words = frozenset(IDENTIFIER.findall(expression.text.decode(errors="replace")))
        self.operators = frozenset(OPERATORS.findall(expression.text.decode(errors="replace")))
        self.definition = (node.parent.type == "assignment_expression" and
                           node.parent.child_by_field_name("left") == node)
        self.read = not self.definition or node.parent.child_by_field_name("operator").text != b"="
        if node.parent.type == "update_expression":
            self.definition = True


class Context:
    def __init__(self, scope, expression, guards, line=None, flow=None):
        self.scope = scope
        self.expression = expression
        self.flow = flow
        self.start = expression.start_byte
        self.end = expression.end_byte
        self.line = line or expression.start_point.row + 1
        self.guards = frozenset(guards)
        self.guard_words = Counter(word for guard in guards
                                   for word in IDENTIFIER.findall(guard.text.decode(errors="replace")))

    def features(self, code, names):
        """Score only the supplied candidates, without reading the masked statement."""
        words = set(IDENTIFIER.findall(code)) - {"mask", "hole"}
        operators = set(OPERATORS.findall(code))
        before, _, after = code.partition("<mask>")
        for name in names:
            root = IDENTIFIER.match(name)
            root = root.group() if root else name
            binding = self.scope.get(root)
            if binding is None:
                yield [0] * 19
                continue
            previous = []
            later = []
            for occurrence in binding.occurrences:
                if occurrence.end <= self.start and occurrence.line < self.line:
                    previous.append(occurrence)
                elif occurrence.start >= self.end and occurrence.line > self.line:
                    later.append(occurrence)
            # A write within the current branch starts a new definition-use chain.
            chain = []
            for occurrence in previous:
                if occurrence.definition and self.guards.issuperset(occurrence.guards):
                    chain.clear()
                chain.append(occurrence)
            prior = chain[-1] if chain else None
            following = later[0] if later else None
            yield [
                self.line - binding.line,
                int(binding.parameter),
                int(binding.pointer),
                int(binding.typename == "bool"),
                int(binding.typename in ("int", "size_t", "ssize_t", "long", "unsigned")),
                int(root in words),
                int(root in before),
                int(root in after),
                self.guard_words[root],
                len(previous),
                len(later),
                len(chain),
                self.line - prior.line if prior else 10000,
                following.line - self.line if following else 10000,
                len(self.guards.intersection(prior.guards)) if prior else 0,
                len(words.intersection(prior.words)) if prior else 0,
                len(words.intersection(following.words)) if following else 0,
                sum(bool(operators.intersection(item.operators)) for item in chain),
                sum(bool(words.intersection(item.words)) for item in chain),
            ]

    def rows(self, code, names, logits):
        return [[score, *features] for score, features in
                zip(logits, self.features(code, names))]


class ContextRanker:
    """Combine CodeBERT logits with declaration, use, and guard features."""

    def __init__(self, path):
        import lightgbm as lgb
        self.model = lgb.Booster(model_file=str(Path(path) / "context.txt"))

    def scores(self, context, code, names, logits):
        return self.model.predict(context.rows(code, names, logits), num_threads=1)
