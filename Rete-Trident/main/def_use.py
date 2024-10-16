"""Intraprocedural control flow and conditional definition-use chains for C.

The graph tracks direct writes to named bindings. It does not infer pointer
aliases or side effects of calls. Each expression is a single transfer point.
"""

from collections import defaultdict, deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Chain:
    definitions: tuple
    uses: tuple
    future: tuple
    guards: tuple


class FunctionFlow:
    """Build statement edges backwards, carrying each enclosing loop's exits."""

    def __init__(self, body):
        self.body = body
        self.edges = defaultdict(set)
        self.labels = {}
        self.jumps = []
        self.conditions = set()
        self.entry = self._build(body, None, None, None)
        for jump, label in self.jumps:
            self._edge(jump, self.labels.get(label))
        self.predecessors = defaultdict(set)
        for node, targets in self.edges.items():
            for target in targets:
                self.predecessors[target].add(node)
        self._sites = {}
        self._events = {}
        self._chains = {}
        self._empty = {}

    def _edge(self, node, target):
        self.edges[node]
        if target is not None:
            self.edges[node].add(target)

    def _sequence(self, statements, successor, stop, repeat):
        for child in reversed(statements):
            successor = self._build(child, successor, stop, repeat)
        return successor

    def _build(self, node, successor, stop, repeat):
        if node is None or node.type == "comment":
            return successor
        kind = node.type
        if kind in ("compound_statement", "else_clause"):
            return self._sequence(node.named_children, successor, stop, repeat)
        if kind == "case_statement":
            value = node.child_by_field_name("value")
            return self._sequence([c for c in node.named_children if c != value],
                                  successor, stop, repeat)
        condition = node.child_by_field_name("condition")
        if kind == "if_statement":
            self.conditions.add(condition)
            for branch in ("consequence", "alternative"):
                self._edge(condition, self._build(node.child_by_field_name(branch),
                                                  successor, stop, repeat))
            return condition
        if kind in ("while_statement", "for_statement", "do_statement"):
            head = condition or node
            update = node.child_by_field_name("update")
            if update is not None:
                self._edge(update, head)
            tail = update or head
            body = self._build(node.child_by_field_name("body"), tail, successor, tail)
            self._edge(head, body)
            if condition is not None:
                self.conditions.add(head)
                self._edge(head, successor)
            if kind == "do_statement":
                return body
            return self._build(node.child_by_field_name("initializer"), head, stop, repeat)
        if kind == "switch_statement":
            self.conditions.add(condition)
            body = node.child_by_field_name("body")
            cases = [child for child in body.named_children if child.type == "case_statement"]
            if not any(case.child_by_field_name("value") is None for case in cases):
                self._edge(condition, successor)
            tail = successor
            for case in reversed(cases):
                tail = self._build(case, tail, successor, repeat)
                self._edge(condition, tail)
            return condition
        if kind == "labeled_statement":
            label = node.child_by_field_name("label")
            statement = self._sequence([c for c in node.named_children if c != label],
                                       successor, stop, repeat)
            self.labels[label.text] = statement
            return statement
        self.edges[node]
        if kind == "goto_statement":
            self.jumps.append((node, node.child_by_field_name("label").text))
        elif kind == "break_statement":
            self._edge(node, stop)
        elif kind == "continue_statement":
            self._edge(node, repeat)
        elif kind != "return_statement":
            self._edge(node, successor)
        return node

    def site(self, expression):
        if expression not in self._sites:
            node = expression
            while node is not None and node not in self.edges:
                node = node.parent
            self._sites[expression] = node
        return self._sites[expression]

    def _binding_events(self, binding):
        if binding not in self._events:
            events = defaultdict(list)
            for occurrence in binding.occurrences:
                if not self.body.start_byte <= occurrence.start < self.body.end_byte:
                    continue
                vertex = self.site(occurrence.expression)
                if vertex is not None:
                    events[vertex].append(occurrence)
            declaration = self.site(binding.declaration)
            self._events[binding] = (events, declaration)
        return self._events[binding]

    def _walk(self, site, binding, backward):
        events, declaration = self._binding_events(binding)
        edges = self.predecessors if backward else self.edges
        seen = {site}
        pending = deque(edges[site])
        definitions, uses, guards = [], [], set()
        while pending:
            node = pending.popleft()
            if node in seen:
                continue
            seen.add(node)
            if node in self.conditions:
                guards.add(node)
            actions = events.get(node, ())
            writes = [event for event in actions if event.definition]
            if backward and writes:
                definitions.extend(writes)
            else:
                uses.extend(event for event in actions if event.read)
            if node == declaration:
                if backward:
                    definitions.append(binding)
                continue
            if not writes:
                pending.extend(edges[node])
        if backward and declaration is None and (site == self.entry or self.entry in seen):
            definitions.append(binding)
        return definitions, uses, guards

    def chain(self, expression, binding):
        site = self.site(expression)
        if site is None:
            return Chain((), (), (), ())
        events, declaration = self._binding_events(binding)
        if not events and declaration is None:
            # Many file-scope declarations have no occurrences in this function.
            if site not in self._empty:
                defs, _, guards = self._walk(site, binding, True)
                self._empty[site] = (bool(defs), tuple(guards))
            reaches, guards = self._empty[site]
            return Chain((binding,) if reaches else (), (), (), guards)
        key = (site, binding)
        if key not in self._chains:
            definitions, uses, guards = self._walk(site, binding, True)
            _, future, _ = self._walk(site, binding, False)
            self._chains[key] = Chain(tuple(definitions), tuple(uses), tuple(future),
                                      tuple(sorted(guards, key=lambda g: g.start_byte)))
        return self._chains[key]
