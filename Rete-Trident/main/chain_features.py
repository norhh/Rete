"""Features and masked CodeBERT inputs shared by training and synthesis."""

from functools import lru_cache
import re

from variable_context import IDENTIFIER, OPERATORS


@lru_cache(maxsize=16384)
def subtokens(name):
    return frozenset(re.findall(r"[a-z]+|[0-9]+", name.lower()))


def role(prefix):
    """Approximate the call and argument position immediately around a hole."""
    call = re.search(r"(\w+)\s*\(([^()]*)$", prefix)
    if call:
        return call.group(1), call.group(2).count(",")
    return "", -1


def read_role(event):
    before = event.expression.text[:event.node.start_byte - event.start]
    return role(before.decode(errors="replace"))


def overlap(name, words):
    return len(subtokens(name).intersection(words))


def neighbors(context, names):
    """Find the variables used immediately around the query, excluding its own statement."""
    before, after = [], []
    for name in names:
        binding = context.scope.get(name)
        if binding is None:
            continue
        for event in binding.occurrences:
            if event.end <= context.start and event.line < context.line:
                before.append((event.end, name))
            elif event.start >= context.end and event.line > context.line:
                after.append((event.start, name))
    return [name for _, name in sorted(before, reverse=True)[:3]], [
        name for _, name in sorted(after)[:3]]


def features(context, code, names):
    """A row per candidate. No target label or original query text is used."""
    prefix = code.partition("<mask>")[0]
    call, position = role(prefix)
    words = set(IDENTIFIER.findall(code)) - {"mask", "hole"}
    tokens = set().union(*(subtokens(word) for word in words))
    operators = set(OPERATORS.findall(code))
    before, after = neighbors(context, names)
    anchors = before + after
    declarations = [context.scope[name].line for name in anchors]
    nearby = set().union(*(subtokens(name) for name in anchors))
    for name, old in zip(names, context.features(code, names)):
        binding = context.scope.get(name)
        if binding is None:
            yield old + [0] * 22
            continue
        chain = context.flow.chain(context.expression, binding)
        definitions = chain.definitions
        uses = chain.uses + chain.future
        roles = [read_role(event) for event in uses]
        declaration = binding.declaration
        global_var = declaration.parent.type == "translation_unit"
        # A definition's initializer may itself be the query. Never read its text then.
        defs = [event for event in definitions if event is not binding]
        def_words = set().union(*(event.words for event in defs))
        shared = [len(words & event.words) for event in uses]
        active = [event for event in uses if event.guards and
                  context.guards.intersection(event.guards)]
        yield old + [
            int(global_var), len(definitions), len(defs), len(chain.uses), len(chain.future),
            len(active), len(chain.guards),
            min((abs(context.line - event.line) for event in definitions), default=10000),
            min((abs(context.line - event.line) for event in uses), default=10000),
            sum(bool(operators & event.operators) for event in uses),
            max(shared, default=0), len(words & def_words),
            sum(bool(call) and other == call for other, _ in roles),
            roles.count((call, position)) if call else 0,
            int(bool(call) and position == 1), int(name.startswith("hf_")),
            overlap(name, tokens), overlap(name, nearby),
            min((abs(binding.line - line) for line in declarations), default=10000),
            max((len(subtokens(name) & subtokens(other)) for other in anchors), default=0),
            int(name in before), int(name in after),
        ]


def masked_prompt(context, code, names):
    """Interleave a bounded set of reaching definitions and conditions by source order."""
    chosen = {}
    site = context.flow.site(context.expression)
    if site is None:
        return code
    for guard in context.guards:
        chosen[guard.start_byte] = guard
    for name in names[:5]:
        binding = context.scope.get(name)
        if binding is None:
            continue
        chain = context.flow.chain(context.expression, binding)
        for event in chain.definitions[:1] + chain.uses[:1] + chain.future[:1]:
            node = event.declaration if event is binding else event.expression
            if node.end_byte <= site.start_byte or node.start_byte >= site.end_byte:
                chosen[node.start_byte] = node
                if event is not binding:
                    for guard in event.guards[:2]:
                        if guard.end_byte <= site.start_byte or guard.start_byte >= site.end_byte:
                            chosen[guard.start_byte] = guard
    statements = sorted(chosen.values(), key=lambda node: abs(node.start_byte - site.start_byte))[:7]
    before, after = [], []
    for node in sorted(statements, key=lambda node: node.start_byte):
        text = " ".join(node.text[:120].decode(errors="replace").split())
        text = text.replace("<mask>", "")
        (before if node.start_byte < site.start_byte else after).append(text)
    return " ; ".join([*before, code, *after])
