"""Talent Market Scout Agent: a human-in-the-loop LangGraph agent that turns a
hiring request into an evidence-backed talent market brief."""

__all__ = ["ScoutAgent", "build_graph"]


def __getattr__(name):  # lazy import keeps `import scout.stats` light
    if name in __all__:
        from . import graph

        return getattr(graph, name)
    raise AttributeError(name)
