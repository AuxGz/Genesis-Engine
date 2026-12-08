"""Deterministic CPU reference fixtures for hardware contact grouping.

This file defines an independent graph oracle, not production integration.
Run: python -m unittest discover -s tests -p 'contact_grouping_reference.py'
"""
import unittest


class CapacityOverflow(OverflowError):
    """Canonical edge set exceeds explicitly supplied hardware capacity."""


def canonical_edges(edges, capacity):
    """Validate undirected vertex pairs, canonicalize, deduplicate, then bound."""
    if capacity < 0:
        raise ValueError("capacity must be nonnegative")
    result = set()
    for edge in edges:
        if len(edge) != 2:
            raise ValueError("edge must contain exactly two vertices")
        a, b = edge
        if not isinstance(a, int) or not isinstance(b, int):
            raise TypeError("vertex IDs must be integers")
        if a < 0 or b < 0 or a == b:
            raise ValueError("edge vertices must be distinct nonnegative IDs")
        result.add((min(a, b), max(a, b)))
    ordered = tuple(sorted(result))
    if len(ordered) > capacity:
        raise CapacityOverflow(f"{len(ordered)} canonical edges exceed capacity {capacity}")
    return ordered


def greedy_color(edges):
    """First-fit edge coloring in canonical order; return tuple of color groups."""
    colors = []
    for edge in sorted(edges):
        for group in colors:
            if all(not set(edge).intersection(other) for other in group):
                group.append(edge)
                break
        else:
            colors.append([edge])
    return tuple(tuple(group) for group in colors)


def assert_valid_coloring(edges, colors):
    flattened = [edge for group in colors for edge in group]
    if sorted(flattened) != list(edges) or len(flattened) != len(set(flattened)):
        raise AssertionError("color groups must partition canonical edges exactly")
    for group in colors:
        vertices = [vertex for edge in group for vertex in edge]
        if len(vertices) != len(set(vertices)):
            raise AssertionError("same-color edges share vertex")


# Fixed graph fixtures exercise isolated components, paths, stars, and cliques.
FIXTURES = {
    "empty": (),
    "disconnected": ((0, 1), (1, 2), (3, 4)),
    "path4": ((0, 1), (1, 2), (2, 3)),
    "star4": ((0, 1), (0, 2), (0, 3), (0, 4)),
    "clique4": ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)),
}


class ContactGroupingReferenceTests(unittest.TestCase):
    def test_canonical_edges_ignore_input_order_direction_and_duplicates(self):
        source = ((3, 1), (0, 2), (1, 3), (2, 0), (2, 3))
        expected = ((0, 2), (1, 3), (2, 3))
        self.assertEqual(canonical_edges(source, 3), expected)
        self.assertEqual(canonical_edges(reversed(source), 3), expected)

    def test_capacity_overflow_counts_unique_canonical_edges(self):
        self.assertEqual(canonical_edges(((1, 0), (0, 1)), 1), ((0, 1),))
        with self.assertRaisesRegex(CapacityOverflow, "2 canonical edges exceed capacity 1"):
            canonical_edges(((0, 1), (1, 2), (1, 0)), 1)

    def test_graph_fixture_colorings_are_deterministic_and_valid(self):
        expected_counts = {"empty": 0, "disconnected": 2, "path4": 2,
                           "star4": 4, "clique4": 3}
        for name, raw_edges in FIXTURES.items():
            with self.subTest(graph=name):
                edges = canonical_edges(raw_edges, len(raw_edges))
                colors = greedy_color(edges)
                self.assertEqual(len(colors), expected_counts[name])
                self.assertEqual(colors, greedy_color(reversed(edges)))
                assert_valid_coloring(edges, colors)

    def test_invalid_edges_rejected_before_capacity_check(self):
        for edges in (((2, 2),), ((-1, 0),), ((0, 1, 2),)):
            with self.subTest(edges=edges), self.assertRaises((ValueError, TypeError)):
                canonical_edges(edges, 0)
        with self.assertRaisesRegex(ValueError, "capacity"):
            canonical_edges((), -1)


if __name__ == "__main__":
    unittest.main()
