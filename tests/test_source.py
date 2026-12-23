import json

from kagglediff.source import code_lines, diff_source


def notebook(*cells):
    return json.dumps({"cells": [{"cell_type": kind, "source": source} for kind, source in cells]})


def test_only_code_cells_are_read():
    source = notebook(("markdown", "# Title"), ("code", ["a = 1\n", "b = 2"]), ("code", "c = 3"))
    assert code_lines(source) == ["a = 1", "b = 2", "c = 3"]


def test_scripts_are_read_as_they_are():
    assert code_lines("a = 1\nb = 2\n") == ["a = 1", "b = 2"]
    assert code_lines("42") == ["42"]


def test_diff_counts_changed_lines():
    a = notebook(("code", "seed = 42\nloss = 'sigmoid'\ntrain()"))
    b = notebook(("markdown", "notes"), ("code", "seed = 42\nloss = 'softmax'\ntrain()"))
    diff = diff_source(a, b)
    assert (diff.added, diff.removed) == (1, 1)
    assert diff.lines[1:] == [" seed = 42", "-loss = 'sigmoid'", "+loss = 'softmax'", " train()"]


def test_lines_starting_with_plus_or_minus_are_counted():
    diff = diff_source("--x\n", "++y\n")
    assert (diff.added, diff.removed) == (1, 1)


def test_same_code_gives_an_empty_diff():
    assert diff_source("a = 1", "a = 1  ").lines == []
