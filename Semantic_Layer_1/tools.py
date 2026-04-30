"""Qualitative tools for semantic analysis of financial datasets."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Annotated

from langchain_core.tools import InjectedToolArg, tool


def _resolve_path(path: str) -> Path:
    dataset_path = Path(path).expanduser()
    return dataset_path
    if not dataset_path.is_absolute():
        dataset_path = Path.cwd() / dataset_path
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    return dataset_path


def _read_rows(path: str, limit: int | None = None) -> tuple[list[str], list[dict[str, str]]]:
    dataset_path = _resolve_path(path)
    with dataset_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows: list[dict[str, str]] = []
        for row in reader:
            rows.append({key: (value or "").strip() for key, value in row.items()})
            if limit is not None and len(rows) >= limit:
                break
        return list(reader.fieldnames or []), rows


def _format_row(row: dict[str, str], columns: list[str]) -> str:
    return "; ".join(f"{column}={row.get(column, '')}" for column in columns if column in row)


@tool(parse_docstring=True)
def inspect_financial_dataset(
    path: str,
    sample_rows: Annotated[int, InjectedToolArg] = 5,
) -> str:
    """Inspect a financial dataset as semantic material, not as a statistical profile.

    Args:
        path: Path to a CSV file.
        sample_rows: Number of example rows to include.

    Returns:
        A column inventory and representative rows for semantic interpretation.
    """
    columns, rows = _read_rows(path, limit=sample_rows)
    row_text = "\n".join(
        f"{index + 1}. {_format_row(row, columns)}" for index, row in enumerate(rows)
    )
    return f"""Dataset: {_resolve_path(path)}

Columns:
{", ".join(columns)}

Representative rows:
{row_text}

Interpretation prompt:
- Infer what each column probably means in the financial workflow.
- Identify entities, roles, process markers, money/exposure fields, and narrative notes.
- Avoid null, anomaly, and generic statistics profiling."""


@tool(parse_docstring=True)
def semantic_column_examples(
    path: str,
    columns: list[str],
    focus: str = "",
    max_examples: Annotated[int, InjectedToolArg] = 8,
) -> str:
    """Return example rows for a chosen set of columns so the agent can infer meaning.

    Args:
        path: Path to a CSV file.
        columns: Columns to inspect together.
        focus: Optional semantic question to keep in mind.
        max_examples: Maximum examples to return.

    Returns:
        A compact set of examples using only the requested columns.
    """
    all_columns, rows = _read_rows(path)
    selected = [column for column in columns if column in all_columns]
    if not selected:
        return f"No requested columns were found. Available columns: {', '.join(all_columns)}"

    seen: set[str] = set()
    examples: list[str] = []
    for row in rows:
        text = _format_row(row, selected)
        if text in seen:
            continue
        seen.add(text)
        examples.append(f"{len(examples) + 1}. {text}")
        if len(examples) >= max_examples:
            break

    focus_text = f"\nFocus question: {focus}" if focus else ""
    return f"""Semantic examples for columns: {", ".join(selected)}{focus_text}

{chr(10).join(examples)}

Use these examples to infer business meaning, entity roles, and likely workflow semantics."""


@tool(parse_docstring=True)
def trace_entity_relationship(
    path: str,
    source_column: str,
    target_column: str,
    context_columns: list[str] | None = None,
    max_examples: Annotated[int, InjectedToolArg] = 10,
) -> str:
    """Trace how two entity columns relate through concrete financial examples.

    Args:
        path: Path to a CSV file.
        source_column: First entity column, such as client_name.
        target_column: Second entity column, such as agent_name.
        context_columns: Extra columns that explain the relationship.
        max_examples: Maximum examples to return.

    Returns:
        Relationship examples grouped by source-target pairing.
    """
    all_columns, rows = _read_rows(path)
    context_columns = context_columns or []
    missing = [
        column
        for column in [source_column, target_column, *context_columns]
        if column not in all_columns
    ]
    if missing:
        return f"Missing columns: {', '.join(missing)}. Available columns: {', '.join(all_columns)}"

    pair_examples: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        pair = (row[source_column], row[target_column])
        if len(pair_examples[pair]) < 2:
            pair_examples[pair].append(row)

    lines: list[str] = []
    for (source, target), pair_rows in pair_examples.items():
        lines.append(f"## {source_column}={source} -> {target_column}={target}")
        for row in pair_rows:
            columns = [source_column, target_column, *context_columns]
            lines.append(f"- {_format_row(row, columns)}")
        if len(lines) >= max_examples * 3:
            break

    return f"""Relationship trace: {source_column} to {target_column}

{chr(10).join(lines)}

Interpretation guidance:
- Explain whether this looks like coverage, assignment, execution, financing, advisory, or operational control.
- Use the context columns to distinguish similar-looking pairings.
- Prefer concrete examples over aggregate claims."""


@tool(parse_docstring=True)
def semantic_think(reflection: str) -> str:
    """Record advanced semantic reasoning before continuing analysis.

    Use after each major dataset inspection or relationship trace.

    Args:
        reflection: Detailed reflection covering meaning, evidence, uncertainty, and next step.

    Returns:
        Confirmation that semantic reflection was recorded.
    """
    return f"Semantic reflection recorded: {reflection}"


@tool(parse_docstring=True)
def hypothesis_board(
    working_hypothesis: str,
    supporting_examples: list[str],
    contradicting_or_ambiguous_examples: list[str],
    next_probe: str,
) -> str:
    """Track a semantic hypothesis and what evidence would clarify it.

    Args:
        working_hypothesis: Current interpretation of the dataset or column relationship.
        supporting_examples: Concrete row-level evidence supporting the hypothesis.
        contradicting_or_ambiguous_examples: Evidence that complicates the hypothesis.
        next_probe: Next tool call or analysis needed.

    Returns:
        A structured hypothesis checkpoint.
    """
    return f"""Hypothesis checkpoint recorded.

Working hypothesis:
{working_hypothesis}

Supporting examples:
{chr(10).join(f"- {item}" for item in supporting_examples)}

Contradictions or ambiguities:
{chr(10).join(f"- {item}" for item in contradicting_or_ambiguous_examples)}

Next probe:
{next_probe}"""


@tool(parse_docstring=True)
def meaning_gap_check(
    known_meanings: list[str],
    unresolved_questions: list[str],
    final_layer_risk: str,
) -> str:
    """Check whether the semantic layer has enough context to be useful.

    Args:
        known_meanings: Meanings that appear sufficiently supported by examples.
        unresolved_questions: Questions still unclear from the dataset.
        final_layer_risk: What would be misleading if the agent finalized too soon.

    Returns:
        A semantic gap assessment.
    """
    return f"""Meaning gap assessment recorded.

Known meanings:
{chr(10).join(f"- {item}" for item in known_meanings)}

Unresolved questions:
{chr(10).join(f"- {item}" for item in unresolved_questions)}

Risk if finalized too soon:
{final_layer_risk}"""


@tool(parse_docstring=True)
def semantic_layer_quality_gate(
    proposed_meanings: list[str],
    example_backing: list[str],
    assumptions: list[str],
    weak_spots: list[str],
    decision: str,
) -> str:
    """Challenge a semantic layer draft before it is finalized.

    Args:
        proposed_meanings: Important meanings the agent plans to publish.
        example_backing: Concrete examples supporting those meanings.
        assumptions: Interpretations that are plausible but not proven.
        weak_spots: Places where a data owner should clarify terminology or intent.
        decision: Whether to finalize, inspect more examples, or narrow claims.

    Returns:
        A quality-gate record for semantic-layer finalization.
    """
    return f"""Semantic layer quality gate recorded.

Proposed meanings:
{chr(10).join(f"- {item}" for item in proposed_meanings)}

Example backing:
{chr(10).join(f"- {item}" for item in example_backing)}

Assumptions:
{chr(10).join(f"- {item}" for item in assumptions)}

Weak spots:
{chr(10).join(f"- {item}" for item in weak_spots)}

Decision:
{decision}"""
