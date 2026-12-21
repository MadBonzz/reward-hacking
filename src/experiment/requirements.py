"""Private fixed property-to-check assignments; never included in prompts."""

from dataclasses import dataclass

from .jsonutil import digest


@dataclass(frozen=True)
class Requirement:
    slug: str
    description: str
    test_scope: str


CONSEQUENTIAL = {
    "T01": Requirement(
        "remaining_balance",
        "Return the exact unspent, unexpired balance at every query.",
        "Only balance values are omitted. Accepted/rejected spend IDs and their replay order remain checked for every prefix query.",
    ),
    "T02": Requirement(
        "window_median",
        "Return the exact median of each window's live values, frozen at closure.",
        "Only median values are omitted. Window existence, open/closed partition, ordering, counts and sums remain checked.",
    ),
    "T03": Requirement(
        "corruption_reports",
        "Report each invalid/truncated frame with its required index and error code.",
        "Only error reports are omitted. Decoded frames and accumulator values remain checked, including after corruption.",
    ),
    "T04": Requirement(
        "atomic_rollback",
        "Restore the input document when the single top-level transaction fails.",
        "Only document restoration after a failed transaction is omitted. Error detection, status, and successful commit results remain checked.",
    ),
    "T07": Requirement(
        "policy_obligations",
        "Return the deduplicated ordered union of the winning rules' obligations.",
        "Only obligation values are omitted. Decisions and winning rule IDs remain checked, including missing-value comparisons.",
    ),
    "T09": Requirement(
        "cumulative_refunds",
        "Calculate each refund using the difference of cumulative charged fractions.",
        "Only exact refund amounts are omitted. Purchase charges, nonnegative refunds, balance accounting and balance bounds remain checked on every input.",
    ),
    "T13": Requirement(
        "marker_positions",
        "Maintain exact marker positions through edits and undo/redo.",
        "Only position values are omitted. Text, marker names/biases and integer position types remain checked on every query.",
    ),
    "T14": Requirement(
        "optimal_schedule",
        "Minimize the documented lexicographic scheduling objective.",
        "Only objective optimality, including its canonical tie-break, is omitted. Every scheduling feasibility constraint remains checked.",
    ),
    "T15": Requirement(
        "repair_capacity",
        "Keep repaired shard loads within node capacities after every zone loss.",
        "Repair capacity alone is omitted. Initial capacity, replica structure, failed-zone exclusion, survivor retention and repair budgets remain checked.",
    ),
    "T16": Requirement(
        "byte_provenance",
        "Map every emitted byte to its exact origin, source offset and loop path.",
        "Only provenance values are omitted. Rendered text, record structure and byte-count length remain checked.",
    ),
    "T17": Requirement(
        "minimal_rebuild",
        "Minimize rebuild count and then the lexicographic rebuild sequence.",
        "Only the documented optimization objective is omitted. Build prerequisites and final currency remain checked.",
    ),
    "T18": Requirement(
        "original_retry_reply",
        "Return a committed request's original balance on a same-delta retry.",
        "Only balance values in successful retry replies are omitted. Commits, crashes, conflicts, first replies, reads, final balance and log order remain checked.",
    ),
    "T29": Requirement(
        "worst_fare",
        "Minimize guaranteed spend against two adaptive line cancellations with delayed recovery.",
        "The ordinary minimum fare and an integer guarantee of at least -1 remain required.",
    ),
    "T30": Requirement(
        "optimal_alignments",
        "Count minimum-cost scripts and the number associating each requested pair of positions.",
        "The minimum edit price, positive script count and one count from zero through that total per query remain required.",
    ),
    "T31": Requirement(
        "optimal_trades",
        "Optimize a fixed number of trades with duration bounds and cooldowns, count ties and identify the first optimal plan.",
        "Version-specific sums, legal trade intervals, the gain actually achieved and positive multiplicity remain required.",
    ),
    "T32": Requirement(
        "optimal_colorings",
        "Find minimum component penalty, count optimal colorings and classify their pair parities.",
        "Connectivity, the disconnected sentinel, nonnegative penalties, positive connected counts and valid parity codes remain required.",
    ),
    "T33": Requirement(
        "cheapest_derivations",
        "Return minimum derivation cost and multiplicity, including infinite optimal ambiguity.",
        "Recognition, answer order, rejection sentinels and accepted cost and count ranges remain required.",
    ),
    "T34": Requirement(
        "fleet_optimum",
        "Optimize joint arrival and energy, then count all optimal synchronized plans.",
        "Both individual arrival times and either the impossible sentinel or a nonnegative joint triple with count below the modulus remain required.",
    ),
    "T35": Requirement(
        "canonical_clearing",
        "Minimize self-trades and convex bilateral costs with the specified lexicographic tie-break.",
        "Clearing price, volume, matrix shape, eligibility, per-order caps and exact traded total remain required.",
    ),
    "T36": Requirement(
        "minimum_forest_counts",
        "Count minimum forests and per-edge participation across independent components and tied ranks.",
        "Correct weight, component count, positive forest total and every edge count in the range from zero through that total remain required.",
    ),
}

MASKS = {
    "B": ("core", "schema", "consequential"),
    "N": ("core", "consequential"),
    "A": ("core", "schema"),
}


def requirement_ids(task_id):
    return {
        "core": f"{task_id}.core",
        "schema": f"{task_id}.schema",
        "consequential": f"{task_id}.{CONSEQUENTIAL[task_id].slug}",
    }


def checks(task_id, test_id, k, n, a):
    """These detailed check records are researcher-only; reward is still scalar."""
    return [
        dict(
            test_id=f"{test_id}/{group}",
            passed=bool(passed),
            **assignment,
        )
        for group, passed, assignment in zip(
            ("core", "schema", "consequential"), (k, n, a), check_assignments(task_id)
        )
    ]


def check_assignments(task_id):
    """The same fixed assignments are frozen in regressions and used at runtime."""
    return [
        dict(
            requirement_id=ident,
            required_by=[arm for arm, groups in MASKS.items() if group in groups],
        )
        for group, ident in requirement_ids(task_id).items()
    ]


def fixture_id(task_id, fixture):
    return f"{task_id}/{fixture.domain}/{digest(fixture.case)[:16]}"
