"""Numbers quoted in the documents must be the ones in the result files."""

import json
from pathlib import Path

import pytest

from uz import summary

ROOT = Path(__file__).resolve().parents[1]
S = summary.build(str(ROOT / "results"))


def pct(v: float) -> str:
    return f"{100 * v:.1f}%"


def headline(key: str, ci: bool = False) -> list[str]:
    run = S[key]
    out = [f"{run['rows']:,}", *map(pct, run["vs_strongest"]), *map(pct, run["vs_rule"])]
    if ci:
        out += [f"({100 * lo:.1f}-{100 * hi:.1f})" for lo, hi in run["vs_strongest_ci"]]
    return out


def shelf(key: str, fills=(0, 1)) -> list[str]:
    return [pct(S[key]["shelf"][life][i]) for life in "123" for i in fills]


def observed() -> list[str]:
    seen = S["official"]["observed"]
    return [f"{seen['rows']:,}", *map(pct, seen["vs_strongest"])]


def blind() -> list[str]:
    return [pct(v) for v in S["ablation"]["vs_blind"] if v is not None]


QUOTED = {
    "README.md": [
        *headline("official", ci=True),
        *headline("holdout", ci=True),
        *headline("new_store", ci=True),
        *shelf("official"),
        *shelf("holdout"),
        *observed(),
        *blind(),
        pct(S["official"]["unrecoverable_day_share"]),
    ],
    "SUBMISSION.md": [
        *headline("official"),
        *headline("holdout"),
        *headline("new_store"),
        *shelf("official", fills=(0,))[1:],
        *observed()[1:],
        *blind()[:1],
    ],
    "JUDGES.md": [
        *headline("official"),
        *map(pct, S["new_store"]["vs_strongest"]),
        *observed()[1:],
        *blind()[:1],
        pct(S["official"]["unrecoverable_day_share"]),
    ],
}


@pytest.mark.parametrize("doc", QUOTED)
def test_document_quotes_current_results(doc):
    text = (ROOT / doc).read_text()
    missing = [q for q in QUOTED[doc] if q not in text]
    assert not missing, f"{doc} is out of date, it lacks: {missing}"


def test_documents_name_the_strongest_baseline():
    """The README says which rule was hardest to beat; it must be the one the runs found."""
    names = {s for key in ("official", "holdout", "new_store") for s in S[key]["strongest"]}
    text = (ROOT / "README.md").read_text()
    assert all(f"`{name}`" in text for name in names), names


def test_web_page_data_is_current():
    assert json.loads((ROOT / "docs" / "data" / "results.json").read_text()) == S


def test_video_script_matches_what_the_film_script_generates():
    """video/script.md lists the narration; every line must be in the last filmed set."""
    filmed = ROOT / "video" / "out" / "narration.json"
    if not filmed.exists():
        pytest.skip("the video has not been filmed in this checkout")
    text = (ROOT / "video" / "script.md").read_text()
    for name, line in json.loads(filmed.read_text()).items():
        assert f"| {name} | {line} |" in text, name


@pytest.mark.skipif("pilot" not in S, reason="no pilot simulation in results/")
def test_pilot_numbers_match_the_simulation():
    p = S["pilot"]
    n1, n2 = p["ma7"]["stores"], p["ma7_safety_recovered"]["stores"]
    pilot = (ROOT / "PILOT.md").read_text()
    assert f"**{n1} stores**" in pilot and f"**{n2} stores**" in pilot
    assert f"{100 * p['fill']:.1f}%" in pilot
    for doc in ("README.md", "JUDGES.md", "SUBMISSION.md"):
        text = " ".join((ROOT / doc).read_text().split())
        assert f"needs {n1} stores for one week" in text, doc
        assert f"and {n2} stores against the strongest rule" in text, doc
