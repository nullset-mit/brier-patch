"""The README's published numbers, read from the committed report CSVs (CPU, no runs).

Each test is one row of REFACTOR_PLAN.md's "How we know it worked": a redraw must give
these values, and a recompute (--from-logs) must give the same CSVs within tolerance.
"""
import csv
from pathlib import Path

import pytest
import torch

from analysis import compare_readouts, option_losses, reasoning_runs
from analysis.order_report import Screen
from scoring import losses

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def rows(name):
    with (REPORTS / name).open() as f:
        return list(csv.DictReader(f))


def test_elicitation_winners():
    found = compare_readouts.sft_only([r for r in rows("elicitation.csv") if compare_readouts.included(r["model"])])
    assert len({r["model"] for r in found}) == 40
    option = [r for r in found if r["method"] == "option"]
    assert len(option) == 40
    assert min(float(r["log_loss"]) for r in option) == pytest.approx(.753, abs=5e-4)
    assert max(float(r["accuracy"]) for r in option) == pytest.approx(.682)
    assert min(float(r["rps"]) for r in option) == pytest.approx(.255, abs=5e-4)
    for metric, best in (("log_loss", min), ("rps", min), ("accuracy", max)):   # option wins every cell
        winner = best(found, key=lambda r: float(r[metric]))
        assert winner["method"] == "option", metric


def test_option_losses():
    found = {r["loss"]: r for r in rows("judge_option_losses.csv")}
    assert list(found) == [name for name, *_ in option_losses.RECIPES]
    assert float(found["RIGN"]["raw"]) == pytest.approx(.772, abs=5e-4)
    assert float(found["RPS"]["ts"]) == pytest.approx(.768, abs=5e-4)
    assert min(found, key=lambda k: float(found[k]["raw"])) == "RIGN"
    # Level 2 of 0-3: the thermometer targets for Y <= 0, Y <= 1, Y <= 2.
    assert torch.eye(4)[2].cumsum(0)[:-1].tolist() == [0, 0, 1]
    logits = torch.tensor([0.1, -0.3, 0.8, 0.2])
    p = logits.softmax(0)
    cdf = p.cumsum(0)[:-1]
    by_hand = -(torch.log(1 - cdf[:2]).sum() + torch.log(cdf[2]))
    assert losses.option_loss(logits, 2, "thermometer_log").item() == pytest.approx(by_hand.item(), rel=1e-6)


@pytest.fixture(scope="module")
def screen():
    return Screen()


def test_reasoning_start_and_sft(screen):
    assert screen.start_value["rationale"] == pytest.approx(.824, abs=5e-4)
    assert screen.start_value["option"] == pytest.approx(.704, abs=5e-4)
    assert screen.value("sft-shuffle@614", 300, "option") == pytest.approx(.680, abs=5e-4)
    for line in rows("reasoning_checks.csv"):   # four draws per pair at every 300-step check
        if line["key"].endswith("@300") and line["readout"] == "rationale":
            assert line["draws"] == "4" and line["pairs"] == "279"


@pytest.mark.parametrize("key, after, direct", [("terrapost50-shuffle@300", .679, .676),
                                                ("terra100-shuffle@300", .765, .736)])
def test_terra(screen, key, after, direct):
    assert screen.value(key, 300, "rationale") == pytest.approx(after, abs=5e-4)
    assert screen.value(key, 300, "option") == pytest.approx(direct, abs=5e-4)


def test_shares_against_sft(screen):
    raw = [r for r in rows("reasoning_comparisons.csv") if r["comparison"] == "vs_sft"
           and r["readout"] == "rationale" and r["scaling"] == "none"]
    assert len(raw) == 19
    assert {(r["baseline"], r["baseline_step"]) for r in raw} == {("sft-shuffle@614", "300")}
    found = screen.change("correct90-shuffle@300", "rign", "rationale", "vs_sft", "none")
    assert found == pytest.approx((-.056, -.109, -.010), abs=5e-4)
    # The historical caveat: SFT's first 300 steps shared 1,148 of 2,400 training pairs with PRDO.
    prdo = next(r for r in raw if r["key"] == "sampled-shuffle@300")
    assert (prdo["train_pairs"], prdo["shared_train_pairs"]) == ("2400", "1148")


def test_the_selection_pins_every_published_run():
    arms = reasoning_runs.selection()
    assert len(arms) == 64 and all(a.start for a in arms)
    keys = {a.key for a in arms}
    checked = {r["key"] for r in rows("reasoning_checks.csv")} - {"start"}
    assert keys == checked


def test_figure_layout_comes_from_roles_and_recipes(screen):
    from analysis import order_report
    rows = order_report.order_cells(screen)
    assert [r["label"] for r in rows] == ["RPS 90%", "RPS 50%", "PRDO", "SFT, no rationale"]
    assert rows[1]["random"] == ["rps50-shuffle", "rps50-shuffle@s1"]
    assert set(rows[1]["orders"]) == {"curriculum", "reverse", "spread", "spreadrev"}
    assert rows[3]["kind"] == "option" and len(rows[3]["orders"]) == 6
    sweeps = order_report.share_sweeps(screen, ("accuracy", "rign", "rps"))
    assert [x for x, _ in sweeps["rps"]] == [0, 10, 50, 90, 100]
    for _, key in sweeps["rps"]:   # the gradient-mix figure's two readouts, raw and scaled
        for kind in ("rationale", "option"):
            screen.change(key, "rign", kind, "from_start_scaled", "run")
    cells = {(p["row"], p["column"]): p["key"] for p in order_report.grid_points(screen)}
    assert cells[2, 0] == "correct50-shuffle@300" and cells[5, 1] == "terra100-shuffle@300" and len(cells) == 10


def edited(tmp_path, change_checks=None, change_comparisons=None):
    """Copies of the two report CSVs, each row passed through the given edits."""
    out = []
    for name, edit in (("reasoning_checks.csv", change_checks), ("reasoning_comparisons.csv", change_comparisons)):
        found = [edit(dict(r)) if edit else r for r in rows(name)]
        found = [r for r in found if r is not None]
        with (tmp_path / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=found[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(found)
        out.append(tmp_path / name)
    return Screen(*out)


def test_removing_the_grid_role_changes_only_the_grid(tmp_path, screen):
    from analysis import order_report

    def drop(row):
        if row["key"] == "rps50-shuffle@300":
            row["roles"] = " ".join(r for r in row["roles"].split() if r != "grid")
        return row

    other = edited(tmp_path, drop)
    before = {(p["key"], p["kind"]): p for p in order_report.grid_points(screen)}
    after = {(p["key"], p["kind"]): p for p in order_report.grid_points(other)}
    assert set(before) - set(after) == {("rps50-shuffle@300", "rationale"), ("rps50-shuffle@300", "option")}
    assert all(after[k] == before[k] for k in after)
    assert order_report.share_sweeps(other, ("accuracy", "rign", "rps")) == \
        order_report.share_sweeps(screen, ("accuracy", "rign", "rps"))
    assert order_report.order_cells(other) == order_report.order_cells(screen)


def test_a_run_is_placed_by_its_recipe_not_its_name(tmp_path, screen):
    from analysis import order_report

    def rename(row):
        for column in ("key", "baseline"):
            if row.get(column) == "rps50-shuffle@300":
                row[column] = "banana"
        return row

    other = edited(tmp_path, rename, rename)
    cells = {(p["row"], p["column"]): p["key"] for p in order_report.grid_points(other)}
    assert cells[4, 0] == "banana"
    assert dict(order_report.share_sweeps(other, ("accuracy", "rign", "rps"))["rps"])[50] == "banana"


def test_a_point_and_its_interval_come_from_one_check(tmp_path):
    def move(row):   # a comparison made at another check than the selected one
        if row["key"] == "rps50-shuffle@300":
            row["step"] = "200"
        return row

    with pytest.raises(ValueError, match="not its selected check"):
        edited(tmp_path, None, move)

    def ambiguous(row):   # a second run in the same grid cell
        if row["key"] == "rign50-shuffle@300":
            row["rationale_reward"], row["rationale_share"] = "rps", "0.5"
        return row

    from analysis import order_report
    with pytest.raises(ValueError, match="share a cell"):
        order_report.grid_points(edited(tmp_path, ambiguous))


@pytest.mark.skipif(not reasoning_runs.RUNS.exists(), reason="needs the run archive")
def test_moving_the_baseline_and_a_grid_check_to_step_200(tmp_path):
    """One edit to the selection moves every point, interval and label that uses it."""
    from analysis import order_report, reasoning_compare
    from analysis.reasoning_runs import Arm

    arms = [Arm("20261222-012251", "sft-shuffle", 0, 614, 200, True, {"sft_baseline", "grid"}),
            Arm("20261222-012331", "rps50-shuffle", 0, 300, 200, True, {"vs_sft", "grid"})]
    checks, comparisons = tmp_path / "checks.csv", tmp_path / "comparisons.csv"
    reasoning_compare.main(arms, checks, comparisons)
    screen = Screen(checks, comparisons)
    saved = {(r["comparison"], r["key"], r["readout"], r["scaling"]): r
             for r in csv.DictReader(comparisons.open()) if r["metric"] == "rign"}
    assert {(r["baseline"], r["baseline_step"], r["step"]) for k, r in saved.items() if k[0] == "vs_sft"} == \
        {("sft-shuffle@614", "200", "200")}
    by_step = {(r["key"], int(r["step"]), r["readout"]): float(r["rign"]) for r in csv.DictReader(checks.open())}
    for point in order_report.grid_points(screen):
        assert point["step"] == 200
        assert point["value"] == by_step[point["key"], 200, point["kind"]]
        row = saved["from_start", point["key"], point["kind"], "none"]
        assert (point["change"], point["lo"], point["hi"]) == tuple(float(row[c]) for c in ("estimate", "lo", "hi"))
