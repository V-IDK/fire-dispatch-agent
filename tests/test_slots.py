"""Unit tests for 23-slot domain definitions and anti-hallucination red lines."""

from __future__ import annotations

from fire_dispatch_agent.admission.slots import load_field_definitions, validate_slot_redlines


def test_field_definitions_contains_exact_23_slots() -> None:
    rules = load_field_definitions()
    assert len(rules) == 23
    expected = {
        "event_type",
        "incident_address",
        "caller_location",
        "reference_location",
        "observed_phenomenon",
        "building_total_floors",
        "incident_floor",
        "person_floor",
        "trapped_status",
        "trapped_count",
        "inside_count",
        "evacuated_count",
        "rescued_count",
        "civilian_injured_count",
        "civilian_dead_count",
        "team_injured_count",
        "team_dead_count",
        "injury_description",
        "evacuation_status",
        "hazard_material",
        "access_condition",
        "fire_cause",
        "building_structure",
    }
    assert set(rules) == expected


def test_null_not_equal_zero_red_line() -> None:
    # Writing 0 when source does not state zero/none must fail
    violations = validate_slot_redlines(
        "trapped_count",
        subject_type="trapped_person",
        normalized_value=0,
        quotes=["三栋五楼窗口在冒烟，赶紧来吧"],
    )
    assert "unfounded_zero_count" in violations

    # Writing 0 when caller explicitly says "没有人被困" is allowed
    ok = validate_slot_redlines(
        "trapped_count",
        subject_type="trapped_person",
        normalized_value=0,
        quotes=["家里人都出来了，没有人被困"],
    )
    assert ok == []

    # explicit_unknown with value 0 is forbidden
    unk_violations = validate_slot_redlines(
        "civilian_injured_count",
        subject_type="civilian",
        normalized_value=0,
        epistemic="explicit_unknown",
        quotes=["不清楚有没有人受伤"],
    )
    assert "explicit_unknown_has_value" in unk_violations


def test_smoke_does_not_imply_confirmed_fire() -> None:
    violations = validate_slot_redlines(
        "event_type",
        subject_type="event",
        normalized_value="已确认火灾",
        quotes=["三栋五楼一直在冒浓烟，闻到焦糊味"],
    )
    assert "inferred_confirmed_fire_from_smoke" in violations

    ok = validate_slot_redlines(
        "event_type",
        subject_type="event",
        normalized_value="已确认火灾",
        quotes=["三栋五楼窗户窜出明火，着火了"],
    )
    assert ok == []


def test_double_negation_and_civilian_team_separation_and_instruction_guards() -> None:
    # Double negation on trapped_status
    dbl = validate_slot_redlines(
        "trapped_status",
        subject_type="trapped_person",
        normalized_value=False,
        polarity="negative",
        quotes=["没有人被困"],
    )
    assert "double_negation_polarity" in dbl

    # Civilian vs response team separation
    mix1 = validate_slot_redlines(
        "civilian_injured_count",
        subject_type="response_team",
        normalized_value=1,
        quotes=["一名消防员手臂擦伤"],
    )
    assert "civilian_team_casualty_mix" in mix1

    mix2 = validate_slot_redlines(
        "team_injured_count",
        subject_type="civilian",
        normalized_value=2,
        quotes=["两名群众吸入浓烟不适"],
    )
    assert "civilian_team_casualty_mix" in mix2

    # Instruction cannot be treated as completed evacuation
    instr = validate_slot_redlines(
        "evacuation_status",
        subject_type="civilian",
        normalized_value="已疏散",
        speech_act="instruction",
        quotes=["你赶紧带着家里人从楼梯往下撤离"],
    )
    assert "instruction_treated_as_completed_evacuation" in instr


def test_integer_bounds_range_and_basement_floors() -> None:
    # Negative incident_floor allowed for basements
    basement_ok = validate_slot_redlines(
        "incident_floor",
        subject_type="incident_building",
        normalized_value=-2,
        quotes=["地下二层车库冒烟"],
    )
    assert basement_ok == []

    # Boolean is NOT an integer
    bool_bad = validate_slot_redlines(
        "trapped_count",
        subject_type="trapped_person",
        normalized_value=True,
        quotes=["有人被困"],
    )
    assert "slot_value_type_mismatch" in bool_bad

    # Inverted range rejected
    range_bad = validate_slot_redlines(
        "trapped_count",
        subject_type="trapped_person",
        normalized_value={"kind": "range", "min": 5, "max": 2, "unit": "person"},
        quotes=["大概两到五个人"],
    )
    assert "slot_range_inverted" in range_bad
