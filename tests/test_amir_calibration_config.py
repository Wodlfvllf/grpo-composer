from __future__ import annotations

from pathlib import Path

import sys


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import training_runner as tr
import prepare_dataset as pd


def test_read_yaml_amir_calibration(tmp_path: Path) -> None:
    config_path = tmp_path / "amir.yaml"
    config_path.write_text(
        "custom_reward_function:\n"
        "  reward_kwargs:\n"
        "    calibration: true\n",
        encoding="utf-8",
    )

    assert tr._read_yaml_amir_calibration(config_path) is True


def test_extra_override_amir_calibration_wins() -> None:
    assert (
        tr._extra_override_amir_calibration(
            "++custom_reward_function.reward_kwargs.calibration=calibrated"
        )
        is True
    )
    assert (
        tr._extra_override_amir_calibration(
            "++custom_reward_function.reward_kwargs.calibration=base"
        )
        is False
    )


def test_amir_system_prompt_switches_between_base_and_calibrated() -> None:
    base_prompt = pd._amir_xml_system_prompt(calibration=False)
    calibrated_prompt = pd._amir_xml_system_prompt(calibration=True)

    assert "<answer> final answer here </answer>" in base_prompt
    assert "<analysis>" not in base_prompt
    assert "<confidence>" not in base_prompt

    assert "<answer> \\boxed{{final answer here}} </answer>" in calibrated_prompt
    assert "<analysis> analysis about confidence and uncertainty here </analysis>" in calibrated_prompt
    assert "<confidence> confidence level here" in calibrated_prompt