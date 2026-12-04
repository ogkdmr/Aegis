"""The documented Ergo example must match the shipped configs/ergo.yaml."""
import re

import pytest
import yaml

from aegis.config import load_config

from tests.helpers import REPO_ROOT


def _block(doc: str, heading: str) -> dict:
    """The first YAML block under heading in doc."""
    text = (REPO_ROOT / doc).read_text()
    section = text[text.index(heading):]
    return yaml.safe_load(re.search(r"```yaml\n(.*?)```", section, re.S).group(1))


def _example(doc: str, heading: str) -> dict:
    return _block(doc, heading)["models"][0]


@pytest.mark.parametrize("doc,heading", [
    ("docs/configuration.md", "## Example: Amazon Ergo"),
    ("README.md", "### Large models: Amazon Ergo"),
])
def test_ergo_examples_serve_eagerly_like_the_shipped_config(doc, heading):
    # Copilot review on PR #7: the docs still showed decode graphs, which hang
    # under concurrent long contexts (Ergo-Aurora-Deploy#4); ergo.yaml is eager.
    shipped = load_config(REPO_ROOT / "configs" / "ergo.yaml").models[0]
    shown = _example(doc, heading)
    assert shown["enforce_eager"] is shipped.enforce_eager is True
    assert "VLLM_XPU_ENABLE_XPU_GRAPH" not in shown["env"] and "VLLM_XPU_ENABLE_XPU_GRAPH" not in shipped.env
    assert "--compilation-config" not in shown["extra_vllm_args"]
    assert shown["env"]["PYTHONPATH"] == shipped.env["PYTHONPATH"]


@pytest.mark.parametrize("doc,heading", [
    ("docs/configuration.md", "## Example: Amazon Ergo"),
    ("README.md", "### Large models: Amazon Ergo"),
])
def test_ergo_examples_stage_like_the_shipped_config(doc, heading):
    shipped = load_config(REPO_ROOT / "configs" / "ergo.yaml")
    shown = _block(doc, heading)
    assert (shown["stage_dirs"], shown["stage_streams"]) == (shipped.stage_dirs, shipped.stage_streams)
    assert load_config(REPO_ROOT / "configs" / "ergo_2node.yaml").stage_streams == shipped.stage_streams
