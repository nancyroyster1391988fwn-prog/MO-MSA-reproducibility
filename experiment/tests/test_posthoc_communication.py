import gzip
import importlib.util
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / "prepare_posthoc_communication.py"
SPEC = importlib.util.spec_from_file_location("prepare_posthoc_communication", MODULE_PATH)
PREPARE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREPARE)


def write_stackexchange(path, offset):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for event in range(240):
            source = event % 40
            target = (source + 1 + (event // 40) % 3) % 40
            stream.write(f"{source + offset} {target + offset} {1000 + event}\n")


def write_reddit(path):
    start = datetime(2020, 1, 1)
    with path.open("w", encoding="utf-8") as stream:
        stream.write("SOURCE_SUBREDDIT\tTARGET_SUBREDDIT\tPOST_ID\tTIMESTAMP\tLINK_SENTIMENT\tPROPERTIES\n")
        for event in range(240):
            source = f"r{event % 40}"
            target = f"r{(event % 40 + 1 + (event // 40) % 3) % 40}"
            stamp = (start + timedelta(seconds=event)).isoformat(sep=" ")
            stream.write(f"{source}\t{target}\tp{event}\t{stamp}\t{1 if event % 2 else -1}\t0.0\n")


def test_prepare_posthoc_communication_inputs(tmp_path):
    raw = tmp_path / "raw"
    out = tmp_path / "out"
    raw.mkdir()
    write_stackexchange(raw / "sx-askubuntu.txt.gz", 0)
    write_stackexchange(raw / "sx-superuser.txt.gz", 100)
    write_reddit(raw / "soc-redditHyperlinks-body.tsv")

    datasets = PREPARE.prepare_all(
        raw, out, prefix_fraction=0.2, max_nodes=30,
        separate_communities=3, louvain_seed=7, calibration_seeds=4,
    )
    assert len(datasets) == 3
    for dataset in datasets:
        assert 21 <= dataset["nodes"] <= 30
        assert dataset["events"] > 0
        assert 2 <= len(dataset["group_sizes"]) <= 4
        assert sum(dataset["group_sizes"]) == dataset["nodes"]
        assert len(dataset["calibration_seed_nodes"]) == 4
        with np.load(out / dataset["prepared"]) as data:
            assert len(data["source"]) == dataset["events"]
            assert np.all(np.diff(data["time"]) >= 0)
            assert np.all(data["source"] != data["target"])
            assert np.all(data["probability"] == 0)

    report = json.loads((out / "preparation_report.json").read_text())
    assert report["policy"]["prefix_fraction"] == 0.2
    assert report["policy"]["direction"].startswith("preserved")
    reddit = next(item for item in report["datasets"] if item["dataset"] == "reddit_hyperlinks_body")
    assert reddit["raw_sentiment_counts"] == {"-1": 120, "1": 120}

