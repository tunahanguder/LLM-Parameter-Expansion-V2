
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import torch

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "checkpoints" / "M04" / "cpt_300m"

RESULTS = ROOT / "results" / "cpt_scaling"
ADAPTERS = ROOT / "checkpoints" / "M04" / "cpt_scaling"

LOCAL = Path("/content/M04_CPT_Scaling")

for directory in [RESULTS, ADAPTERS, LOCAL]:
    directory.mkdir(parents=True, exist_ok=True)


def log(message):

    now = datetime.now(
        ZoneInfo("Europe/Istanbul")
    ).strftime("%d.%m.%Y %H:%M:%S")

    print(f"[{now}] {message}", flush=True)


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)

    return h.hexdigest()


def wait_checkpoint(m, wait):

    path = SOURCE / f"weights_{m}M.pt"

    while True:

        if path.exists() and path.stat().st_size > 2_900_000_000:

            size = path.stat().st_size

            time.sleep(5)

            if path.stat().st_size == size:
                return path

        if not wait:
            raise FileNotFoundError(path)

        log(f"{m}M checkpoint bekleniyor...")

        time.sleep(120)


def prepare_workspace(m, source):

    name = f"{m}M"

    work = LOCAL / name

    work.mkdir(parents=True, exist_ok=True)

    # Mevcut proje kodlarını yerel dizine kopyala.

    for folder in ["configs", "src", "experiments"]:

        shutil.copytree(
            ROOT / folder,
            work / folder,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(
                "__pycache__", "*.pyc"
            )
        )

    result = RESULTS / name
    adapter = ADAPTERS / name

    result.mkdir(parents=True, exist_ok=True)
    adapter.mkdir(parents=True, exist_ok=True)

    def link(target, destination):

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if destination.is_symlink():

            if destination.resolve() != target.resolve():
                raise RuntimeError(
                    f"Unexpected link: {destination}"
                )

            return

        if destination.exists():
            raise RuntimeError(
                f"Unexpected directory: {destination}"
            )

        destination.symlink_to(
            target,
            target_is_directory=True
        )

    link(ROOT / "data", work / "data")
    link(result, work / "results")

    model_dir = work / "checkpoints" / "M04"

    cpt_dir = model_dir / "cpt"

    cpt_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    link(
        adapter,
        model_dir / "gsm8k_cpt_lora"
    )

    # Ara checkpointi yalnızca yerel diske kopyala.

    destination = cpt_dir / "latest.pt"

    log(f"Copying {name} checkpoint...")

    tmp = cpt_dir / "latest.tmp"

    shutil.copyfile(source, tmp)

    checkpoint = torch.load(
        tmp,
        map_location="cpu",
        weights_only=False
    )

    signature = checkpoint["signature"]

    if signature["model"] != "M04":
        raise ValueError("Model mismatch")

    if signature["target"] != 300_000_000:
        raise ValueError("CPT budget mismatch")

    tokens = int(checkpoint["tokens"])

    if not m * 1_000_000 <= tokens < m * 1_000_000 + 8192:
        raise ValueError("Token budget mismatch")

    if not checkpoint["model"]:
        raise ValueError("Empty state dict")

    log(f"Model: M04")
    log(f"Step: {checkpoint['step']}")
    log(f"Tokens: {tokens:,}")

    del checkpoint

    digest = sha256(tmp)

    metadata = {
        "model": "M04",
        "milestone": m,
        "tokens": tokens,
        "sha256": digest,
        "source": source.name,
        "signature": signature
    }

    marker = result / "source.json"

    if marker.exists():

        previous = json.loads(marker.read_text())

        if previous["sha256"] != digest:
            raise RuntimeError(
                "Checkpoint changed since previous run."
            )

    marker.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    tmp.replace(destination)

    # Yerel CPT girdisinin hazır olduğunu belirtir.
    # Orijinal 300M eğitim dizinine yazılmaz.

    (cpt_dir / "completed.json").write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    return work


def predictions(m, stage):

    return (
        RESULTS
        / f"{m}M"
        / "gsm8k"
        / "evaluation"
        / f"S06_M04_{stage}_greedy_full.jsonl"
    )


def read_predictions(path):

    with open(path, encoding="utf-8") as f:

        rows = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    ids = [r["question_id"] for r in rows]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate predictions")

    return rows


def evaluation_complete(m, stage):

    path = predictions(m, stage)

    if not path.exists():
        return False

    rows = read_predictions(path)

    test = ROOT / "data/gsm8k/test.jsonl"

    with open(test, encoding="utf-8") as f:

        expected = {
            json.loads(line)["question_id"]
            for line in f
            if line.strip()
        }

    actual = {r["question_id"] for r in rows}

    return (
        len(rows) == 1319
        and actual == expected
        and all(
            isinstance(r.get("correct"), bool)
            for r in rows
        )
    )


def run_job(work, m, task, stage, batch):

    logfile = (
        RESULTS / f"{m}M" /
        f"{task}_{stage}.log"
    )

    command = [
        sys.executable,
        "-u",
        "-m",
        "experiments.GSM8K",
        task,
        "--model", "M04",
        "--stage", stage,
        "--batch-size", str(batch)
    ]

    env = os.environ.copy()

    env["PYTHONPATH"] = os.pathsep.join([
        str(work),
        "/content/cpt_causal_conv1d",
        env.get("PYTHONPATH", "")
    ])

    env["PYTORCH_ALLOC_CONF"] = (
        "expandable_segments:True"
    )

    env["TOKENIZERS_PARALLELISM"] = "false"

    log(f"START {m}M | {task} | {stage}")

    start = time.time()

    with open(
        logfile,
        "a",
        encoding="utf-8"
    ) as f:

        process = subprocess.Popen(
            command,
            cwd=work,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        try:

            for line in process.stdout:

                print(line, end="", flush=True)

                f.write(line)
                f.flush()

            code = process.wait()

        except BaseException:

            process.terminate()
            process.wait()

            raise

    if code != 0:
        raise RuntimeError(
            f"Job failed. Review {logfile}"
        )

    elapsed = (time.time() - start) / 3600

    log(
        f"DONE {m}M | {task} | "
        f"{stage} | {elapsed:.3f} hours"
    )


def summary():

    output = []

    for m in [10, 25, 50, 100, 150, 200, 250]:

        for stage in ["cpt", "gsm8k_cpt_lora"]:

            if not evaluation_complete(m, stage):
                continue

            rows = read_predictions(
                predictions(m, stage)
            )

            n = len(rows)

            correct = sum(
                r["correct"] for r in rows
            )

            tokens = sum(
                r["generated_tokens"] for r in rows
            )

            output.append({
                "Model": "M04",
                "CPT_M": m,
                "Stage": stage,
                "Samples": n,
                "Correct": correct,
                "Incorrect": n - correct,
                "Accuracy_Percent": round(
                    100 * correct / n, 4
                ),
                "Mean_Generated_Tokens": round(
                    tokens / n, 3
                ),
                "Total_Generated_Tokens": tokens
            })

    if not output:
        return

    path = RESULTS / "M04_CPT_Scaling.csv"

    tmp = path.with_suffix(".tmp")

    with open(
        tmp,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=output[0].keys()
        )

        writer.writeheader()
        writer.writerows(output)

    tmp.replace(path)

    print("\nCURRENT RESULTS")

    for row in output:
        print(row)

    log(f"Summary saved: {path}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--milestones",
        nargs="+",
        type=int,
        choices=[10, 25, 50, 100, 150, 200, 250],
        default=[150, 100, 50, 10, 200, 250]
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    parser.add_argument(
        "--wait",
        action="store_true"
    )

    args = parser.parse_args()

    print("=" * 70)
    print("S10 - M04 CPT SCALING EXPERIMENT")
    print("=" * 70)

    print("Root:", ROOT)
    print("Milestones:", args.milestones)
    print("Batch size:", args.batch_size)
    print("GPU:", torch.cuda.get_device_name(0))

    from experiments import GSM8K

    GSM8K.manifest()

    log("GSM8K data integrity PASSED")

    for m in args.milestones:

        print("\n" + "=" * 70)
        log(f"M04 - {m}M CPT")
        print("=" * 70)

        adapter_done = (
            ADAPTERS / f"{m}M" / "completed.json"
        )

        if (
            args.resume
            and adapter_done.exists()
            and evaluation_complete(m, "cpt")
            and evaluation_complete(m, "gsm8k_cpt_lora")
        ):

            log(f"SKIP {m}M - already completed")
            continue

        source = wait_checkpoint(m, args.wait)

        work = prepare_workspace(m, source)

        # 1. LoRA training

        if args.resume and adapter_done.exists():

            log("LoRA training already completed")

        else:

            run_job(
                work,
                m,
                "train",
                "gsm8k_cpt_lora",
                args.batch_size
            )

        if not adapter_done.exists():
            raise RuntimeError(
                "LoRA completion marker missing."
            )

        # 2. CPT evaluation
        # 3. CPT + LoRA evaluation

        for stage in ["cpt", "gsm8k_cpt_lora"]:

            if (
                args.resume
                and evaluation_complete(m, stage)
            ):

                log(f"SKIP evaluation {stage}")
                continue

            run_job(
                work,
                m,
                "eval",
                stage,
                args.batch_size
            )

            if not evaluation_complete(m, stage):
                raise RuntimeError(
                    f"Incomplete evaluation: {stage}"
                )

            summary()

        # Yerel checkpoint kopyasını temizle.

        local_weights = (
            work / "checkpoints/M04/cpt/latest.pt"
        )

        local_weights.unlink(missing_ok=True)

        log(f"{m}M EXPERIMENT COMPLETED")

    summary()

    log("ALL EXPERIMENTS COMPLETED")


if __name__ == "__main__":
    main()
