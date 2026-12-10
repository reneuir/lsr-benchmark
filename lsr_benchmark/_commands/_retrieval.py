import contextlib
import click
from dataclasses import dataclass
import io
import sys
from typing import Mapping, Optional, Union
from tira.io_utils import (
    FormatMsgType,
    MonitoredExecution,
    log_message,
    verify_docker_installation,
)
from tira.check_format import check_format
from tira.rest_api_client import Client
from pathlib import Path
from lsr_benchmark.datasets import (
    TIRA_DATASET_ID_TO_IR_DATASET_ID,
    IR_DATASET_TO_TIRA_DATASET,
    all_datasets,
    all_dense_embeddings,
    all_embeddings,
)
from lsr_benchmark._commands._verify_installation import EXAMPLE_RETRIEVAL_ENGINE
from lsr_benchmark._commands._modify_data import JOINT_TO_DATASETS, DuplicateBehaviour
from lsr_benchmark._commands.download_embeddings import download_embeddings
from lsr_benchmark.retrieval_suites import RETRIEVAL_SUITES
import shutil
import yaml
from tira.io_utils import docker_supported_target_platform
from tira.third_party_integrations import default_tira_cache_dir
import os
import itertools
import ir_datasets
import json
from tempfile import TemporaryDirectory


LEXICAL_APPROACH = "pyterrier-naive"
LEXICAL_EMBEDDING = "lexical"


def export_queries(dataset_id: str, target_dir: Path) -> None:
    if dataset_id in JOINT_TO_DATASETS:
        individual_datasets = JOINT_TO_DATASETS[dataset_id]["datasets"]
        behaviour = JOINT_TO_DATASETS[dataset_id]["settings"].query
    else:
        individual_datasets = [dataset_id]
        behaviour = DuplicateBehaviour.FAIL

    seen_ids: set[str] = set()
    queries_path = Path(target_dir) / "queries.jsonl"

    with queries_path.open("w", encoding="utf-8") as f:
        for i, dset in enumerate(individual_datasets):
            prefix = f"d{i}"
            ir_dataset = ir_datasets.load(TIRA_DATASET_ID_TO_IR_DATASET_ID[dset])

            for q in ir_dataset.queries_iter():
                qid = str(q.query_id)

                if behaviour == DuplicateBehaviour.FAIL:
                    if qid in seen_ids:
                        raise ValueError(f"Duplicate qid '{qid}' found while joining datasets.")
                    seen_ids.add(qid)
                elif behaviour == DuplicateBehaviour.PREFIX:
                    qid = f"{prefix}-{qid}"
                elif behaviour == DuplicateBehaviour.SKIP:
                    if qid in seen_ids:
                        continue
                    seen_ids.add(qid)

                f.write(json.dumps({"qid": qid, "query": q.default_text()}) + "\n")


def _is_lexical_approach(docker_image: str) -> bool:
    return LEXICAL_APPROACH in docker_image


def _prepare_dataset_dir(
    dataset_id: Union[str, Path],
    is_lexical: bool,
    stack: contextlib.ExitStack,
) -> tuple[str, Path]:
    if isinstance(dataset_id, Path):
        return dataset_id.stem, dataset_id.resolve()

    dataset_path = Path(stack.enter_context(TemporaryDirectory()))
    if is_lexical:
        export_queries(dataset_id, dataset_path)
    return dataset_id, dataset_path


def _prepare_embeddings_dir(
    embedding: Union[str, Path],
    dataset_id: str,
    is_lexical_joint: bool,
    tira: Client,
    stack: contextlib.ExitStack,
) -> tuple[Path, bool]:
    """Return (embeddings_dir, needs_tira_cache_mount)."""
    if not is_lexical_joint:
        return download_embeddings(embedding, dataset_id, tira), False

    cached_lexical_path = Path(default_tira_cache_dir()) / "extracted_runs" / "lsr-benchmark" / dataset_id / "lexical"
    if (cached_lexical_path / "index").is_dir():
        return cached_lexical_path, False

    tmp_dir = Path(stack.enter_context(TemporaryDirectory()))
    for dset in JOINT_TO_DATASETS[dataset_id]["datasets"]:
        emb_dir = download_embeddings(embedding, dset, tira)
        shutil.copytree(emb_dir, tmp_dir / dataset_id / dset)
    return tmp_dir, True


def _write_joint_metadata(output_dir: Path, dataset_id: str) -> None:
    for meta_file in ("index-metadata.yml", "retrieval-metadata.yml"):
        meta_path = output_dir / meta_file
        with meta_path.open("r") as f:
            meta = yaml.safe_load(f)
        meta["data"]["test collection"]["union of subsamples"] = JOINT_TO_DATASETS[dataset_id]["datasets"]
        with meta_path.open("w") as f:
            yaml.safe_dump(meta, f, default_flow_style=False, sort_keys=False)


def run_retrieval_engine(
    docker_image,
    command,
    dataset_id,
    embedding,
    output_dir=None,
    platform=None,
    cpus=None,
    memory=None,
):
    output_dir = Path(output_dir) if output_dir is not None else None
    if output_dir is not None and output_dir.exists():
        return

    tira = Client()
    is_lexical = _is_lexical_approach(docker_image)

    with contextlib.ExitStack() as stack:
        dataset_id, dataset_path = _prepare_dataset_dir(dataset_id, is_lexical, stack)
        is_lexical_joint = is_lexical and dataset_id in JOINT_TO_DATASETS
        embeddings_dir, mount_tira_cache = _prepare_embeddings_dir(embedding, dataset_id, is_lexical_joint, tira, stack)

        mount_directory = {"embeddings": embeddings_dir}
        if mount_tira_cache:
            mount_directory["TIRA_CACHE"] = {"path": default_tira_cache_dir(), "mode": "rw"}

        execution_dir = MonitoredExecution().run(
            lambda tmp_dir: tira.local_execution.run(
                image=docker_image,
                command=command,
                input_dir=dataset_path,
                output_dir=tmp_dir,
                allow_network=False,
                input_run=embeddings_dir,
                mount_directory=mount_directory,
                platform=platform or docker_supported_target_platform(),
                cpu_count=cpus,
                mem_limit=memory,
            )
        )

    tmp_dir = execution_dir / "output"
    result, msg = check_format(tmp_dir, ["run.txt"], {})
    if result != FormatMsgType.OK:
        if output_dir is not None:
            output_dir.mkdir(parents=True)
            shutil.copytree(execution_dir, output_dir / ".failed")
        logs = "".join(
            f"\n--- {name} (last 40 lines) ---\n" + "\n".join((execution_dir / name).read_text(errors="replace").splitlines()[-40:])
            for name in ("stdout.txt", "stderr.txt")
            if (execution_dir / name).is_file()
        )
        print(msg + logs)
        raise ValueError(msg + logs)

    tag = yaml.safe_load((Path(tmp_dir) / "retrieval-metadata.yml").read_text())["tag"]

    if output_dir is not None:
        from tira.io_utils import patch_ir_metadata

        output_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(tmp_dir, output_dir)
        patch_ir_metadata(
            output_dir,
            {"data": {"test collection": {"name": "/tira-data/input"}}},
            {"data": {"test collection": {"name": dataset_id}}},
        )
        if dataset_id in JOINT_TO_DATASETS:
            _write_joint_metadata(output_dir, dataset_id)

    return tag

def get_approach_to_execution(approaches, platform, embedding, print_message):
    tira = Client()
    approach_to_execution = {}
    for approach in approaches:
        if approach in EXAMPLE_RETRIEVAL_ENGINE[platform]:
            approach_to_execution[approach] = {"tag": EXAMPLE_RETRIEVAL_ENGINE[platform][approach]["image"], "command": EXAMPLE_RETRIEVAL_ENGINE[platform][approach]["command"]}
        else:
            software_def = None
            last_error = None
            candidates = [approach + "-" + platform.split("/")[1]]
            for c in candidates:
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        software_def = tira.public_system_details("reneuir-baselines", c)
                    break
                except ValueError as error:
                    last_error = error

            if software_def is None and last_error is not None:
                raise last_error

            approach_to_execution[approach] = {"tag": software_def["public_image_name"], "command": software_def["command"]}

    return approach_to_execution

class ChoiceOrPath(click.ParamType):
    def __init__(self, choices, lenient=False):
        self.choices = tuple(choices)
        # lenient: unknown values are returned as plain strings and have to be validated by the caller
        self.lenient = lenient

    def get_metavar(self, param, ctx):
        return f"[{'|'.join(self.choices)}|PATH]"

    def convert(self, value, param, ctx):
        if value in self.choices:
            return value

        path = Path(value)
        if path.exists() and path.is_dir():
            return path

        if self.lenient:
            return value

        choices_str = ", ".join([f"'{choice}'" for choice in self.choices])
        self.fail(
            f"{value!r} is not one of "
            f"{choices_str} or an existing path to a directory.",
            param,
            ctx
        )


def resolve_retrieval_configuration(suite, approaches, datasets, embeddings):
    """Resolve a named suite or return the manually selected inputs."""
    if suite is None:
        return approaches, datasets, embeddings

    if approaches or datasets or embeddings:
        raise click.UsageError(
            "--suite cannot be combined with retrieval engines, --dataset, or --embedding."
        )

    configuration = RETRIEVAL_SUITES[suite]
    suite_datasets = []
    for dataset in configuration["datasets"]:
        if dataset == "all" or dataset in all_datasets():
            suite_datasets.append(dataset)
        elif dataset in IR_DATASET_TO_TIRA_DATASET:
            suite_datasets.append(IR_DATASET_TO_TIRA_DATASET[dataset])
        else:
            raise click.UsageError(
                f"Suite {suite!r} contains unsupported dataset {dataset!r}."
            )

    supported_embeddings = {"all", "none", *all_embeddings(), *all_dense_embeddings()}
    unsupported_embeddings = [
        embedding
        for embedding in configuration["embeddings"]
        if embedding not in supported_embeddings
    ]
    if unsupported_embeddings:
        raise click.UsageError(
            f"Suite {suite!r} contains unsupported embedding "
            f"{unsupported_embeddings[0]!r}."
        )

    return (
        tuple(configuration["retrieval_engines"]),
        tuple(suite_datasets),
        tuple(configuration["embeddings"]),
    )


def normalize_retrieval_inputs(datasets, embeddings):
    """Expand default/all inputs and validate local dataset/embedding pairs."""
    is_paired = False

    if not datasets and embeddings and all(isinstance(e, Path) for e in embeddings):
        is_paired = True
        datasets = []
        for e in embeddings:
            doc_dir = e / "doc"
            if (doc_dir / "doc-ir-metadata.yml").exists():
                meta_file = doc_dir / "doc-ir-metadata.yml"
            elif (doc_dir / "d0-doc-ir-metadata.yml").exists():
                meta_file = doc_dir / "d0-doc-ir-metadata.yml"
            else:
                raise FileNotFoundError("No metadata file found to retrieve dataset from. Aborting!")
            with meta_file.open("r") as f:
                meta = yaml.safe_load(f)
            test_collection = meta["data"]["test collection"]
            datasets.append(test_collection.get("subsample of", test_collection["name"]))
    elif (not datasets or "all" in datasets) and any(isinstance(e, Path) for e in embeddings):
        raise ValueError("Can't use both local and remote embeddings when running on all datasets. Aborting!")
    elif not datasets or "all" in datasets:
        datasets = all_datasets()

    if not embeddings or "all" in embeddings:
        embeddings = all_embeddings()
    elif "none" in embeddings:
        embeddings = ["none"]

    for dataset in datasets:
        if isinstance(dataset, Path):
            for embedding in embeddings:
                if embedding == LEXICAL_EMBEDDING:
                    raise click.UsageError("Lexical approaches don't support local datasets! Aborting.")
                if not isinstance(embedding, Path):
                    raise click.UsageError(
                        "A local dataset has to be used in combination with local embeddings! Aborting."
                    )
        if dataset in JOINT_TO_DATASETS and tuple(embeddings) != (LEXICAL_EMBEDDING,):
            raise click.UsageError("Joint datasets require a path to the local dataset! Aborting.")

    return datasets, embeddings, is_paired

def validate_retrieval_selection(approaches, datasets, embeddings, print_message):
    """Report missing retrieval inputs and return whether the selection is usable."""
    missing = (
        (datasets, "No datasets are passed."),
        (embeddings, "No embeddings are passed."),
        (approaches, "No approaches are passed."),
    )
    for values, message in missing:
        if not values:
            print_message(message, FormatMsgType.ERROR)
            return False

    if LEXICAL_EMBEDDING in embeddings:
        if len(embeddings) > 1:
            print_message("Lexical PyTerrier indexes cannot be used alongside other embeddings.", FormatMsgType.ERROR)
            return False
        if any(a != LEXICAL_APPROACH for a in approaches):
            print_message("Lexical PyTerrier indexes can only be used with lexical retrieval.", FormatMsgType.ERROR)
            return False

    if LEXICAL_APPROACH in approaches and tuple(embeddings) != (LEXICAL_EMBEDDING,):
        print_message("Lexical retrieval can only be used with lexical PyTerrier indexes.", FormatMsgType.ERROR)
        return False

    return True

def resolve_execution_platform(print_message):
    """Validate Docker and return a supported execution platform, if available."""
    status, _ = verify_docker_installation()
    if status != FormatMsgType.OK:
        print_message(
            "You do not have Docker installed. Please install Docker and then run "
            "'tira-cli verify-installation' to ensure that everything is correctly "
            "installed.",
            status,
        )
        return None

    print_message("Your TIRA installation is valid.", FormatMsgType.OK)
    platform = docker_supported_target_platform()
    if platform not in ("linux/amd64", "linux/arm64"):
        print_message(
            f"The platform {platform} is not supported.", FormatMsgType.ERROR
        )
        return None
    return platform


@dataclass(frozen=True)
class RetrievalJob:
    """One retrieval-engine execution with resolved names and output location."""

    approach: str
    dataset: Union[str, Path]
    embedding: Union[str, Path]
    dataset_name: str
    embedding_name: str
    image: str
    command: str
    output_dir: Path


def build_retrieval_jobs(
    approaches,
    datasets,
    embeddings,
    approach_to_execution: Mapping[str, Mapping[str, str]],
    output_root: Path,
    is_paired: bool,
    approach_args: list[str]
):
    """Build deterministic jobs for the dataset/embedding/approach product."""
    jobs = []

    if is_paired:
        dataset_embedding_pairs = zip(datasets, embeddings)
    else:
        dataset_embedding_pairs = itertools.product(datasets, embeddings)

    for dataset, embedding in dataset_embedding_pairs:
        dataset_name = dataset.stem if isinstance(dataset, Path) else dataset
        embedding_name = embedding
        quant_suffix = ""

        if isinstance(embedding, Path):
            embedding_name = embedding.name
            meta_path = embedding / "doc" / f"{'d0-' if dataset_name in JOINT_TO_DATASETS else ''}doc-ir-metadata.yml"
            with open(meta_path) as f:
                meta = yaml.safe_load(f)
            test_collection = meta["data"]["test collection"]
            if "quantization" in test_collection:
                quant_suffix = f"-{test_collection['quantization']}"

        arg_suffixes = []
        for arg in approach_args:
            arg_suffixes.append(("_".join(arg.split()) if " " in arg else arg).strip("-"))
        approach_suffix = "_" if approach_args else ""
        approach_suffix += "-".join(sorted(arg_suffixes))


        for approach in approaches:
            execution = approach_to_execution[approach]
            command = " ".join([execution["command"], *approach_args])
            jobs.append(
                RetrievalJob(
                    approach=approach,
                    dataset=dataset,
                    embedding=embedding,
                    dataset_name=dataset_name,
                    embedding_name=embedding_name,
                    image=execution["tag"],
                    command=command,
                    output_dir=(
                        output_root
                        / (dataset_name + quant_suffix)
                        / embedding_name
                        / (approach + approach_suffix)
                    ),
                )
            )
    return tuple(jobs)


def execute_retrieval_jobs(
    jobs, platform, cpus, memory, print_message, rerun_failed=False
):
    """Execute jobs independently and aggregate successful inputs and failures."""
    stats = {}
    failures = 0
    for job in jobs:
        if (job.output_dir / ".failed").is_dir():
            if rerun_failed:
                shutil.rmtree(job.output_dir)
            else:
                failures += 1
                print_message(
                    f"Approach {job.approach} previously failed on dataset "
                    f"{job.dataset_name} with embedding {job.embedding_name}.",
                    FormatMsgType.ERROR,
                )
                continue
        try:
            run_retrieval_engine(
                job.image,
                job.command,
                job.dataset,
                job.embedding,
                job.output_dir,
                platform=platform,
                cpus=cpus,
                memory=memory,
            )
            if job.approach not in stats:
                stats[job.approach] = {"embeddings": set(), "datasets": set()}
            stats[job.approach]["embeddings"].add(job.embedding_name)
            stats[job.approach]["datasets"].add(job.dataset_name)
        except Exception as error:
            failures += 1
            print_message(
                f"Approach {job.approach} failed on dataset {job.dataset_name} "
                f"with embedding {job.embedding_name}: {error}",
                FormatMsgType.ERROR,
            )
    return stats, failures


def report_retrieval_stats(stats, print_message):
    """Report the successful dataset and embedding coverage per approach."""
    for approach, approach_stats in stats.items():
        print_message(
            f"Approach {approach} produced valid outputs on "
            f"{len(approach_stats['datasets'])} datasets for "
            f"{len(approach_stats['embeddings'])} embeddings.",
            FormatMsgType.OK,
        )


from lsr_benchmark._commands._artifact_embeddings import load_ir_dataset

DATASET_CHOICES = ["all"] + all_datasets() + list(JOINT_TO_DATASETS.keys())


def validate_dataset_choices(datasets, embeddings):
    """Other ir_datasets ids can only be used with local embeddings (e.g. from `import-embeddings`)."""
    for dataset in datasets:
        if isinstance(dataset, str) and dataset not in DATASET_CHOICES:
            if not embeddings or not all(isinstance(e, Path) for e in embeddings):
                raise click.BadParameter(
                    f"{dataset!r} is not a benchmark dataset or an existing path "
                    "(other ir_datasets ids need local --embedding directories).",
                    param_hint="--dataset",
                )
            try:
                load_ir_dataset(dataset)
            except ValueError as error:
                raise click.BadParameter(str(error), param_hint="--dataset") from error


@click.argument(
    "approaches",
    type=str,
    nargs=-1,
)
@click.option(
    "--suite",
    type=click.Choice(sorted(RETRIEVAL_SUITES)),
    help="A predefined retrieval suite.",
)
@click.option(
    "-o", "--out",
    type=str,
    required=True,
    multiple=False,
    help="The output directory to write to.",
)
@click.option(
    "--dataset",
    type=ChoiceOrPath(DATASET_CHOICES, lenient=True),
    multiple=True,
    help="The datasets to run on. With local --embedding directories: any ir_datasets id.",
)
@click.option(
    "--embedding",
    type=ChoiceOrPath(["all", "none", "lexical"] + all_embeddings() + list(all_dense_embeddings())),
    multiple=True,
    help="The embeddings to run on.",
)
@click.option(
    "--cpus",
    type=click.IntRange(min=1),
    metavar="CPUS",
    help="The number of CPUs used for execution.",
)
@click.option(
    "--memory",
    type=str,
    metavar="MEMORY",
    help="The memory limit.",
)
@click.option("--rerun-failed", is_flag=True, help="Re-run failed executions.")
@click.option(
    "--approach-arg",
    "approach_args",
    type=str,
    multiple=True,
    help="Extra Arguments to add to the command executed in the container"
)
def retrieval(
    approaches: list[str],
    suite: Optional[str],
    dataset: list[str],
    embedding: list[str],
    cpus: Optional[int],
    memory: Optional[str],
    rerun_failed: bool,
    out: str,
    approach_args: list[str]
) -> int:
    all_messages = []

    def print_message(message, level):
        all_messages.append((message, level))
        os.system("cls" if os.name == "nt" else "clear") # noqa: S605
        print(' '.join([sys.argv[0].split('/')[-1]] + sys.argv[1:]))
        for message, level in all_messages:
            log_message(message, level)

    validate_dataset_choices(dataset, embedding)
    approaches, dataset, embedding = resolve_retrieval_configuration(
        suite, approaches, dataset, embedding
    )
    dataset, embedding, is_paired = normalize_retrieval_inputs(dataset, embedding)
    if not validate_retrieval_selection(
        approaches, dataset, embedding, print_message
    ):
        return 1

    platform = resolve_execution_platform(print_message)
    if platform is None:
        return 1

    approach_to_execution = get_approach_to_execution(
        approaches, platform, embedding, print_message
    )
    jobs = build_retrieval_jobs(
        approaches, dataset, embedding, approach_to_execution, Path(out), is_paired, approach_args
    )
    stats, failures = execute_retrieval_jobs(
        jobs, platform, cpus, memory, print_message, rerun_failed
    )
    report_retrieval_stats(stats, print_message)

    if failures:
        raise click.ClickException(
            f"{failures} retrieval configuration(s) failed."
        )

    return 0
