# Rete reproduction package

This repository accompanies [*Rete: Learning Namespace Representation for Program Repair*](https://mechtaev.com/files/icse23.pdf), ICSE 2023, by Nikhil Parasaram, Earl T. Barr, and Sergey Mechtaev. The paper evaluates variable ranking with CDU chains in three repair configurations: plastic surgery, Prophet, and Trident. Its evaluation uses 107 BugsInPy bugs, 35 ManyBugs bugs, and 28 Python programs for representation experiments.

## Layout

- `rete-feature-extracter/` contains the Clang extractor, Python learning code, and Prophet feature extraction and feature-vector code.
- `Rete-Trident/` contains the Trident runtime, synthesizer, components, examples, and [trained C variable ranker](Rete-Trident/models/codebert-chains/).
- `eval/coreutils_test/` contains a ManyBugs-style Coreutils example with KLEE outputs.
- `Dataset-Information/` contains notes on the BugsInPy and ManyBugs datasets.
- `Scripts/` contains the BG107 timing data and plot generator.
- `coconut/` contains adapted CoCoNut baseline scripts.

## Feature extraction

The extractor's CMake option is `RETE_LLVM`. With LLVM/Clang 3.8.1 installed at `/llvm-3.8.1`:

```sh
cmake -S rete-feature-extracter -B rete-feature-extracter/build -DRETE_LLVM=/llvm-3.8.1
cmake --build rete-feature-extracter/build
```

For a project with `compile_commands.json`, use its compilation database so the extractor receives the project's include paths and defines:

```sh
python3 rete-feature-extracter/rete_runner.py \
  --compile-commands /path/to/project/compile_commands.json \
  --executable rete-feature-extracter/build/tools/rete \
  --output-dir /path/to/output/chain_data
```

For simple sources, pass a source directory instead of `--compile-commands`. The driver scans C/C++ files recursively, preserves relative paths in the output, resumes valid outputs, and exits nonzero if any file fails. `--features` requests feature JSON instead of CDU-chain JSON; `--force` replaces existing outputs. The Wireshark wrapper retains the historical `capsa` filter and accepts the same overrides.

To build the extractor with Docker, use the Ubuntu 16.04 image with LLVM 3.8.1:

```sh
docker build -t rete/ubuntu-16.04-llvm-3.8.1 rete-feature-extracter/infra
docker build -t rete-feature rete-feature-extracter
```

## Trident and Rete ranking

The [CodeBERT chain ranker](Rete-Trident/README.md#using-the-trained-ranker) combines reaching definitions, variable uses, and control-flow conditions. To run it from a new checkout, install [Git LFS](https://git-lfs.com/) and use Python 3.12.

```sh
git lfs pull
python3.12 -m venv .venv-ranker
.venv-ranker/bin/pip install -r Rete-Trident/requirements-ranker.txt
.venv-ranker/bin/python -m unittest discover -s Rete-Trident/tests -p 'test_*.py'
```

For template search, pass `--model Rete-Trident/models/codebert-chains --source-context file.c:42` with `--templates`. The [training and evaluation instructions](Rete-Trident/README.md#training-the-variable-ranker) cover the pinned source snapshots and the [held-out results](Rete-Trident/models/codebert-chains/benchmark.json).

### KLEE and Trident container

Build the KLEE/Trident container from the repository root and run the assignment example:

```sh
docker build -t rete-trident .
docker run --rm -it rete-trident bash
cd /home/Trident/Rete-Trident
./tests/assignment/run
```

The [Trident README](Rete-Trident/README.md) documents the synthesizer's SMT interface.

The Rete enumerator starts from at most 20 single-holed donor statements, explores template edits by distance, and lazily ranks concrete patches with the paper's score `distance + theta * mean(1/probability)`. It uses the paper's default `theta = 0.073` and at most 30 variables per hole. `--template-budget` can optionally limit the total search for experiments.

The synthesizer also accepts a JSON probability table through `--model`. The adapter looks up `template_code@hole/path` or template code in `contexts` and falls back to the `default` mapping. See [the example probability file](Rete-Trident/tests/probabilities.example.json) for synthetic test values. `--all` prints every generated patch, and `--theta` accepts fractional values.

The core algorithm checks can be run in an isolated environment:

```sh
python3 -m venv /tmp/rete-test-env
/tmp/rete-test-env/bin/pip install -r Rete-Trident/requirements-test.txt
/tmp/rete-test-env/bin/python -m unittest discover -s Rete-Trident/tests -p 'test_rete_algorithm.py'
```

## Python timing figure

The stored BG107 timing series can be processed without a plotting library:

```sh
python3 Scripts/plot.py --output bg107-curves.json
```

To render a figure, install `matplotlib` and use `--output bg107-curves.png` or `--output bg107-curves.pdf`. The script reads `Scripts/time_data.json`, checks for 107 timings per tool, and computes the mean curves over 10 permutations.
