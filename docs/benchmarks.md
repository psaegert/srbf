# Benchmarks

srbf evaluates on catalogs of the [`symbolic-data`](https://symbolic-data.readthedocs.io/) package.
A catalog is a list of expressions, each with the ranges its variables are sampled from; srbf draws the
support and validation points from those ranges when a run starts. Nothing is built or downloaded
by hand: a catalog is fetched from the
[asset repository](https://huggingface.co/datasets/psaegert/symbolic-data-assets) on Hugging Face
on first use, checked against its SHA-256 and cached.

## The srbf suite

`suite: srbf` names 29 catalogs. In every one of them the targets are computed
from the ground truth, so a perfect prediction exists for every problem. The suite is the quick way to evaluate a
method. The published results of a release cover more problem sets, measured data among them, on data frozen for every
method; they run from [the release's configs](running.md#a-releases-configs).

The tables below count the expressions a catalog's bare name loads. A new version of a catalog can change its count
([versions](#catalog)): at version 1 of every catalog the suite held 6,660 expressions, the problems of Release 2026-09.

### Benchmarks and catalogs

A catalog names the benchmark it belongs to in the `benchmark` field of its metadata. Most benchmarks are one catalog.
A benchmark stored in several, for its licence (`-restricted`, `-share-alike`), for its fixed data points (`-points`)
or as a formula and a data half, names the same benchmark in each of them, and results are averaged over benchmarks,
with their catalogs as subsets ([How results are averaged](averaging.md#benchmarks-problem-types-subsets-and-problems)).
A catalog without the field is a benchmark of its own. A benchmark its authors published in parts names a problem's
part in the `subset` field of its rows; the parts are then the benchmark's subsets. Every problem names its type
(synthetic, scientific, handcrafted or measured) in its `problem_type` field, and the types count the same in every
average ([How results are averaged](averaging.md#why-problem-types)).

### Physics

| catalog | expressions | variables | what it is | source and license |
|---|---|---|---|---|
| `fastsrb` | 120 | 1 to 8 | the FastSRB benchmark: the Feynman equations with realistic, mostly log-uniform ranges | Martinek 2025, [arXiv:2508.14481](https://arxiv.org/abs/2508.14481); MIT |
| `feynman` | 100 | 1 to 9 | the Feynman Symbolic Regression Database, uniform ranges | Udrescu & Tegmark 2020, Science Advances 6(16); formulas and ranges as cited facts |
| `feynman-bonus` | 20 | 3 to 7 | the AI Feynman bonus set of named physics results | Udrescu & Tegmark 2020 |
| `srsd-dummy` | 120 | 3 to 10 | the FastSRB problems with one to three irrelevant variables inserted: a feature-selection test | Matsubara et al. 2024, *Rethinking Symbolic Regression Datasets and Benchmarks for Scientific Discovery*; MIT |
| `erbench-densities` | 99 | 1 to 2 | probability densities from the Equation Recovery Benchmark | Kahlmeyer et al., [arXiv:2606.09276](https://arxiv.org/abs/2606.09276); BSD-3-Clause |
| `erbench-phybench` | 270 | 1 to 10 | the PHYBench family of the Equation Recovery Benchmark | Kahlmeyer et al.; MIT |
| `physo-astro` | 2 | 1 | the two astrophysical laws of the PhySO paper | Tenachi et al. 2023, [arXiv:2303.03192](https://arxiv.org/abs/2303.03192) |
| `physo-class` | 8 | 1 to 2 | the Class-SR benchmark expressions, one realization each | Tenachi et al. 2024, [arXiv:2312.01816](https://arxiv.org/abs/2312.01816); MIT |

### Classical

Seventeen suites from the genetic programming and deep symbolic regression literature. Formulas and
ranges follow the benchmark table of
[deep-symbolic-optimization](https://github.com/dso-org/deep-symbolic-optimization) (Petersen et al.
2021, Mundhenk et al. 2021; BSD-3-Clause); grids that are evenly spaced upstream are sampled
uniformly here.

| catalog | expressions | variables | origin |
|---|---|---|---|
| `nguyen` | 12 | 1 to 2 | Uy et al. 2011 |
| `keijzer` | 7 | 2 to 3 | Keijzer 2003 |
| `korns` | 15 | 5 | Korns 2011 |
| `koza` | 2 | 1 | Koza 1992, 1994 |
| `livermore` | 25 | 1 to 2 | Petersen et al. 2021, Mundhenk et al. 2021 |
| `livermore2` | 150 | 2 to 7 | Mundhenk et al. 2021 |
| `vladislavleva` | 6 | 2 to 5 | Vladislavleva et al. 2009 |
| `jin` | 18 | 2 | Jin et al. 2019 |
| `neat` | 8 | 1 to 2 | Trujillo et al. 2016 |
| `pagie` | 1 | 2 | Pagie & Hogeweg 1997 |
| `poly` | 6 | 1 to 10 | Poli 2003 |
| `nonic` | 1 | 1 | McDermott et al. 2012 |
| `sine` | 1 | 1 | McDermott et al. 2012 |
| `meier` | 2 | 2 | Meier et al. |
| `r-rationals` | 6 | 1 | Krawiec & Pawlak 2013 |
| `constant` | 8 | 1 to 2 | Petersen et al. 2021 |
| `grammarvae` | 1 | 1 | Kusner et al. 2017 |

### Synthetic

| catalog | expressions | variables | what it is | source and license |
|---|---|---|---|---|
| `erbench-syneq` | 15,903 | 1 to 4 | the synthetic family of the Equation Recovery Benchmark | Kahlmeyer et al.; MIT |
| `soose-nc` | 400 | 1 to 3 | the NeSymReS out-of-sample test skeletons without constants | Biggio et al. 2021, [arXiv:2106.06427](https://arxiv.org/abs/2106.06427); MIT |
| `soose-wc` | 400 | 1 to 3 | the same skeletons with up to three constants | Biggio et al. 2021; MIT |
| `soose-fc` | 400 | 1 to 3 | the same skeletons with every constant slot filled | Biggio et al. 2021; MIT |

`erbench-syneq` holds most of the suite's expressions. A number pooled over all expressions is therefore
close to a number on that one catalog. The [results explorer](https://psaegert.github.io/srbf/) and `srbf analyze`
average over the benchmarks instead, so that no single catalog decides the number
([how](averaging.md)). The explorer also lets you choose the catalogs and shows per-catalog tables.

The catalog specifications reproduce formulas, sampling ranges and variable names from the cited
sources. Full attributions are in
[THIRD_PARTY_LICENSES](https://github.com/psaegert/srbf/blob/main/THIRD_PARTY_LICENSES) and in the
[notices of the asset repository](https://huggingface.co/datasets/psaegert/symbolic-data-assets).
If you publish numbers on a catalog, cite its source.

## Choosing what to evaluate on

```yaml
suite: srbf                  # all 29 catalogs, one experiment each
```

```yaml
suite: [feynman, nguyen]     # a list of catalogs
```

```yaml
run:
  data_source:
    catalog: fastsrb         # a single catalog
```

`suite:` is expanded into one experiment per catalog; `{catalog}` in any string of the `run:`
template is replaced by the catalog's name. See [Running evaluations](running.md#whole-suites).

## The `data_source` block

```yaml
data_source:
  catalog: fastsrb
  sampling:
    n_support: 512
    n_validation: 512
    noise: 0.0
    problems_per_expression: 1
  holdouts:
    - exclude: "{{ROOT}}/models/psaegert/flash-ansr-v25.0-T8-3M/catalog_train.yaml"
  target_size: 1000
```

### `catalog`

| form | example | resolves to |
|---|---|---|
| a name | `fastsrb`, `fastsrb@4` | the asset repository `psaegert/symbolic-data-assets`; without `@version`, the catalog's default version |
| a third-party reference | `user/repo:name@1` | the manifest of another Hugging Face dataset repository |
| a path | `./my_catalog.yaml`, `{{ROOT}}/data/nguyen.npz` | a local file, used as it is, without network access |
| a mapping | `{type: lample_charton, ...}` | a generative catalog defined in place |

A string is read as a path when it contains a path separator, starts with `.` or `~`, or ends in
`.yaml`, `.yml`, `.json` or `.npz`. `{{ROOT}}` and `~` are expanded. A relative path that starts
with `.` and ends in `.yaml` or `.json` is taken relative to the config file, any other relative
path relative to the working directory. A fresh install needs network access the first time a named
catalog is used; after that the cache is enough (`HF_HUB_OFFLINE=1` works). A cached file that fails
its checksum is an error, not a silent re-download.

Versions only move forward, and a bare name follows the default: `fastsrb` loads version 4 today. A new version can
add, drop or correct expressions, so do not pool results of two versions. Pin the version (`fastsrb@4`) where your
numbers have to stay comparable: a result file records the name as the config writes it, so after a bare name nothing
says which version the run read. To reproduce older numbers, pin the version they were made on; old versions such as
`fastsrb@1` and `erbench-syneq@1` still load.

### `sampling`

| key | default | meaning |
|---|---|---|
| `n_support` | the catalog's own default, else 100 (32 for a generative catalog) | points the method fits on. `prior` draws the size per problem from a generative catalog's prior and requires `n_validation: 0` |
| `n_validation` | `n_support` | held-out points. Support and validation are drawn together; the first `n_support` rows are the support |
| `noise` | `0.0` | Gaussian noise on the targets, as a fraction of their standard deviation. The method is given the noisy support targets; metrics are always computed against the clean targets |
| `problems_per_expression` | `1` | how many problems are drawn per expression |
| `method` | `iterate` for a fixed catalog | the order expressions are visited in: `iterate`, `random_without_replacement`, `random_with_replacement`; `procedural` streams from a generative catalog |
| `layout` | `random` | `random` draws points independently, `grid` spaces them evenly and shuffles |
| `max_trials` | `100` | attempts to draw valid points for an expression before a placeholder row is written |
| `size` | unbounded | number of expressions drawn from a generative catalog |

Points are drawn from each variable's declared range (uniform, log-uniform or integer, with a
declared sign) and rejected one by one where the ground truth is not finite, so the accepted points follow
the declared distribution on the ground truth's valid domain.

Without `draws`, sampling is not seeded: two runs of the same config see the same expressions at different
points. A number therefore comes with an interval ([Results](results.md#summaries-with-intervals)), and
running a config again under another root is a genuine repeat.

### `draws`: the same data for every method

`draws` reads each problem's data from a render of **frozen draws** instead of drawing it. The render is made once by
symbolic-data (`symbolic-data render-draws`) and holds, for every problem of a catalog, one draw: the 512 fitting
and 512 held-out points, the values the benchmark's authors draw anew in every run (with the ground truth written
with them), and one standard normal noise vector per side; for a data catalog, the rows of one draw from its pools
(a random split cut, a fold picked, at most `n_support` fitting and `n_validation` test rows; an authors' test split
is used as it is). Every method, budget, shard and machine that reads the same render evaluates on the same data,
and nothing is drawn while a run runs.

```yaml
data_source:
  catalog: fastsrb
  sampling: {n_support: 512, n_validation: 512, noise: 0.01}
  draws:
    root: "{{ROOT}}/data/draws"      # the folder holding the render's manifest.json
    repeat: 1                        # the default: one draw per problem
    manifest_sha256: null            # optional: pin the render
```

The render's layout is `<root>/manifest.json` and `<root>/<catalog>/repeat-<r>.npz`; the manifest records the
SHA-256 of each catalog file the draws were rendered from and of each draws file. The catalog is found by the
SHA-256 of the file the run's `catalog` resolves to, so a name, a pinned version and a local path all work, and a
catalog of another version is not mistaken for this one. `{{ROOT}}` and `~` are expanded in `root`.

**Releases.** A release publishes its renders under a name people can cite (`srbf.releases`). Release 2026-12 holds
14,261 problems in two renders, which together hold every problem of its catalogs once:

| Render | Folder | `manifest.json` SHA-256 | Catalogs | Problems |
|---|---|---|---|---|
| formula catalogs | `draws/2026-12` | `9f144ad7668aa7cfb88aafb8071a863b9ec8c5a2f2c77f5b372051b147f082ce` | 88 | 13,196 |
| data part: data catalogs, problems stored with their data or with pinned points | `draws/2026-12-data` | `14548e11f508e8e1f06318464062ef5c5f84bc28b399adc22feefddce7271002` | 91 | 1,065 |

By problem type the release holds 10,164 synthetic, 3,087 scientific, 696 handcrafted and 314 measured problems. The
measured problems are all in the data part, so a run on the formula render alone covers three of the four types (see
[how results are averaged](averaging.md)). The formula render was published on 2026-12-05 and the data part on its own
day after it; `scripts/check_release_complete.py --release 2026-12 DIR DIR` checks that two folders hold the release's
renders and every one of its problems, by type.

Release 2026-12 was published before protocol ids (below) and is tagged by its month. A later release is tagged by
the dev id its draws were accepted and rendered under (`2026-12.dev_2`), so two releases never share a tag, and is
named by that id until it is published. Until then its record names no folder. At publication its public id,
release day and folders are set together, and its draws are uploaded to `draws/<public id>` (a part to
`draws/<public id>-<part>`); the publish refuses a release before that. No render belongs to two releases. A
render is its manifest, which records the versions it was rendered with, so a re-render under other versions
is another render even where every array is identical.

Each render's draws are in its folder of the Hugging Face dataset repositories that host its catalogs, each catalog's
draws under that catalog's license:
[psaegert/symbolic-data-assets](https://huggingface.co/datasets/psaegert/symbolic-data-assets) (86 formula catalogs,
59 of the data part),
[psaegert/symbolic-data-assets-sa](https://huggingface.co/datasets/psaegert/symbolic-data-assets-sa) (the share-alike
catalogs: 2 formula catalogs, 3 of the data part) and
[psaegert/symbolic-data-assets-restricted](https://huggingface.co/datasets/psaegert/symbolic-data-assets-restricted)
(29 data catalogs republished under their own terms, each with its statement). Download each render into one folder
and name it as the `root` of its catalogs, with the render's manifest SHA-256 as `manifest_sha256`. Name each catalog
at the version the draws were rendered from (its `version` in `manifest.json`); a later version of a catalog has no
draws in the release. Every result records the manifest's SHA-256, and `srbf.releases.release_of` gives the release it
belongs to, for either render. The commands for all of this are [below](#download-a-releases-data).

**Test data that contradict the fitting data.** The six problems of `ffx-cmos-ota` (McConaghy 2011, performance measures
of an amplifier circuit) use the authors' files as they are. Their 162 fitting rows and 241 test rows come from two
simulation designs, and the test design varies the circuit in smaller steps. The files give both designs the same input
values, though: 161 of the 241 test rows repeat the inputs of a fitting row, 160 of them with another target. No
formula can fit both. One that explains more than about 42 % of the variance of the fitting rows has an FVU above 1 on
the test rows, worse than predicting their mean, so on these six problems a better fit can score worse. The rows are
the same for every method, and the six are a small part of any average.

**Protocol ids.** srbf numbers every change a result can depend on (the draws and their acceptance, the judge's engine
and metric definitions, the run rules) as `YYYY-MM.dev_N`, the month being the calendar month of the change
(`srbf.releases.PROTOCOL_DEV`); a refactor, the docs or one method's adapter do not move it. Every run records the dev id
it ran under (`protocol_dev` in its provenance). Once a dev id has proven stable it is published under a public id
`YYYY-MM.x`, cited as "Protocol YYYY-MM.x" (`srbf.releases.PROTOCOLS`): x counts the protocols published from that month,
so it is usually 1. Results are published only for runs under a published protocol. Release 2026-12 is
2026-12.dev_1, its formula render and its data part alike; it has no public id yet.

A run records srbf's own dev id, so it must read that protocol's draws. `srbf run` refuses to start on the draws of a
release that belongs to another protocol, and names both; `--allow-other-release` runs them anyway, with both on record.
Draws that no release names are read without a question, since nothing says which protocol they were made for.

**What a protocol freezes.** On the day a dev id is tagged, `scripts/freeze_paths.py` writes its frozen set into
`srbf.frozen_paths`. The set holds one fingerprint for each method srbf ships, one for each of the two judges, and one for
each repository file the runs depend on. A method's fingerprint (`srbf.answer_path`) covers the code that turns a problem
into its stored answer: the runner, the adapter srbf builds for the method's `model_adapter.type`, the registry entry of
that type, and the worker script with the runner that loads it. It is hashed definition by definition, so a method added
later leaves every other method's fingerprint as it was. The set also pins the draws of every release (the SHA-256 of
each render's manifest and acceptance document). The repository files are the environment locks and build scripts, the
shipped configs, the timing-ladder scripts and the patches srbf applies to methods' code. A config is frozen by its rungs:
a rung added to a sweep keeps every frozen rung and passes, while a changed rung, a dropped one, or any other changed key
fails. Under a frozen dev id, a test fails when anything else in the set moves, and a release (or a published protocol)
without its frozen set fails as well. A method, a lock or a rung added later joins the set (`--add`). A change to a frozen
entry is written with `--update` in the pull request that makes it, so the diff names the methods whose results it touches.
The script writes no set while the runner's or the in-process methods' lock is missing, or while a shipped config names a
method no fingerprint covers (a `package.module:function` type, a worker given by path). A fingerprint covers srbf's code; the libraries srbf calls
(numpy, SimpliPy, symbolic-data) are held by version in the locks, and by behaviour in the request replay
(`srbf.request_replay`). For each method srbf runs in a worker, the replay builds the adapter from the method's first
shipped rung, as `srbf run` builds it, with a recording worker in place of the method. It runs three fixed problems
through it and hashes what the worker received (points, targets, column names, the problem's metadata, the method's
options), what srbf stored from the recorder's fixed answer (the answer as read and spelled, predictions, FVUs), and
the candidates as the run's candidate judge stored them (as written and as read, price, FVUs, status, reason); floats
to 12 significant digits, the fit and judge times left out. The fixed answer has a fraction, powers, a unary inside a
unary, a division and a negative constant, so it reaches the reading and pricing rules a SimpliPy release can change. A change in how srbf hands a method its
problem or reads and judges its answer moves that method's replay digest, whether the change is in srbf's code or in a
library's. The replay takes about 4 s per method and runs wherever the test runs.

The answer replay (`srbf.answer_replay`, `scripts/answer_replay.py`) runs the methods themselves. From a release's run
configs it writes replay configs for a fixed subset of experiments, each at its first rung on its first four problems,
with the release's draws, environments and options, and the results and logs in a directory of their own. The subset
is picked once per release by a rule (`answer_replay.py pick`: of the catalog names sorted, 15 spread evenly from the
formula part and 15 from the data part) and committed (`configs/answer_replay/2026-12.txt`), so every candidate
replays the same 30 experiments; the frozen set holds the list's bytes. `srbf run` runs them, and the
replay keeps each row's answer: as the method wrote it, as srbf read it, whether there is one, and its error class. On
the tag day two runs of the same code on the release's reference partition give the set's `answers` group: per method
the digest of its answers, or `unrepeatable` when the two runs disagree. A method frozen as unrepeatable is held by its
fingerprint and its request replay only. The frozen set names these methods (`srbf.frozen_paths.UNREPEATABLE`), and
`scripts/freeze_paths.py` and `answer_replay.py probe` print them. A later candidate replays the same configs on the same partition, and
`answer_replay.py check` fails when a repeatable method's answers moved or a frozen method is missing; given the
answers of the run that froze them, it names the rows that moved. Every result file names the processor and GPU it ran
on (`system`), and the replay reports them per method: a numerical library can pick its kernels by processor, so a
method's answers can depend on the machine. The test that checks the frozen set leaves this group alone, since a replay
takes the methods' environments and a cluster.

A noise level `s` gives the targets `y + s * std(y) * noise` per side from the stored vector, the same definition as
`noise` without draws, so every noise level of a sweep scales the same vector. Data problems are not noised.

**Every draw lets its own formula be recognized.** With one draw per problem, a draw on which the true formula
cannot be recovered would waste the problem for every method. So each problem's draw is the first of a fixed,
seeded sequence of attempts on which (a) every target is finite and the FVU is defined on the fitting and on the
held-out points, and at some restart (b) the [oracle](models.md#the-oracle) (the ground truth with its constants
refitted; no checkpoint takes part, so a formula over any number of variables is checked) reaches numeric recovery on
the held-out points and (c) the judge recognizes that restart's refitted formula symbolically. The oracle runs restart
by restart, restart `r` from the seed `(seed, r)`, and stops at the first restart that passes both: the check only
asks whether the formula can be recovered from the draw, and the first success answers that. An attempt fails only
when none of its 1,024 restarts passes both (`srbf.oracle.first_recovery`), so that the verdict is the draw's and not
one restart's: where only a product or ratio of a law's constants is fixed by the data, restarts land on different
members of the family of equivalent constants, and the judge recognizes some of them and not others. Each failed
attempt is recorded with the first check it fails: `not_finite` or `fvu_undefined` (a), `no_prediction` or `numeric`
(b), `symbolic` (c), or `time`: an attempt gets at most 1,000 CPU seconds (`srbf.headline.T_MAX`, the end of the
index's time axis), measured on the machine that runs the check and not calibrated to the reference machine, and one
that reaches the cap is stopped there and fails, and the next attempt follows. An attempt whose targets are the same
number on every point of a split fails (a) like any other and the next attempt follows, so a draw on which the
targets vary is preferred; a constant one is kept only as attempt 1 of a problem none of whose attempts is accepted
(ruling of 2026-12-05). Attempts differ only in what the
benchmark leaves to chance (input
points, random constants, per-run values), never in the formula or its fixed constants. This is a deviation from
every benchmark with random values: the points are conditioned on the formula being recoverable from them. A problem
on which no attempt within `max_trials` passes keeps its first attempt and is flagged formula-inherent: what defeats
recovery there is the formula, not the draw. Formulas that are constants by construction and data catalogs are not
checked. `scripts/accept_frozen_draws.py` (`srbf.draw_acceptance`) chooses the attempts and writes the document
symbolic-data renders with. Every problem is an independent task: `--shard K/N` judges every N-th problem of the plan
with a journal of its own, one line per attempt, from which a restarted shard resumes, in the middle of a problem if
it stopped there, and `--merge` writes the document from the shards' journals.

A problem's attempts run one after another, so the longest problem (a formula-inherent one runs all `max_trials`
attempts, each up to the cap) bounds the run's wall time. Every N-th problem in catalog order hands each shard
whatever long problems fall to it; `--longest-first JOURNAL...` orders the plan by each problem's seconds in an
earlier run's journals, longest first, before it is split, so each shard gets an even share of the long problems and
starts them first. The order changes when an attempt is judged, never what it yields: attempt k of a problem draws
from that problem's own seed, restart r from `(seed, r)`, and nothing is seeded by shard, worker or position, so the
document is the same in any layout. The one exception is the time cap. An attempt that reaches it stops at whatever
restart the machine's CPU seconds allow, so two runs (on other machines, under another load, or laid out otherwise)
can stop it at different restarts. It is the one part of a verdict that does not repeat.

The cap counts CPU seconds, so a wall clock that runs fast or slow does not move it.

The document gives every checked problem one of two outcomes: `accepted`, or `formula_inherent` when no attempt within
`max_trials` was accepted, with the kind of each failed attempt (`failures`). No outcome drops a problem. That
includes a problem none of whose attempts passed (a) because its targets are the same number on every point of a
split: in float64 a formula can saturate, underflow or cancel to a constant on the benchmark's inputs. A constant
target is "a problem of the evaluation metric, not the problem itself" (ruling of 2026-12-05). Such a problem keeps attempt 1
and the flag like any other. On the constant split the FVU, R² and the numeric recoveries are undefined, and where it
is the validation split so are symbolic recovery with no number masked and the front area; all of them are left out
of the averages, and the other metrics score the problem ([metrics](metrics.md)). srbf reports no mean squared
error for such a split (ruling of 2026-12-05): it is defined there, but it carries the units of the targets squared,
and the scales that would let it be averaged over problems, the targets' variance or their mean square, are 0 on a
constant target or one that is 0 everywhere.

**Checking the draws again under a new engine.** The judge, the oracle and the compiled formulas all depend on the
SimpliPy engine, so a new engine (new rule files) can change which attempt a problem keeps. The acceptance journal
keeps, for every attempt, what is needed to check that without running the oracle again: the canonical forms the
engine gave the true formula, every refitted formula the judge read with its verdict on it (up to 16 it did not
recognize, and the one it did), and the identity of the judge (the engine's name, a fingerprint of its rule sets and
srbf's judge fingerprint). Keeping it changes no verdict and no choice. `scripts/recheck_acceptance.py` reads the
journals with the new engine:

1. Each attempt is drawn again and the true formula's canonical forms are compared. Where they differ, the oracle
   would fit a different formula, so the problem is listed for the oracle again (`rerun`, reason `truth`).
2. Otherwise the stored refits are judged again with the new engine and each attempt's verdict is recomputed.
3. The choice is made again from those verdicts: it stands (`unchanged`), it changes (`changes`, with the new
   choice), or the journal cannot settle it (`rerun`, reason `undetermined`, with the attempt to start from), for
   example when the new engine does not recognize the refit that was accepted and the restarts after it never ran.

The report lists every problem with its old and new choice and the reason, plus counts; the script exits with status 1
when any choice moves. With the engine the run used, it reports no change. Only the problems it lists need their
acceptance run again and their draws rendered again; the journals, the attempts document and the rendered draws are
not touched.

```
python scripts/recheck_acceptance.py --plan plan.json --journal journals/*.jsonl --engine NEW_ENGINE --out recheck.json
```

A run is refused, before the model loads, when:

- `root` has no `manifest.json`, or `manifest_sha256` is given and differs;
- the render holds no draws of the catalog, or not the `repeat` asked for;
- the draws file is missing, its SHA-256 differs from the manifest, or it names another catalog, repeat or settings;
- `sampling` asks for something else than what was rendered: another `n_support`, `n_validation`, `layout` or
  `max_trials`, more than one problem per expression, another `method` than `iterate`, a noise mixture, or keys
  such as `size`;
- `holdouts` are given (the render is the problem set) or `catalog` is a mapping;
- the output file already holds rows read from other draws, or drawn without draws; `srbf merge` likewise refuses
  shards that read different draws.

Shards address the problems by their position in the render, which is the catalog's order, so `--shard K/N` and a
subset of rows pick the same problems on every machine. Every row records `draws_sha256` (the draws file's SHA-256),
`draws_repeat`, `draws_attempt` (the attempt the problem keeps), `draws_formula_inherent` and `draws_failures` (the kind of each failed attempt), and `__meta__` records the draws under `draws` and as the input `catalog_draws`, so a paired
comparison verifies that both sides read the same file ([Paired comparisons](paired.md#pairing-is-checked)).

Another way to share points is a frozen catalog file: draw the problems once with symbolic-data, save them with
`ProblemCatalog.save`, and give the file as `catalog`. Its SHA-256 is stored with each result as well, but it holds
no noise vector, so every noise level draws its own noise.

#### Download a release's data

[The release's configs](running.md#a-releases-configs) read the draws from `{{ROOT}}/data/draws/<render>` and the
catalogs from `{{ROOT}}/data/catalogs`. These commands put them there, about 2.3 GB in all:

```bash
data="$SRBF_ROOT/data"
for repo in symbolic-data-assets symbolic-data-assets-sa symbolic-data-assets-restricted; do
    # the draws: the formula render (draws/2026-12) and the data part (draws/2026-12-data)
    hf download "psaegert/$repo" --repo-type dataset --include "draws/2026-12/*" --include "draws/2026-12-data/*" \
        --local-dir "$data"
    # the catalogs
    hf download "psaegert/$repo" --repo-type dataset --include "*.yaml" --include "*.npz" \
        --exclude "draws/*" --exclude "corpora/*" --local-dir "$data/catalogs"
done
python scripts/check_release_complete.py --release 2026-12 "$data/draws/2026-12" "$data/draws/2026-12-data"
```

The last command checks the draws. A run checks its catalog itself: it finds the draws by the catalog file's SHA-256, so
a catalog file of another version stops it before the first problem.

### `select`: some problems of a render

`select` reads only the problems of a render that a file names, so an evaluation on a chosen set of problems reads
the same data as a run on the whole render and pays only for the problems it names. It needs `draws`.

```yaml
data_source:
  catalog: erbench-oeis
  sampling: {n_support: 512, n_validation: 512, noise: 0.0}
  draws: {root: "{{ROOT}}/data/draws/2026-12", repeat: 1}
  select:
    file: "{{ROOT}}/selections/problems.csv"   # one line per problem
    sha256: "<the file's SHA-256>"             # required: a file with another hash is refused
```

The file is a CSV with the columns `catalog`, `catalog_version` and `eq_id`; other columns are ignored, except `row`.
One file can list problems of many catalogs: a run keeps the lines of the catalog it reads, by the name and version
the render's manifest gives it, and finds each line's problem by its `eq_id`. A line with a `row` names the problem's
row in the catalog, which the render records with each problem, and the two must agree.

| catalog | catalog_version | row | eq_id |
|---|---|---|---|
| erbench-oeis | 3 | 5 | A001105_alpha1 |
| erbench-oeis | 3 | 21 | A022982_alpha0 |

A problem is never found by its position in the render. A render of a catalog that has more problems than a run takes
holds them at other positions than their catalog rows: Release 2026-12 keeps 1,024 problems of erbench-oeis, and the
two above, catalog rows 5 and 21, are its first two, at positions 0 and 1. A row number read as a position names
another problem, or none.

The problems are read in render order. Shards (`--shard K/N`), `target_size` and a resumed run count positions in the
selection, and each result row keeps its `eval_row_index`, the problem's position in the render, so results of a
selection pair with results of the whole render. `__meta__` records the selection under `select`: the file, its
SHA-256, the catalog and its version, the number of problems and the SHA-256 of their `eq_id` values in render order,
one per line. A result file is continued, and shards are merged, only under the same selection (`select.sha256`);
a run that continues a file written without one, or with another one, stops before its first problem.

A run stops before its first problem, naming what it found, when:

- `select` is not `{file, sha256}`, the file is missing, has another SHA-256 or lacks one of the three columns;
- `draws` is not given;
- the file lists no problem of the run's catalog, or lists it at another version than the render's;
- a line of the catalog has no `eq_id`, repeats one, names one the render does not hold or holds more than once, or
  has a `row` that is not a number, differs from the row the render records, or cannot be checked because the render
  records none.

### `timing_order`: many catalogs in one run

A run that times a budget reads the problems of many catalogs in the sequence of a timing order
([The headline index](headline.md)). `scripts/run_timing_ladder.py --order` writes its config; the block names no
`catalog` of its own:

```yaml
data_source:
  timing_order:
    file: "{{ROOT}}/data/timing_order.json"    # scripts/build_timing_order.py
    sha256: "<the file's SHA-256>"
  plan: "{{ROOT}}/timing/mymethod/plans/000001.json"   # the parts of the order to run, written by the ladder
  catalogs:                                    # every catalog of the order, each with its own data_source and draws
    nguyen: {catalog: nguyen, sampling: {n_support: 512, n_validation: 512, noise: 0.0}, draws: {root: "{{ROOT}}/data/draws/2026-12", repeat: 1}}
```

A row is the one its catalog's own run reads, with the same `eval_row_index`, and names its `catalog`. A plan only grows,
so a result file is continued when its rows are the first rows of the run, read from the same draws; any other file is
refused before the first problem. `__meta__['timing_order']` records the order's file, SHA-256 and seed, the parts run
and the SHA-256 of each catalog's draws. Such a run takes no `--shard`: its fits are timed one at a time on one machine.

### `holdouts`

A list of rules applied to every problem the catalog yields.

- `{exclude: <catalog>}` drops a problem whose skeleton appears in another catalog, for example
  the training prior of the model under test. Skeletons are compared as prefix token sequences
  after variables are renamed canonically and constants are masked.
- `{filter: {finite: true}}` keeps problems whose values are all finite. Other filters:
  `max_complexity`, `n_variables`, `max_variables`.

To verify that a model's training data held out the benchmark expressions, see
[`srbf decontamination`](cli.md#srbf-decontamination).

### `target_size`

Caps the number of rows of a run. With `runner.limit: null` it is also the run's total.

## Sweeping data conditions

Any `sampling` field can carry a `!sweep`, which turns one config into a series of runs over noise
levels or support sizes:

```yaml
data_source:
  catalog: fastsrb
  sampling:
    n_support: 512
    n_validation: 512
    noise: !sweep {name: noise, values: [0.0, 0.001, 0.01, 0.1]}
```

## Bringing your own catalog

Write a `symbolic-data` catalog file, with one entry per expression and the range of each variable, and
point `data_source.catalog` at its path. To share it, publish it to a Hugging Face dataset
repository with a manifest and refer to it as `user/repo:name@version`. The catalog format is
documented in the [`symbolic-data` documentation](https://symbolic-data.readthedocs.io/).

A catalog made from your own arrays (`Problem.from_data`, a `.npz` file) also carries your own names. Call the columns
`v1, v2, ...`, which always works, and write the law in `x1, x2, ...` by column position: a method that runs as a worker
gets the columns' names, and srbf judges every answer in `x1, x2, ...`.

Names of your own, such as `temp, pressure`, need more care. Use letters, digits and underscores only. With any other
character the problem fails with PySR: it refuses the name, or, for a space, writes `my temp` as `my_temp`, a column srbf
doesn't know. PySR also refuses every name that it or SymPy already has, such as `sin`, `E`, `N`, `S`, `beta` or `gamma`,
and the problem fails.

Some names make a right answer count as wrong in some scores:

| Names in the problem | FVU, R², numeric recovery (→ right) | Price (→ right) | Symbolic scores (→ right) |
|---|---|---|---|
| columns `temp, pressure`, law in `x1, x2` | right | right | right |
| law in `temp, pressure`, in `v1, v2` or in `T, P` | right | right | wrong |
| a column called like another one's position that the law uses (`x2, b` or `a, x1`), method that runs as a worker | wrong, unless the worker returns its own predictions | right | wrong |
| the same, E2E or NeSymReS | right | right | wrong |
| a column called like an operator that the law uses (`sin`), method that runs as a worker | none, the problem fails, unless the worker returns its own predictions | none | wrong |
| the same, E2E or NeSymReS | right | none | wrong |

The symbolic scores are the symbolic recoveries, the F1 scores with their precision and recall, the edit distances and the
number of variables; a problem without a law has none. srbf computes a worker's predictions from the formula it returned. A
worker that returns `y_pred` and `y_pred_val` is scored by these ([Adding your method](adapters.md)); of the workers in the package,
PySR's and the example worker do. PySR has no answer to be scored where a column is called like an operator, because it
refuses the name.

srbf warns when a run reads such a problem. In one process, the first problem of each group of scores is explained, the next
one is named with the remark that further problems are concerned, and the others give no line. The warning never refuses a
run.

srbf can only tell what the law uses, so don't call a column like any operator. In two cases it says nothing:

- The law doesn't have the operator, `cos` where the law has `sin`, and a right answer is written with it. All the scores
  are then those of the two rows on operators.
- The problem has no law. FVU, R², numeric recovery and the price are then those of the two rows, for an answer that uses
  the operator. There are no symbolic scores.

If every column is called `x<n>`, the columns keep their names, and the law uses them.
