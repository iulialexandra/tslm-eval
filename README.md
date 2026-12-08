# tslm-eval

A small, working evaluation system for time-series language models. It takes
any stored checkpoint and a suite of benchmarks, cuts the work into pieces,
runs the pieces in parallel on a SkyPilot cluster, and keeps every result in a
form that can be followed from a score down to the single sample behind it.

It is a proof of concept and runs end to end on one laptop, with SkyPilot in
local mode and CPUs only. The model and the benchmark data are small stand-ins
that I wrote so that nothing has to be downloaded. The model is a small
PyTorch module that really trains, and it goes through the system the way a
real one would: its weights are a `state_dict` in a registry, a worker loads
them into the class that the checkpoint names, moves the model to its device
and runs it batch by batch. The parts that the task is about are real: the
planning, the workers, the registry, the stored predictions, the scoring
records and the trace.

## What it does

| The task asks for | How it is done here | See it with |
| --- | --- | --- |
| Run a configurable suite of benchmarks on any checkpoint, using the cluster's compute well | A suite is a YAML file. A run is cut into units of 50 samples, and workers on a SkyPilot cluster take units from a shared queue until it is empty. The replies of a model are stored, so they are reused whenever the same model meets the same samples again. | `tslm-eval submit demo@best full --wait true` |
| Evaluate a model during training and after it | The training job saves a checkpoint and leaves a request file. A watcher picks the request up and runs the evaluation on other compute. A person asks for an evaluation in the same way, so both cases take one path. | `tslm-eval watch`, `sky launch tasks/train.yaml`, `tslm-eval submit` |
| Trace from a score to the raw samples | One record is kept per sample, and a benchmark's score is the plain average of its records. | `tslm-eval trace`, `sample`, `diff` |
| Store selected models and evaluate them again later | Every checkpoint has a fixed id that contains a hash of its model class, its arguments and its weights. `latest` and `best` are names that point at ids, with a history. The weights of a checkpoint that has lost against `best` can be pruned, and its predictions and scores stay. | `tslm-eval models`, `scores`, `pin`, `register` |

## How it works

Everything that the processes share is one directory tree, the store. On a
cloud it would be a bucket or a shared volume. Here it is a folder that is
mounted into every pod.

```
 training job ──► models/<id>/         a checkpoint, never changed again
      │           aliases/<run>/       latest, best: names that point at ids
      └─────────► requests/            "evaluate model M on suite S"
                      │
                  watcher              plans the run, keeps workers running,
                      │                closes the run when its units are done
                      ▼
                  runs/<run>/plan.json ──► units/<key>/unit.json + queue/
                                               │
        worker   worker   worker  ...  each claims the next free unit, runs
                                       the model and writes one prediction
                                       per sample
                                               │
                  watcher  ◄────────── units/<key>/predictions.jsonl
                      │                scores every prediction when the
                      ▼                run is closed
                  runs/<run>/records/<benchmark>.jsonl  ──►  scores.json
```

The work is split the way an evaluation framework splits it when predictions
are computed once and evaluated offline. A **worker** only runs the model and
stores what it replied. The **scores** are computed afterwards from the
stored replies, when the watcher closes the run. Running a model is the
expensive part and needs the GPUs. Scoring is cheap and changes more often.
Kept apart, a changed metric never costs a forward pass.

A **unit** is one model on one range of samples of one dataset version. Its
key is a hash of exactly those things, which are what the replies depend on.
This one decision gives three properties. A request that is sent twice costs
nothing the second time. The small suite that runs during training is a
prefix of the full suite, so a full evaluation of a checkpoint that was
already tested only computes what is missing. And when the scoring code
changes, raising its version gives every run a new id but leaves the units as
they are, so the new run scores the stored replies again and no model runs.
That also holds for a checkpoint whose weights were pruned.

A worker takes a unit by creating a claim file, `claim-000.json`, which the
file system allows exactly one process to do. No coordinator hands out work.
While it runs, the worker refreshes its claim after every batch. If a worker
dies, its claim goes stale, and after a lease of 60 seconds the unit is free
for the next claim, `claim-001.json`, which again only one worker can create.
A unit that has been started three times without a result is given up, and
its run is closed as failed with the reason. Asking for the run again retries
those units. A unit that is run twice gives the same predictions both times,
as long as both workers use the same batch size, which the workers of the
watcher do. With another batch size a few forecasts differ in their last
digit.

A **model** is a subclass of `BaseModel`, which is a `torch.nn.Module`. A
subclass says three things about its model family: how the network is built
(`load_model`), how a batch of prompts becomes the tensors the network takes
(`format_inputs`), and how the network is run and its output becomes replies
(`model_forward`). A prompt and a reply are both lists of text and series in
any order, so a reply can hold a forecast and a sentence at once. A
checkpoint in the registry is the `state_dict` of the model next to its class
path and its arguments. A worker imports that class, builds the model, loads
the weights, moves the model to its device, puts it into evaluation mode and
calls it without gradients on batches from a `DataLoader`. The batch it hands
to the model holds the prompts and nothing else, so no model can see a
reference answer. The worker keeps the model in memory, so a checkpoint is
loaded once per worker and not once per unit.

The **watcher** is the only process that talks to SkyPilot. It repeats three
steps: plan new requests, make sure enough workers run for the units that
wait, and close the runs whose units are all done. What it knows is in the
store, so it can be stopped and started again at any point. A request it
cannot plan, whatever the reason, is set aside in `requests/rejected/`
together with the reason and does not stop it.

A **score** between 0 and 1 is given to every single reply, and a benchmark's
score is the average over its samples. A reply that cannot be read, for
example one without a forecast or with a value that is not a number, scores 0
and is counted, because a language model that answers in the wrong format has
failed the task. A forecasting reply holds a series and a word, and each of
them is worth half of the score. Closing a run writes one record per sample
into `runs/<run>/records/`, and every number in `scores.json` is an average
over those lines.

`best` belongs to the suite that first set it, here the small suite that runs
during training. A result from another suite never moves it, because scores
from different suites cannot be compared. A changed scorer version gives a
suite a new id, so after such a change `best` stays where the old scoring put
it until its file in `aliases/<run>/` is deleted.

With `--prune true` the watcher deletes the weights of a checkpoint once the
checkpoint has lost. That means it has scores on the suite of `best`, and it
is neither `best` nor `latest` nor kept under a name of its own. Its
predictions and scores stay. A checkpoint whose run failed has not lost yet,
so asking for the run again still finds its weights. A training run loses no
weights at all while it has no `best`, or while its `best` is a checkpoint
that was pruned before, which a change of the scoring code can lead to.

## Commands and configuration files

The command line is built from one class, `Interface`. Its methods are the
sub-commands, their parameters are the options, and the help texts are their
docstrings. A parameter that is an object, such as the datasets to write, the
model to register or the backend that runs the workers, is described by its
class path and its arguments, on the command line or in a YAML file that is
given with `--config`:

```yaml
# configs/watch/skypilot.yaml
backend:
  class_path: tslm_eval.core.backends.skypilot.SkyPilotBackend
  init_args:
    cluster: eval-pool
    sim_ms: ${oc.env:SIM_MS, 20}
```

A value can come from the environment, as `sim_ms` does here. This is how the
SkyPilot task of the training job hands over its settings: `envs` in
`tasks/train.yaml` sets them, and `configs/training/toy.yaml` reads them. A
checkpoint remembers its model in the same notation, so the description of a
model in a configuration file and the one in the registry look alike.

There are three kinds of YAML files in the repository:

| Folder | What a file describes | Read by |
| --- | --- | --- |
| `configs/` | The objects of one command: datasets, a model, the trainer, a backend | `tslm-eval <command> --config` |
| `suites/` | Which benchmarks to run and how much of each | `tslm-eval submit`, and the watcher when it plans |
| `tasks/` | A SkyPilot task: resources, setup and the command to run | `sky launch`, and the SkyPilot backend |

## How SkyPilot is used

`tasks/eval-pool.yaml` describes a cluster of three nodes with two CPUs each.
The watcher launches it on the first request (`sky launch`) with an autostop
of ten idle minutes, after which SkyPilot removes the pool, and launches it
again when a later request finds no pool. SkyPilot runs the setup of a cluster
as the first job on it, and `sky launch` returns before that job is done. The
watcher therefore waits for that job before it submits workers, so that no
worker starts on a node where the package is not installed yet. Workers are
submitted to the pool as jobs (`sky exec`), and SkyPilot spreads them over the
nodes. The watcher never runs more workers than the pool has room for: one per
GPU if the pool has GPUs, and one per CPU otherwise. A worker tells PyTorch to
use one CPU thread, because the other CPUs of its node belong to other
workers. A worker leaves when there has been nothing to take for a while,
which frees its place.

Submitting a job through SkyPilot takes a few seconds. That is the reason a
worker is a long-lived job that takes many units, and not one job per unit.

The training job (`tasks/train.yaml`) is a separate SkyPilot job on its own
resources. It makes two calls per checkpoint, one that saves it and one that
leaves a request. Both return at once, and it never waits for an evaluation.

The setup of the pods installs the package and PyTorch. On the CPU pods it
takes the CPU-only build of PyTorch, which is about a third of the size of
the default build (159 MB instead of 454 MB for these pods). In local mode
the downloaded packages are kept in a folder of the node, so a pool that is
created again does not download them again.

These are the times I measured on my laptop in a run from an empty store, with
the model pretending to need 20 ms per sample:

| What | Model time | Time from request to score |
| --- | --- | --- |
| Small suite (500 samples in 10 units), pool not yet created | 10.1 s | 77 s: SkyPilot needs about 30 s to create the three nodes, their setup another 30 s to install PyTorch and the package, and six worker jobs 11 s to be accepted |
| Small suite for the first checkpoint of a training run, pool up but no worker running | 10.1 s | 21 s, most of it SkyPilot accepting six worker jobs. The second checkpoint arrived in that time and took 10 s |
| Small suite during training, six workers already running | 10.1 s | 4.5 to 5.4 s |
| Full suite (2,000 samples in 40 units) on a checkpoint that had run the small suite, workers already running | 40 s, of which 10 s reused | 6.3 to 6.5 s |
| The same full suite, pool up but no worker running | 40 s, of which 10 s reused | 21 s |

The first request pays for the pool. Creating it took a bit more than a minute
in that run, which is about as long as the whole toy training job runs, so the
walk-through below asks for the baseline first and starts the training when
the pool is there. How long a new pool takes depends on the network, because
every new pod downloads what it lacks. The very first pool after
`make cluster` took three minutes, because its pods had to download PyTorch
before the cache held it. In another run a new pool took five and a half
minutes although PyTorch was in the cache, because the installation of
SkyPilot's own dependencies in the pods waited three and a half minutes for
the package index. The evaluations took the same time in all of these runs. A
real training run is much longer than the start of a pool, so there only the
scores of the first checkpoint would arrive late.

Two things I checked and one I could not. When I cancelled a worker job in the
middle of a run, the watcher started another one and the run finished.

The autostop is not reliable on my laptop. The idle pool removed itself after
ten minutes in one test, and in another it was still up after twenty-two.
SkyPilot stores the boot time of the machine with the autostop setting and
ignores the setting once the boot time reads differently. In the virtual
machine under the local cluster the clock is corrected so often that the boot
time had shifted by five seconds within that time. When I set the autostop
again, to one minute, the pool was gone a minute and a half later, so the
mechanism works as long as the boot time holds still. On the laptop I remove
the pool by hand, and on a real cluster this is one of the first things I
would check.

What I could not test on a laptop is anything with GPUs: the worker's choice
of `cuda`, the counting of the pool's room in GPUs, and SkyPilot's queueing by
GPU, of which its documentation says that a job waits until the GPUs it asks
for are free. For CPU-only jobs it does not hold jobs back, since eight one-CPU
jobs all started at once on the six-CPU pool, so here the watcher's own limit
is what keeps the pool from being oversubscribed.

## Try it

Run all commands from the repository folder. The store is `./store` unless
`--store` or `TSLM_EVAL_STORE` says otherwise.

Without a cluster, with workers as local processes:

```bash
make setup        # virtual environment, the package with PyTorch, SkyPilot, the development tools
make test         # 404 tests, about 40 seconds
make demo-local   # train 8 checkpoints while a watcher evaluates them, print the score table
```

`make setup` uses `uv` if it is installed, and otherwise a `python3` of version
3.10 or newer. Every command imports PyTorch, so even a short one takes two
to three seconds.

With SkyPilot in local mode. This needs Docker, `kind` and `kubectl`, and on
macOS also `socat` and `netcat`, which SkyPilot uses to reach the pods.

```bash
make cluster      # a one-node kind cluster with the store mounted, enabled in SkyPilot
source .venv/bin/activate
tslm-eval reset --yes true
tslm-eval prepare --config configs/data/synthetic.yaml     # the five benchmark datasets
tslm-eval register --config configs/models/baseline.yaml   # the reference model
```

`make cluster` does what `sky local up` does and adds one thing, a mount of
the store folder into the node, so that the laptop and the pods see the same
files. A yes-or-no option is written with its value, as in `--yes true`.

Terminal 1, the watcher:

```bash
tslm-eval watch --config configs/watch/skypilot.yaml --prune true
```

Terminal 2. The first request makes the watcher create the pool. That took
between one and six minutes when I measured it, depending on what the pods
had to download and how fast the network was, so the reference model goes
first. `--wait true` prints its scores when they are there:

```bash
tslm-eval submit baseline@latest smoke --wait true
```

Then a training job, launched as a SkyPilot job:

```bash
sky launch -c train tasks/train.yaml -y -d   # -d returns the terminal; `sky logs train` shows the epochs
```

While it trains, the watcher prints one line per planned and finished run,
`sky queue eval-pool` shows the worker jobs, and the score table fills up:

```bash
tslm-eval scores --run demo
```

```
step  model                  anomaly  forecast  localize  shapes  signal-qa  score  weights  names
1     demo-step001-87ab876c  0.600    0.631     0.384     0.330   0.970      0.583  pruned
2     demo-step002-abcc7ac4  0.810    0.663     0.383     0.360   0.920      0.627  pruned
3     demo-step003-4dbe8d0f  0.840    0.677     0.490     0.440   0.910      0.671  kept     best
...
8     demo-step008-c9adb544  0.640    0.740     0.338     0.590   0.860      0.634  kept     latest
```

After training, any stored model can be evaluated again, by id or by name, in
the same way as the baseline before:

```bash
tslm-eval submit demo@best full --wait true
```

A checkpoint that was saved somewhere else enters the registry with its
`state_dict` file and a description of its model, and is then evaluated like
any other:

```bash
RUN=imported tslm-eval register --config configs/models/toy.yaml --checkpoint weights.pt
```

### Following a bad score down to its cause

The toy training job has a switch that injects a labelling bug from epoch 7
on (`FAULT_FROM` in `tasks/train.yaml`). It is there so that the trace has a
real regression to find. The anomaly score of the last checkpoint is far below
that of the best one, and these three commands show why.

```bash
tslm-eval trace demo@latest --benchmark anomaly
tslm-eval diff demo@best demo@latest anomaly
tslm-eval sample demo@latest anomaly anomaly-000024
```

`trace` breaks the score down by the tags of the samples. `diff` compares two
checkpoints on the same samples and sorts the tags by how much they lost:

```
score A 0.840 -> B 0.640: 20 samples got worse, 0 got better, 80 unchanged

slice             n   A      B      change
kind=dip          18  0.667  0.000  -0.667
size=large        24  1.000  0.625  -0.375
size=small        36  0.556  0.250  -0.306
kind=spike        27  0.630  0.333  -0.296
kind=level shift  15  1.000  1.000  +0.000
kind=none         40  1.000  1.000  +0.000
...
```

Every dip is now missed, which points at what the training data says about
dips. Spikes suffer too, because a model that is taught that dips are no
anomalies becomes more reluctant to say yes at all. `sample` then shows one
of them: the raw prompt with the series drawn in the terminal, the expected
answer, the model's reply, and the files and ids that the result came from
(dataset version and row, model id, class and hash, unit, worker and device,
the file with the reply and the file with the record).

The localisation benchmark shows a weakness that I did not inject. The toy
model finds one kind of event and misses the other. `demo@best` finds a stuck
sensor (0.67) but not a noisy stretch (0.27), and `demo@latest` the other way
round (0.08 and 0.66), because one linear rule cannot ask for both more and
less variation than usual.

The pool keeps the code it was created with. After a change to the package,
`sky down eval-pool -y` makes the watcher create a fresh pool on the next
request. When you are done, `make cluster-down` removes the two SkyPilot
clusters of this project and the local Kubernetes cluster.

## From this to the real cluster

| Here | On the GPU clusters |
| --- | --- |
| A folder mounted into a kind node | A bucket or a shared volume. `core/storage/store.py` holds every file operation, the reading and writing of checkpoints included, so it is the one file to rewrite. The exclusive create behind a claim becomes a conditional write, which S3, GCS and Azure Blob Storage offer. |
| `resources: {cpus: 2}` in `tasks/eval-pool.yaml` | `accelerators: H200:1` in the pool and in the worker task, spot instances, and fractional GPUs for small models. The watcher then counts the room of the pool in GPUs, and a worker runs its model on `cuda`. The `config` block with the local mounts goes away. |
| PyTorch installed by the setup of the pods | An image that already holds PyTorch and the model code, so that a node is ready as soon as it is up. |
| A fixed pool with autostop | A SkyPilot pool that scales between zero and a maximum with the length of the job queue. |
| The watcher on the laptop | A task next to the trainer in one SkyPilot job group. SkyPilot's documentation describes this as the eval-watcher pattern. It needs a shared API server, because a job can only launch other jobs through one, which is why the watcher runs on the laptop in local mode. |
| Generated datasets, addressed as `org/name@version` | TimeNet dataset versions. `StoredDataset` in `core/data/datasets/stored.py` is the dataset a worker reads, and it would call the TimeNet reader with the same dataset version and the same range of rows. The tags come from the task's annotations. |
| `ToyTSLM` and a rule-based baseline | One subclass of `BaseModel` per model family, for example around an OpenTSLM variant: `load_model` builds the network, `format_inputs` turns the prompts into its batch format, and `model_forward` calls its generation. The class can live in any package, because a checkpoint names it by its import path. |
| A toy training loop that calls `registry.register` and `submit_request` after every epoch | The same two calls wherever the real training loop saves a checkpoint, for example in a checkpoint callback. |
| Predictions and records as JSON lines | Parquet, so that millions of rows can be queried without loading them. |

## What is left out

- The model and the data are toys, and the 20 ms per sample is a sleep. The
  times above say that the system distributes work, not how fast a real model
  would be.
- Units have a fixed number of samples. With real models they should be cut by
  an estimate of their cost, for example tokens, so that all units take about
  as long.
- A worker looks through the whole queue to find a free unit. That is fine for
  hundreds of units and too slow for millions.
- The lease must be longer than the slowest batch and the slowest model load,
  because the heartbeat is sent between them. It also compares clocks of
  different machines, so they have to agree to within the lease.
- A worker that dies holding a unit delays that unit by the lease. A slow
  worker whose claim ran out may finish the same unit as its replacement,
  which costs compute and changes no result.
- Scores have no confidence intervals. With 100 samples per benchmark, `best`
  can move on noise.
- There is one watcher. A second one started by mistake plans and closes the
  same runs to the same files, but both would start workers.
- The watcher scores a run when it closes it. That is quick for thousands of
  samples. For millions, scoring should be a job of its own, like a unit.
- A model is never run again on the same samples. The key of a unit covers the
  weights and the arguments of a model, but not the code of its class. After a
  change to how a class formats its inputs or writes its replies, the stored
  predictions of its checkpoints are stale, and nothing notices that.
- Attempts are counted per unit and not per worker. A worker whose environment
  is broken, for example one that cannot load any checkpoint, fails every unit
  it takes and uses up their attempts. The run is then closed as failed with
  the reasons, and asking again retries it, but nothing takes such a worker
  out of service.
- While the watcher submits worker jobs it waits for SkyPilot to accept them,
  and plans and closes nothing in that time.
- A checkpoint is read and written as one piece in memory. Weights of many
  gigabytes should be streamed to and from the store instead.
- A checkpoint id is a hash of the weights. The same training on another
  platform or with another version of PyTorch gives weights that differ in
  the last digits, and so other ids. The ids in this file are the ones from
  the pods.
- The stand-in models stack the series of a batch only when they have the
  same length. A real model pads them, which is what `format_inputs` is for.

## The code

The package has three layers, and each one only knows the layers below it.

```
configs/              the objects of the commands, by class path and arguments
suites/               the benchmark suites
tasks/                the SkyPilot tasks
src/tslm_eval/
    cli/              the command line, built from the interface
    interface/        Interface, the commands as methods
    timeseries/       what is specific to the tasks, including the stand-ins
        data/datasets/    the five generated benchmarks
        metrics/          one scorer per task type
        models/           the toy model, the baseline, the extraction of the final answer
        training/         the toy training loop
    core/             the evaluation system
        storage/          the shared directory tree, atomic writes, the exclusive create
        data/             text and series segments, datasets, the collate function, the dataloader
        models/           the model wrapper base class, loading and saving of weights
        metrics/          the scorer interface, the score of one reply, the aggregation
        registry/         checkpoint ids, names, pruning
        evaluation/       requests, suites, units and claims, the planner, the worker, the watcher
        backends/         where workers run: local processes or SkyPilot
        reporting/        scores, trace, sample, diff, status, models
        utils/            hashing, class paths, the registry class, the base of the stored records
```

`core` holds the contract that every model and every task shares: prompts
and replies of text and series, samples, batches and the wrapper base class.
It never imports `timeseries`. It finds the scorer of a task type in a
registry, which `timeseries` fills when it is imported, and it finds the
class of a model by the import path that its checkpoint remembers. A new task
type is a scorer with `@scorer_registry.register(...)`, and a new model
family is a subclass of `BaseModel`. `core/backends/skypilot.py` is the only
file that imports SkyPilot, and only the machine that runs the watcher needs
it.

The code follows PEP 8 and the Google Python Style Guide with lines of at most
100 characters. Everything is type-annotated, and every public module, class,
function and constant has a Google-style docstring.

Errors propagate. A command that a person types ends with the message of an
error that the person can act on, such as a model that is not registered. The
three commands that run as processes of the system, `watch`, `worker` and
`train`, keep the traceback. Four places catch any error on purpose and write
it down instead, because one failure must not stop the rest: a request that
cannot be planned, a unit that fails in a worker, a run that cannot be closed,
and a call into SkyPilot. The reports go to standard output, and the log lines
of the watcher, the workers and the training job go to standard error.

```bash
make fmt      # format the code and sort the imports (ruff)
make lint     # format, style and programming errors (ruff)
make check    # static types (pyright)
make test     # the tests
nox           # the same four in environments of their own; types and tests on Python 3.10, which the pods run
```

The tests in `tests/tslm_eval/` mirror the source tree. They check the
properties the design depends on. Only one of eight processes gets a free
unit, and only one gets an abandoned one, also when a rival claims the unit
between the look at it and the claim. A unit is given up after three attempts,
the run is closed as failed, and asking again retries it. The watcher notices
an abandoned unit, and it carries on after a request file of any content. The
SkyPilot backend waits for the setup of the pool before it submits workers. A
worker runs a model in evaluation mode and without gradients, and it writes
predictions and no scores. A benchmark's score is the average of the records
of its run, and no malformed reply can raise an error. A changed scorer
version gives a new run that reuses every prediction, and a pruned checkpoint
can still be scored on samples it has seen. A registered model comes back with
the same class, arguments and weights. `best` is not moved by a score from
another suite, and pruning spares a checkpoint until it has lost against
`best`. A worker that outlives an emptied store leaves nothing in the next
one. Every command line in the tests gives arguments that its method of the
interface takes, and every configuration file builds the objects it describes.
Training is deterministic on one machine, so the same settings give the same
checkpoint ids there. One test runs training, evaluation, trace and reuse from
start to finish with real worker processes.

The tests of the SkyPilot backend put a stand-in in the place of SkyPilot and
need no cluster. Where SkyPilot is not installed, as in the test session of
nox, they are skipped.
