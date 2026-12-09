# tslm-eval

This repository is a small, working evaluation system for time-series language
models. You give it a stored checkpoint and a suite of benchmarks. It cuts the
evaluation into small pieces, runs those pieces in parallel on a SkyPilot
cluster, and stores every result in such a way that a score can be followed
back to the individual samples behind it.

It is a proof of concept that runs from start to finish on one laptop, with
SkyPilot in local mode and CPUs only. The model and the benchmark data are
small stand-ins, so that nothing has to be downloaded. The stand-in model is
still a PyTorch module that really trains, and it takes the same path through
the system that a real model would take. The parts that the task is about are
real, namely the planning, the workers, the registry, the stored predictions,
the scoring records and the trace.

## Run the demo in five minutes, without a cluster

The quickest way to see the system work needs only Python. In this mode the
workers are plain processes on your machine instead of jobs on a SkyPilot
cluster, and everything else is the same code. You need `uv`, or a `python3`
of version 3.10 or newer, and you run all commands from the repository folder.

```bash
make setup        # creates .venv and installs the package with PyTorch, SkyPilot and the development tools
make test         # runs the 404 tests, in about a minute
make demo-local   # trains 8 checkpoints while a watcher evaluates them, in about half a minute
```

`make setup` takes a few minutes the first time, because it downloads PyTorch.
`make demo-local` then does five things in a row. It generates the five
benchmark datasets, registers a rule-based reference model, which I call the
baseline, starts a toy training job in the background, starts the watcher that
evaluates every checkpoint as soon as it is saved, and prints the score table
at the end.

Every checkpoint is evaluated on the small suite, `smoke`, which takes the
first 100 samples of each of the five benchmarks and cuts them into ten units
of 50 samples. The suite `full`, which comes later, takes all 400 samples of
each benchmark.

While it runs, the lines of the training job, the watcher and the workers
appear mixed in one terminal. The training job saves a checkpoint after every
epoch and asks for an evaluation. It never waits for the answer. The watcher
plans each evaluation, starts four workers, and reports every score when it is
there. A worker prints one line for every unit it finishes, and the excerpt
below leaves out all but one of those lines.

```
09:44:49  watching /path/to/tslm-eval/store (backend local, up to 4 workers)
09:44:51  epoch 1/8: saved demo-step001-bd30fb87, asked for evaluation on 'smoke'
09:44:52  planned   demo-step001-bd30fb87--smoke-0bc055d0: 10 units, 0 reused (training)
09:44:52  workers   0 -> 4 on local (10 units left)
09:44:52  epoch 2/8: saved demo-step002-389422ee, asked for evaluation on 'smoke'
09:44:53  planned   demo-step002-389422ee--smoke-0bc055d0: 10 units, 0 reused (training)
09:44:53  [my-laptop-22977] unit f5f3014eae58e6d0 done: 50 samples in 0.272s
...
09:44:54  finished  demo-step001-bd30fb87--smoke-0bc055d0: score 0.583, 2.9s after the request, 2.7s of model time  -> new best
...
09:44:55  finished  demo-step002-389422ee--smoke-0bc055d0: score 0.627, 2.7s after the request, 2.7s of model time  -> new best
09:44:55  pruned    weights of demo-step001-bd30fb87 (predictions and scores kept)
...
```

The last thing it prints is the score table of the training run, with one row
per checkpoint and one column per benchmark.

```
run 'demo' on suite 'smoke'

step  model                  anomaly  forecast  localize  shapes  signal-qa  score  weights  names
----  ---------------------  -------  --------  --------  ------  ---------  -----  -------  ------
1     demo-step001-bd30fb87  0.600    0.631     0.384     0.330   0.970      0.583  pruned
2     demo-step002-389422ee  0.810    0.663     0.383     0.360   0.920      0.627  pruned
3     demo-step003-967b3ee0  0.840    0.677     0.490     0.440   0.910      0.671  kept     best
4     demo-step004-6f82c11a  0.840    0.685     0.480     0.450   0.900      0.671  pruned
5     demo-step005-c99f373c  0.810    0.703     0.329     0.550   0.940      0.666  pruned
6     demo-step006-772fe03b  0.780    0.719     0.329     0.480   0.960      0.654  pruned
7     demo-step007-ee4f4ae6  0.630    0.732     0.338     0.440   0.900      0.608  pruned
8     demo-step008-80377247  0.640    0.740     0.338     0.590   0.860      0.634  kept     latest
```

You should get the same scores. The score is highest at step 3, which becomes
`best`. From epoch 7 on the toy training job injects a labelling bug, and the
anomaly column falls from 0.780 to 0.630. The bug is there on purpose, so that
the tracing commands further down have a real regression to find. The six
checkpoints that are neither `best` nor `latest` have lost their weights, and
their predictions and scores are kept.

The eight characters at the end of a model id are a hash of the trained
weights. Training on another operating system or another version of PyTorch
gives weights that differ in their last digits, so your ids will end
differently from the ones above, and the scores will not.

After the demo the store holds everything, and you can go on from there. Steps
6 and 7 of the next section, which evaluate a stored model again and trace a
bad score, work the same without a cluster. The `make` targets find the
`tslm-eval` command inside `.venv` by themselves, whereas a terminal only
finds it after the environment has been activated, which has to be done once
in every new terminal. Only `submit` needs a running watcher. Without a
cluster it is started in a first terminal like this, and it runs until you
stop it with Ctrl-C.

```bash
source .venv/bin/activate
tslm-eval watch --config configs/watch/local.yaml
```

The commands of steps 6 and 7 then go into a second terminal. The scores are
the same as on the cluster. The times are shorter, because the local watcher
starts one worker per CPU and does not pretend that the model needs 20 ms per
sample.

## Run the demo on SkyPilot

This is the same flow with the workers as jobs on a SkyPilot cluster. SkyPilot
runs in local mode, on a small Kubernetes cluster inside Docker. Besides
`make setup` from above, it needs Docker, `kind` and `kubectl`, and on macOS
also `socat` and `netcat`, which SkyPilot uses to reach the pods. From an
empty store the whole walk-through takes between five and ten minutes, and
most of that is the one-time creation of the worker pool in step 3.

**Step 1. Create the cluster and fill the store.**

```bash
make cluster      # a one-node kind cluster with the store mounted, enabled in SkyPilot
source .venv/bin/activate
tslm-eval reset --yes true
tslm-eval prepare --config configs/data/synthetic.yaml     # the five benchmark datasets
tslm-eval register --config configs/models/baseline.yaml   # the baseline
```

`make cluster` does what `sky local up` does and adds one thing, which is a
mount of the store folder into the node, so that the laptop and the pods see
the same files. `prepare` prints one line per dataset with its version and
checksum, and `register` prints the id of the baseline,
`baseline-step000-24943e9f`. `reset` empties the store, and an on/off option
such as `--yes` always needs `true` or `false` after it in this tool.

**Step 2. Start the watcher in a first terminal.** It keeps running for the
rest of the demo, and it is the only process that talks to SkyPilot.

```bash
tslm-eval watch --config configs/watch/skypilot.yaml --prune true
```

```
23:07:41  watching /path/to/tslm-eval/store (backend skypilot, up to 6 workers)
```

**Step 3. Ask for a first evaluation in a second terminal.** I ask for the
baseline first, because the first request makes the watcher create the pool of
worker nodes, and that takes a while. With `--wait true` the command waits and
prints the scores when they are there.

```bash
source .venv/bin/activate
tslm-eval submit baseline@latest smoke --wait true
```

In the first terminal the watcher shows what happens in the meantime. Between
its `launching` line and its `is set up` line it passes on SkyPilot's own
output and the log of the setup, which are left out here.

```
23:07:46  planned   baseline-step000-24943e9f--smoke-0bc055d0: 10 units, 0 reused (manual)
23:07:47  launching SkyPilot cluster 'eval-pool' ...
...
23:08:45  SkyPilot cluster 'eval-pool' is set up
23:08:54  workers   0 -> 6 on skypilot (10 units left)
23:09:01  finished  baseline-step000-24943e9f--smoke-0bc055d0: score 0.535, 75.8s after the request, 10.2s of model time
```

The second terminal confirms the request at once. When the scores are there it
prints them, with one line per benchmark and a suggestion for the next command.

```
asked for baseline-step000-24943e9f on suite 'smoke'

model   baseline-step000-24943e9f
run     baseline-step000-24943e9f--smoke-0bc055d0
score   0.535  = average of the 5 benchmark scores below
cost    75.81s from request to score; 10.15s of model time behind the score; 0 units reused from earlier runs

benchmark  task                n    score  unparsed  more                                     dataset
---------  ------------------  ---  -----  --------  ---------------------------------------  ---------------------
anomaly    anomaly_detection   100  0.550  0         precision 1.000, recall 0.250, f1 0.400  synth/anomaly@1.0.0
forecast   forecasting         100  0.560  0         mase 4.706, label_accuracy 0.890         synth/forecast@1.0.0
localize   localization        100  0.366  0         hit_rate 0.310                           synth/localize@1.0.0
shapes     classification      100  0.200  0                                                  synth/shapes@1.0.0
signal-qa  question_answering  100  1.000  0                                                  synth/signal-qa@1.0.0

next    tslm-eval trace baseline-step000-24943e9f --suite smoke --benchmark anomaly
```

In the run above the pool was ready after one minute. When I measured it at
other times it took between one and six minutes, depending on what the pods
had to download and how fast the network was. Once the pool is up and workers
are running, an evaluation takes a few seconds.

**Step 4. Launch a training job as its own SkyPilot job.**

```bash
sky launch -c train tasks/train.yaml -y -d
```

The option `-d` gives the terminal back as soon as the job is submitted, and
`sky logs train` shows the epochs. The job trains for eight epochs of ten
seconds each, saves a checkpoint after every epoch and leaves a request for
its evaluation. The first checkpoint appears about a minute after the launch,
because the pod first installs the package and the job then trains its first
epoch. Until the first evaluation is finished, `tslm-eval scores --run demo`
answers `run 'demo' has no finished evaluation on suite 'smoke' yet`, which is
expected and not an error.

**Step 5. Watch the evaluations happen during training.** The watcher prints a
`planned` line and a `finished` line for every checkpoint, a few seconds
apart. `sky queue eval-pool` shows the six worker jobs, `tslm-eval status`
shows the requests, the queue and the runs, and the score table fills up while
training is still running.

```bash
tslm-eval scores --run demo
```

At the end it is the table from the first section, with these ids, which are
the same in every run on the pods. The rows of steps 4 to 7 are left out here.

```
run 'demo' on suite 'smoke'

step  model                  anomaly  forecast  localize  shapes  signal-qa  score  weights  names
----  ---------------------  -------  --------  --------  ------  ---------  -----  -------  ------
1     demo-step001-87ab876c  0.600    0.631     0.384     0.330   0.970      0.583  pruned
2     demo-step002-abcc7ac4  0.810    0.663     0.383     0.360   0.920      0.627  pruned
3     demo-step003-4dbe8d0f  0.840    0.677     0.490     0.440   0.910      0.671  kept     best
...
8     demo-step008-c9adb544  0.640    0.740     0.338     0.590   0.860      0.634  kept     latest
```

**Step 6. Evaluate a stored model again after training.** Any stored model can
be asked for by its id or by a name such as `demo@best`, in the same way as
the baseline in step 3. Here the best checkpoint runs the suite `full`, which
has four times as many samples as `smoke`.

```bash
tslm-eval submit demo@best full --wait true
```

These are two lines of the result.

```
score   0.676  = average of the 5 benchmark scores below
cost    6.1s from request to score; 40.46s of model time behind the score; 10 units reused from earlier runs
```

The watcher prints `40 units, 10 reused` for this run. The first hundred
samples of every benchmark were already evaluated during training, so only the
other thirty units are run.

`tslm-eval models` lists every checkpoint with its names and with whether its
weights are kept. `tslm-eval pin demo@best release` gives a checkpoint a name
of its own, which also protects it from pruning. A request that a person sends
moves `best` only with `--promote true`.

**Step 7. Follow a bad score down to its cause.** The anomaly score of the
last checkpoint (0.640) is far below that of the best one (0.840), and three
commands show why.

```bash
tslm-eval trace demo@latest --benchmark anomaly
tslm-eval diff demo@best demo@latest anomaly
tslm-eval sample demo@latest anomaly anomaly-000024
```

`trace` breaks the score of one benchmark down by the tags of its samples and
lists the samples with the lowest scores. `diff` compares two checkpoints on
the same samples, sorts the tags by how much they lost and lists the samples
that dropped the most. This is the middle part of its output.

```
score A 0.840 -> B 0.640: 20 samples got worse, 0 got better, 80 unchanged

change by tag, largest drop first
slice             n   A      B      change
----------------  --  -----  -----  ------
kind=dip          18  0.667  0.000  -0.667
size=large        24  1.000  0.625  -0.375
size=small        36  0.556  0.250  -0.306
kind=spike        27  0.630  0.333  -0.296
kind=level shift  15  1.000  1.000  +0.000
kind=none         40  1.000  1.000  +0.000
size=-            40  1.000  1.000  +0.000
```

Every dip is now missed, which points at what the training data says about
dips, and that is exactly the bug that was injected. Spikes suffer too,
because a model that is taught that dips are no anomalies becomes more
reluctant to say yes at all. `sample` then shows one of the missed dips with
everything that belongs to it.

```
sample    anomaly-000024  (kind=dip size=large)

prompt
  text    Vibration of a pump, one value per second:
  series  ██▆▄▄▅▇██▇▆▄▁▄▆███▆▄▄▅▆██▇▆▄▄▅▆███▆▅▄▄▇▇█▇▆▄▄▄▆███▆▄▄▅▇███▆▅▄▅▇█  (128 values, -3.98 to 1.23)
  text    Is there an anomaly in this signal? Answer yes or no.

expected
  answer  yes

model replied
  text    Answer: no

score     0.000  {'correct': 0}

where this comes from
  dataset     synth/anomaly@1.0.0, row 24 of datasets/synth/anomaly/1.0.0/test.jsonl
  model       demo-step008-c9adb544  (ToyTSLM, run demo, step 8, sha256 c9adb5444bebc485...)
  unit        a43f289eccbd5e76: rows 0 to 49, run by eval-pool-9554bdde-worker1-7574 on cpu in 1.013s
  prediction  units/a43f289eccbd5e76/predictions.jsonl
  record      runs/demo-step008-c9adb544--smoke-0bc055d0/records/anomaly.jsonl
  run         runs/demo-step008-c9adb544--smoke-0bc055d0/scores.json
```

A reply can also hold a series and text together, which
`tslm-eval sample demo@latest forecast forecast-000000` shows.

**Step 8. Clean up.** Stop the watcher with Ctrl-C. `sky down train eval-pool
-y` removes the two SkyPilot clusters, and `make cluster-down` removes them
together with the local Kubernetes cluster. The pool keeps the code it was
created with, so after a change to the package `sky down eval-pool -y` makes
the watcher create a fresh pool on the next request.

## What the task asks for, and where to see it

| The task asks for | How it is done here | See it with |
| --- | --- | --- |
| Run a configurable suite of benchmarks on any checkpoint, using the cluster's compute well | A suite is a YAML file. A run is cut into units of 50 samples, and workers on a SkyPilot cluster take units from a shared queue until it is empty. The replies of a model are stored as predictions, so they are reused whenever the same model meets the same samples again. | `tslm-eval submit demo@best full --wait true` |
| Evaluate a model during training and after it | The training job saves a checkpoint and leaves a request file. A watcher picks the request up and runs the evaluation on other compute. A person asks for an evaluation in the same way, so both cases take one path. | `tslm-eval watch`, `sky launch tasks/train.yaml`, `tslm-eval submit` |
| Trace from a score to the raw samples | One record is kept per sample, and a benchmark's score is the plain average of its records. | `tslm-eval trace`, `sample`, `diff` |
| Store selected models and evaluate them again later | Every checkpoint has a fixed id that contains a hash of its model class, its arguments and its weights. `latest` and `best` are names that point at ids, with a history. The weights of a checkpoint that has lost against `best` can be pruned, and its predictions and scores stay. | `tslm-eval models`, `scores`, `pin`, `register` |

## How it works

Everything that the processes share is one directory tree, which I call the
store. On a cloud it would be a bucket or a shared volume. Here it is a folder
that is mounted into every pod.

```
 training job ──► models/<id>/         a checkpoint under a fixed id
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

A **worker** only runs the model and stores what the model replied. A stored
reply is called a prediction. The **scores** are computed afterwards from the
predictions, when the watcher closes the run. Running a model is the expensive
part and needs the GPUs, whereas scoring is cheap and changes more often.
Because the two are kept apart, a changed metric never costs a forward pass.

A **unit** is one model on one range of samples of one dataset version. Its
key is a hash of exactly those things, because they are what the replies of a
model depend on. This one decision gives the system three properties. A
request that is sent twice costs nothing the second time. The small suite that
runs during training is a prefix of the full suite, so a full evaluation of a
checkpoint that was already tested only computes what is missing. And when the
scoring code changes, raising its version gives every run a new id but leaves
the units as they are, so the new run scores the stored predictions again and
no model runs. That also holds for a checkpoint whose weights were pruned.

A worker takes a unit by creating a claim file, `claim-000.json`, which the
file system allows exactly one process to do. No coordinator hands out work.
While the worker runs, it refreshes its claim after every batch. If a worker
dies, its claim goes stale, and after a lease of 60 seconds the unit is free
for the next claim, `claim-001.json`, which again only one worker can create.
A unit that has been started three times without a result is given up, and its
run is closed as failed with the reason. Asking for the run again retries
those units.

A **model** is a subclass of `BaseModel`, which is a `torch.nn.Module`. A
subclass says three things about its model family, namely how the network is
built (`load_model`), how a batch of prompts becomes the tensors the network
takes (`format_inputs`), and how the network is run and its output becomes
replies (`model_forward`). A prompt and a reply are both lists of text and
series in any order, so a reply can hold a forecast and a sentence at once. A
checkpoint in the registry is the `state_dict` of the model next to its class
path and its arguments. A worker imports that class, builds the model, loads
the weights, moves the model to its device, puts it into evaluation mode and
calls it without gradients on batches from a `DataLoader`. The batch it hands
to the model holds the prompts and nothing else, so no model can see a
reference answer. The worker keeps the last two models it used in memory, so a
checkpoint is usually loaded once per worker and not once per unit.

The **watcher** is the only process that talks to SkyPilot. It repeats three
steps, which are to plan new requests, to make sure that enough workers run
for the units that wait, and to close the runs whose units are all done. What
it knows is in the store, so it can be stopped and started again at any point.
A request that it cannot plan, whatever the reason, is set aside in
`requests/rejected/` together with the reason and does not stop it.

A **score** between 0 and 1 is given to every single reply, and a benchmark's
score is the average over its samples. A reply that cannot be read, for
example one without a forecast or with a value that is not a number, scores 0
and is counted, because a language model that answers in the wrong format has
failed the task. A forecasting reply holds a series and a word, and each of
them is worth half of the score. Closing a run writes one record per sample
into `runs/<run>/records/`, and every number in `scores.json` is an average
over those lines.

The name `best` belongs to the suite that first set it, which here is the
small suite that runs during training, because scores from different suites
cannot be compared. With `--prune true` the watcher deletes the weights of a
checkpoint once it has scores on that suite and is neither `best` nor `latest`
nor kept under a name of its own, and its predictions and scores stay.

## Commands and configuration files

The command line is built from one class, `Interface`. Its methods are the
sub-commands, their parameters are the options, and the help texts are their
docstrings, so `tslm-eval --help` lists all fourteen commands. A parameter
that is an object, such as the datasets to write, the model to register or the
backend that runs the workers, is described by its class path and its
arguments. The description can be given on the command line or in a YAML file
that is passed with `--config`, like this one.

```yaml
# configs/watch/skypilot.yaml
backend:
  class_path: tslm_eval.core.backends.skypilot.SkyPilotBackend
  init_args:
    cluster: eval-pool
    sim_ms: ${oc.env:SIM_MS, 20}
    worker_idle_exit: 15.0
    idle_minutes: 10
```

A value can come from the environment, as `sim_ms` does here. This is how the
SkyPilot task of the training job hands over its settings, because `envs` in
`tasks/train.yaml` sets them and `configs/training/toy.yaml` reads them. A
checkpoint remembers its model in the same notation, so the description of a
model in a configuration file and the one in the registry look alike.

A suite is a YAML file as well. It names its benchmarks, the dataset version
of each and how many samples to take, and `submit` accepts the name of a suite
in `suites/` or the path of any suite file.

```yaml
# suites/smoke.yaml
name: smoke
shard_size: 50
benchmarks:
  - {name: forecast,  dataset: synth/forecast@1.0.0,  limit: 100}
  - {name: shapes,    dataset: synth/shapes@1.0.0,    limit: 100}
  - {name: anomaly,   dataset: synth/anomaly@1.0.0,   limit: 100}
  - {name: localize,  dataset: synth/localize@1.0.0,  limit: 100}
  - {name: signal-qa, dataset: synth/signal-qa@1.0.0, limit: 100}
```

The store is `./store` unless `--store` or the environment variable
`TSLM_EVAL_STORE` says otherwise. Every command imports PyTorch, so even a
short one takes two to three seconds.

A checkpoint that was saved somewhere else enters the registry with its
`state_dict` file and a description of its model, and is then evaluated like
any other.

```bash
RUN=imported tslm-eval register --config configs/models/toy.yaml --checkpoint weights.pt
```

The repository has three kinds of YAML files.

| Folder | What a file describes | Read by |
| --- | --- | --- |
| `configs/` | The objects of one command, which are datasets, a model, the trainer or a backend | `tslm-eval <command> --config` |
| `suites/` | Which benchmarks to run and how much of each | `tslm-eval submit`, and the watcher when it plans |
| `tasks/` | A SkyPilot task with its resources, its setup and the command to run | `sky launch`, and the SkyPilot backend |

## How SkyPilot is used

`tasks/eval-pool.yaml` describes a cluster of three nodes with two CPUs each.
The watcher launches it on the first request (`sky launch`) with an autostop
of ten idle minutes, after which SkyPilot removes the pool, and it launches
the pool again when a later request finds none. SkyPilot runs the setup of a
cluster as the first job on it, and `sky launch` returns before that job is
done. The watcher therefore waits for that job before it submits workers, so
that no worker starts on a node where the package is not installed yet.
Workers are submitted to the pool as jobs (`sky exec`), and SkyPilot spreads
them over the nodes. The watcher never runs more workers than the pool has
room for, which is one per GPU if the pool has GPUs, and one per CPU
otherwise. A worker tells PyTorch to use one CPU thread, because the other
CPUs of its node belong to other workers. A worker leaves when there has been
nothing to take for a while, which frees its place.

Submitting a job through SkyPilot takes a few seconds. That is the reason why
a worker is a long-lived job that takes many units, and not one job per unit.

The training job (`tasks/train.yaml`) is a separate SkyPilot job on its own
resources. It makes two calls per checkpoint, one that saves it and one that
leaves a request. Both return at once, and the job never waits for an
evaluation. On the laptop both clusters are pods on the one node of the local
cluster, so they share its CPUs, whereas on a cloud they are different
machines.

The setup of the pods installs the package and PyTorch. On the CPU pods it
takes the CPU-only build of PyTorch, which is about a third of the size of the
default build (159 MB instead of 454 MB for these pods). In local mode the
downloaded packages are kept in a folder of the node, so a pool that is
created again does not download them again.

### What I measured

These are the times of one run from an empty store on my laptop, with the
model pretending to need 20 ms per sample. The outputs in the walk-through
above are from a later run, so their times differ from these by a second or
two.

| What | Model time | Time from request to score |
| --- | --- | --- |
| Small suite (500 samples in 10 units), pool not yet created | 10.1 s | 77 s. SkyPilot needs about 30 s to create the three nodes, their setup another 30 s to install PyTorch and the package, and six worker jobs 11 s to be accepted |
| Small suite for the first checkpoint of a training run, pool up but no worker running | 10.1 s | 21 s, most of which is SkyPilot accepting six worker jobs. The second checkpoint arrived in that time and took 10 s |
| Small suite during training, six workers already running | 10.1 s | 4.5 to 5.4 s |
| Full suite (2,000 samples in 40 units) on a checkpoint that had run the small suite, workers already running | 40 s, of which 10 s reused | 6.3 to 6.5 s |
| The same full suite, pool up but no worker running | 40 s, of which 10 s reused | 21 s |

The first request pays for the pool, which is why the walk-through asks for
the baseline first and starts the training when the pool is there. The
evaluations themselves took the same time in every run, however long the pool
needed.

### What I checked about SkyPilot, and what I could not

I cancelled a worker job in the middle of a run, and the watcher started
another one and the run finished.

The autostop is not reliable on my laptop, where the idle pool removed itself
after ten minutes in one test and was still up after twenty-two in another.
SkyPilot ignores the autostop setting once the boot time of the machine reads
differently from the one it stored, and the clock of the virtual machine under
the local cluster is corrected often enough for that to happen. On the laptop
I remove the pool by hand, and on a real cluster this is one of the first
things I would check.

What I could not test on a laptop is anything with GPUs. That covers the
worker's choice of `cuda`, the counting of the pool's room in GPUs, and
SkyPilot's queueing by GPU, of which its documentation says that a job waits
until the GPUs it asks for are free. For CPU-only jobs SkyPilot does not hold
jobs back, since eight one-CPU jobs all started at once on the six-CPU pool,
so here the watcher's own limit is what keeps the pool from being
oversubscribed.

## From this to the real cluster

| Here | On the GPU clusters |
| --- | --- |
| A folder mounted into a kind node | A bucket or a shared volume. `core/storage/store.py` holds every file operation, the reading and writing of checkpoints included, so it is the one file to rewrite. The exclusive create behind a claim becomes a conditional write, which S3, GCS and Azure Blob Storage offer. |
| `cpus: 2` under `resources` in `tasks/eval-pool.yaml` | `accelerators: H200:1` in the pool and in the worker task, spot instances, and fractional GPUs for small models. The watcher then counts the room of the pool in GPUs, and a worker runs its model on `cuda`. The `config` block with the local mounts goes away. |
| PyTorch installed by the setup of the pods | An image that already holds PyTorch and the model code, so that a node is ready as soon as it is up. |
| A fixed pool with autostop | A SkyPilot pool that scales between zero and a maximum with the length of the job queue. |
| The watcher on the laptop | A task next to the trainer in one SkyPilot job group. SkyPilot's documentation describes this as the eval-watcher pattern. It needs a shared API server, because a job can only launch other jobs through one, which is why the watcher runs on the laptop in local mode. |
| Generated datasets, addressed as `org/name@version` | TimeNet dataset versions. `StoredDataset` in `core/data/datasets/stored.py` is the dataset a worker reads, and it would call the TimeNet reader with the same dataset version and the same range of rows. The tags come from the task's annotations. |
| `ToyTSLM` and a rule-based baseline | One subclass of `BaseModel` per model family, for example around an OpenTSLM variant. `load_model` builds the network, `format_inputs` turns the prompts into its batch format, and `model_forward` calls its generation. The class can live in any package, because a checkpoint names it by its import path. |
| A toy training loop that calls `registry.register` and `submit_request` after every epoch | The same two calls wherever the real training loop saves a checkpoint, for example in a checkpoint callback. |
| Predictions and records as JSON lines | Parquet, so that millions of rows can be queried without loading them. |

## What is left out

- The model and the data are toys, and the 20 ms per sample is a sleep. The
  times above say that the system distributes work, and they do not say how
  fast a real model would be.
- Units have a fixed number of samples. With real models they should be cut by
  an estimate of their cost, for example tokens, so that all units take about
  as long.
- A worker looks through the whole queue to find a free unit. That is fine for
  hundreds of units and too slow for millions.
- The lease must be longer than the slowest batch and the slowest model load,
  because the heartbeat is sent between them. It also compares clocks of
  different machines, so they have to agree to within the lease.
- Scores have no confidence intervals. With 100 samples per benchmark, `best`
  can move on noise.
- The watcher scores a run when it closes it. That is quick for thousands of
  samples. For millions, scoring should be a job of its own, like a unit.
- The key of a unit covers the weights and the arguments of a model, but not
  the code of its class. After a change to how a class formats its inputs or
  writes its replies, the stored predictions of its checkpoints are stale, and
  nothing notices that.

## The code

The package has three layers. The command line with `Interface` is the top
one, `timeseries` holds what is specific to the tasks, and `core` is the
evaluation system. Each layer only imports the layers below it.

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

`core` holds the contract that every model and every task shares, which is
prompts and replies of text and series, samples, batches and the wrapper base
class. It never imports `timeseries`. It finds the scorer of a task type in a
registry, which `timeseries` fills when it is imported, and it finds the class
of a model by the import path that its checkpoint remembers. A new task type
is a scorer with `@scorer_registry.register(...)`, and a new model family is a
subclass of `BaseModel`. `core/backends/skypilot.py` is the only file that
imports SkyPilot, and only the machine that runs the watcher needs it.

```bash
make fmt      # format the code and sort the imports (ruff)
make lint     # format, style and programming errors (ruff)
make check    # static types (pyright)
make test     # the tests
nox           # the same four in environments of their own; types and tests on Python 3.10, which the pods run
```

The tests in `tests/tslm_eval/` mirror the source tree, and they check the
properties that the design depends on. Only one of eight processes gets a free
unit, a unit is given up after three attempts, a changed scorer version reuses
every stored prediction, and a registered model comes back with the same
class, arguments and weights. One test runs training, evaluation, trace and
reuse from start to finish with real worker processes. The tests of the
SkyPilot backend put a stand-in in the place of SkyPilot and need no cluster.
