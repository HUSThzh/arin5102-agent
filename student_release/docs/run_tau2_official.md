# Running airline cases

This guide runs the project's airline agent against the public tau2 Airline
benchmark. The agent maintains the customer conversation, reads the airline
policy supplied by the environment, and uses tools to inspect or change bookings.
The benchmark supplies the simulated customer and evaluates the final outcome.

The commands below assume this package is at `course_project/student_release`
inside the full course repository. The submission archive does not include
`third_party/`; a standalone copy needs the matching benchmark checkout and
setup scripts from the [course repository](https://github.com/meizi-l/2026-Fall-Agent-Course-Project).

## Install the environment

From `course_project/student_release`:

```bash
uv sync --locked
```

From `course_project`, install the pinned tau2 checkout and its dependencies:

```bash
bash third_party/setup_tau2_bench.sh
bash third_party/setup_tau2_bench.sh --check-only
```

The setup creates `third_party/tau2-bench` and its virtual environment. The runner
finds this location automatically. For an existing checkout elsewhere, set
`TAU2_REPO` to its absolute path; its version and environment layout must match
the setup requirements in `third_party/README.md`.

## Configure model access

From `course_project/student_release`, create a local configuration on first use:

```bash
cp env.student.sh.example env.student.local.sh
```

If `env.student.local.sh` already exists, edit it instead of replacing it. Set
`COURSE_API_KEY` to an HKUST GenAI key that can access both models. The model
configuration is:

```bash
export COURSE_API_KEY="your-hkust-genai-key"
export OPENAI_BASE_URL="https://hkust.azure-api.net/hkust-genai/v1"
export COURSE_LLM_MODEL="gpt-5-mini"
export TAU2_USER_MODEL="openai/gpt-4o-mini"
```

Load it into the shell used for the run:

```bash
source env.student.local.sh
```

The agent uses `gpt-5-mini`; the simulated customer uses `gpt-4o-mini`. Both
access HKUST using the same key. The `openai/` prefix selects LiteLLM's protocol,
while the base URL selects the HKUST service. The adapter supplies the `api-key`
header. Official runs consume API credit for both models.

The local configuration contains credentials and is excluded from Git and the
submission archive. The committed example contains placeholders only.

## Run a case

An offline interface check is available before making API calls:

```bash
uv run --locked python smoke_local.py
```

It checks process startup and response format, not airline task performance.
To run one real public case:

```bash
uv run --locked run-tasks --backend official --case tau2_airline:tau2_49
```

To evaluate all 12 public airline cases:

```bash
uv run --locked run-tasks --backend official --benchmark tau2_airline --max-workers 2
```

Case keys are listed in `task_configs/public_cases.json`. The request limits
control the case timeout and model budgets; increasing the worker count only
changes concurrency across cases.

## Read the results

Results are written under `trajectories/<run_id>/`:

| File | Contents |
| --- | --- |
| `run_metadata.json` | Selected cases and run configuration. |
| `case_results.jsonl` | Completion status, score, and recorded agent usage per attempt. |
| `case_analysis.json` | Case-level diagnosis and error details. |
| `score_summary.json` | Aggregate results for the batch. |
| `cases/tau2_airline/<case_key>/trajectory.jsonl` | Requests, actions, results, and runtime events. |
| `cases/tau2_airline/<case_key>/trajectory_native/course_agent_events.jsonl` | Agent interactions with the simulated customer and tools. |

`grading_score` is 1 only for full completion. A successful API call or a final
message from the agent does not by itself mean the booking task passed.
Public-case results are development measurements, not hidden-test grades.

Repeating the same command resumes a matching incomplete batch. To start an
independent evaluation, use a new output directory:

```bash
uv run --locked run-tasks --backend official --benchmark tau2_airline \
  --output-root trajectories/airline-new-run
```

## Troubleshooting

- **OpenAI SDK missing:** run `uv sync --locked` in `student_release`.
- **`Tau2LLMEnvironmentError`:** check that the local configuration has been
  sourced, the key is not a placeholder, and the base URL and simulator model
  match the values above.
- **tau2-bench not configured:** run the setup script from `course_project`, or
  check `TAU2_REPO` for a separately managed checkout.
- **Authentication or model access error:** verify the key's HKUST GenAI
  subscription and access to both models.
- **Connection error:** check network access and the service URL.
- **Case timeout:** inspect the last request, response, and error in the
  trajectory. A timeout can leave a partial interaction without a benchmark
  verdict; it is not a successful result.
