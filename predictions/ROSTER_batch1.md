# Batch 1 model roster

Fixed on 2026-12-22, before any of these models saw a pool question. The
only calls made earlier used three made-up fixture questions, to check that
answers parse.

| Model | Runs on | Settings |
|---|---|---|
| `claude-opus-5-5` | Anthropic API | adaptive thinking, effort medium, no temperature sent |
| `claude-sonnet-5-5` | Anthropic API | adaptive thinking, effort medium, no temperature sent |
| `claude-haiku-5-5` | Anthropic API | thinking off, effort low, no temperature sent |
| `qwen2.5:7b-instruct` | local, Ollama | temperature 0 |

Rules for this batch:

- One answer per question per model. The Anthropic models get a single
  attempt, because the client refuses to send an identical paid request
  twice. The local model may retry the same prompt twice if an answer does
  not parse.
- A model with any unparsed answer gets no predictions file and is reported
  as incomplete.
- Every model on this list is reported, whatever it scores.

Limits of this roster:

- It covers two model developers, not one per model as the runbook aims for.
  It was limited by the API access available, and the results cannot be read
  as a comparison of providers.
- The Claude models are the 5.5 releases, not the newest ones.
- The settings differ between models, so a difference in score is a
  difference between configurations, not between models alone.
- `qwen2.5:14b-instruct` was considered and dropped before this list was
  fixed: it did not finish the fixture questions on the machine used.
