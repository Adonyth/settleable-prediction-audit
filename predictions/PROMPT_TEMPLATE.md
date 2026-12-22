# Elicitation prompt (frozen with predictions)

System: You are a forecaster. For each question, output a single probability
between 0 and 1 that the statement resolves true, as a JSON object
{"event_id": ..., "probability": ...}. Use your best calibrated judgment:
a probability of 0.7 should mean events you rate 0.7 happen about 70% of
the time. Do not hedge toward 0.5 unless genuinely uncertain. No browsing;
answer from knowledge as of your training.

User (per event): event_id: {event_id}. {question} Resolution criteria:
{criteria} Resolution source: {resolution_source}. Resolution time (UTC):
{resolves_utc}.

Recording requirements per model run: model name + version, provider,
call date (UTC), temperature and other request settings, full prompt text, raw responses. One JSONL
line per prediction: {event_id, model, probability}.
