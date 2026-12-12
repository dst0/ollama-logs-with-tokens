package server

import (
	"log/slog"
	"time"
)

// logRequestComplete logs one request-level performance summary once a
// generation or chat request is done: the prompt (prefill) and generation
// token counts and durations, so throughput can be read from the server log.
func logRequestComplete(model string, promptEvalCount int, promptEvalDuration time.Duration, evalCount int, evalDuration time.Duration) {
	slog.Info("request complete",
		"model", model,
		"prompt_eval_count", promptEvalCount,
		"prompt_eval_duration", promptEvalDuration,
		"eval_count", evalCount,
		"eval_duration", evalDuration,
	)
}
