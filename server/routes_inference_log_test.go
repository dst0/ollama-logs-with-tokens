package server

import (
	"bytes"
	"log/slog"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/llm"
)

// captureLogOutput redirects the default slog logger to a buffer for the
// duration of the test and restores the original logger on cleanup.
func captureLogOutput(t *testing.T) *bytes.Buffer {
	t.Helper()
	var buf bytes.Buffer
	old := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelDebug})))
	t.Cleanup(func() { slog.SetDefault(old) })
	return &buf
}

// findLogRecords returns every log line whose msg field matches the message.
func findLogRecords(output, msg string) []string {
	needle := `msg="` + msg + `"`
	var records []string
	for _, line := range strings.Split(output, "\n") {
		if strings.Contains(line, needle) {
			records = append(records, line)
		}
	}
	return records
}

func requireOneRequestCompleteRecord(t *testing.T, logs, model string) {
	t.Helper()
	records := findLogRecords(logs, "request complete")
	if len(records) != 1 {
		t.Fatalf("expected exactly one 'request complete' record, got %d:\n%s", len(records), logs)
	}
	for _, want := range []string{
		"model=" + model,
		"prompt_eval_count=42",
		"prompt_eval_duration=500ms",
		"eval_count=10",
		"eval_duration=200ms",
	} {
		if !strings.Contains(records[0], want) {
			t.Errorf("expected %q in 'request complete' record, got:\n%s", want, records[0])
		}
	}
}

func TestLogRequestComplete(t *testing.T) {
	logs := captureLogOutput(t)
	logRequestComplete("m", 3, 2*time.Second, 7, 1500*time.Millisecond)

	records := findLogRecords(logs.String(), "request complete")
	if len(records) != 1 {
		t.Fatalf("expected one record, got %d", len(records))
	}
	for _, want := range []string{"model=m", "prompt_eval_count=3", "prompt_eval_duration=2s", "eval_count=7", "eval_duration=1.5s"} {
		if !strings.Contains(records[0], want) {
			t.Errorf("expected %q in %q", want, records[0])
		}
	}
}

func loggedCompletion() llm.CompletionResponse {
	return llm.CompletionResponse{
		Done:               true,
		DoneReason:         llm.DoneReasonStop,
		PromptEvalCount:    42,
		PromptEvalDuration: 500 * time.Millisecond,
		EvalCount:          10,
		EvalDuration:       200 * time.Millisecond,
	}
}

func TestGenerateHandlerLogsRequestComplete(t *testing.T) {
	gin.SetMode(gin.TestMode)
	s := newServerWithMockRunner(t, &mockRunner{CompletionResponse: loggedCompletion()})
	createMinimalGGUFModel(t, s, "logtest", nil, "{{ .Prompt }}", nil)

	logs := captureLogOutput(t)
	stream := false
	w := createRequest(t, s.GenerateHandler, api.GenerateRequest{Model: "logtest", Prompt: "hello", Stream: &stream})
	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
	}
	requireOneRequestCompleteRecord(t, logs.String(), "logtest")
}

func TestChatHandlerLogsRequestComplete(t *testing.T) {
	gin.SetMode(gin.TestMode)
	s := newServerWithMockRunner(t, &mockRunner{CompletionResponse: loggedCompletion()})
	createMinimalGGUFModel(t, s, "logtest-chat", nil, "{{ range .Messages }}{{ .Content }}{{ end }}", nil)

	logs := captureLogOutput(t)
	stream := false
	w := createRequest(t, s.ChatHandler, api.ChatRequest{
		Model:    "logtest-chat",
		Messages: []api.Message{{Role: "user", Content: "Hello!"}},
		Stream:   &stream,
	})
	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
	}
	requireOneRequestCompleteRecord(t, logs.String(), "logtest-chat")
}

func TestNativeChatHandlerLogsRequestComplete(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_GO_TEMPLATE", "0")
	s := newServerWithMockRunner(t, &mockRunner{ChatResponse: llm.ChatResponse{
		Message:            api.Message{Role: "assistant", Content: "hi"},
		Done:               true,
		DoneReason:         llm.DoneReasonStop,
		PromptEvalCount:    42,
		PromptEvalDuration: 500 * time.Millisecond,
		EvalCount:          10,
		EvalDuration:       200 * time.Millisecond,
	}})
	createMinimalGGUFModel(t, s, "logtest-native", gguftest.KV{
		"tokenizer.chat_template": "{{ messages[0]['content'] }}",
	}, "", nil)

	logs := captureLogOutput(t)
	stream := false
	w := createRequest(t, s.ChatHandler, api.ChatRequest{
		Model:    "logtest-native",
		Messages: []api.Message{{Role: "user", Content: "Hello!"}},
		Stream:   &stream,
	})
	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
	}
	requireOneRequestCompleteRecord(t, logs.String(), "logtest-native")
}
