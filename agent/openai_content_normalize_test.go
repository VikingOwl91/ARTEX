package agent

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/Autumn-27/artex/llmrec"
	"github.com/Autumn-27/norma/llm"
)

func TestOpenAIContentNormalizeNonStreamingConnectionAndComplete(t *testing.T) {
	bodies := []struct {
		name  string
		model string
		body  string
	}{
		{
			name:  "mistral_large_4_nested_thinking_and_text",
			model: "mistral-large-4",
			body: `{
				"id": "c14b0317ad9245a38273e24170d8bf9a",
				"created": 1797065561,
				"model": "mistral-large-4",
				"object": "chat.completion",
				"usage": {
					"prompt_tokens": 66,
					"total_tokens": 123,
					"completion_tokens": 57,
					"prompt_tokens_details": {"cached_tokens": 0},
					"completion_tokens_details": {"reasoning_tokens": 53}
				},
				"choices": [{
					"index": 0,
					"finish_reason": "stop",
					"message": {
						"role": "assistant",
						"tool_calls": null,
						"content": [
							{"type": "thinking", "thinking": [{"type": "text", "text": "The user wants me to output just OK."}]},
							{"type": "text", "text": "OK"}
						]
					}
				}]
			}`,
		},
		{
			name:  "zai_glm_5_3_flash_nested_thinking_and_text",
			model: "zai-glm-5-3-flash",
			body: `{
				"id": "9860dab3984a421a8b2999c80ab45bcf",
				"created": 1797065672,
				"model": "zai-glm-5-3-flash",
				"object": "chat.completion",
				"usage": {
					"prompt_tokens": 62,
					"total_tokens": 128,
					"completion_tokens": 66,
					"prompt_tokens_details": {"cached_tokens": 0},
					"completion_tokens_details": {"reasoning_tokens": 63}
				},
				"choices": [{
					"index": 0,
					"finish_reason": "stop",
					"message": {
						"role": "assistant",
						"tool_calls": null,
						"content": [
							{"type": "thinking", "thinking": [{"type": "text", "text": "The user is testing the connection."}]},
							{"type": "text", "text": "OK"}
						]
					}
				}]
			}`,
		},
	}

	for _, tc := range bodies {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(tc.body))
			}))
			defer srv.Close()

			cfg := ConfigFrom("openai", tc.model, srv.URL+"/v1", "sk-test", "")
			cfg.Stream = false

			_, reply, err := TestConnection(context.Background(), cfg)
			if err != nil {
				t.Fatalf("TestConnection failed: %v", err)
			}
			if reply != "OK" {
				t.Fatalf("TestConnection reply = %q, want %q", reply, "OK")
			}

			prov, err := cfg.NewProvider()
			if err != nil {
				t.Fatalf("NewProvider failed: %v", err)
			}
			msg, stop, _, err := prov.Complete(context.Background(), llm.CompletionRequest{
				Messages:  []llm.Message{{Role: llm.RoleUser, Content: []llm.ContentBlock{llm.TextBlock("ping")}}},
				MaxTokens: 128,
			})
			if err != nil {
				t.Fatalf("Complete failed: %v", err)
			}
			if stop != "end_turn" {
				t.Fatalf("stop = %q, want %q", stop, "end_turn")
			}
			var gotThinking, gotText string
			for _, b := range msg.Content {
				switch b.Type {
				case llm.BlockThinking:
					gotThinking += b.Thinking
				case llm.BlockText:
					gotText += b.Text
				}
			}
			if gotThinking == "" || gotText != "OK" {
				t.Fatalf("got thinking=%q text=%q, want non-empty thinking and text=%q", gotThinking, gotText, "OK")
			}
		})
	}
}

func TestOpenAIContentNormalizeStreamingSSE(t *testing.T) {
	sseBody := strings.Join([]string{
		`data: {"id":"cmpl-1","object":"chat.completion.chunk","model":"mistral-large-4","choices":[{"index":0,"delta":{"role":"assistant","content":[{"type":"thinking","thinking":[{"type":"text","text":"Let me "}]}]}}]}`,
		``,
		`data: {"id":"cmpl-1","object":"chat.completion.chunk","model":"mistral-large-4","choices":[{"index":0,"delta":{"content":[{"type":"thinking","thinking":[{"type":"text","text":"think."}]}]}}]}`,
		``,
		`data: {"id":"cmpl-1","object":"chat.completion.chunk","model":"mistral-large-4","choices":[{"index":0,"delta":{"content":[{"type":"text","text":"OK"}]}}]}`,
		``,
		`data: {"id":"cmpl-1","object":"chat.completion.chunk","model":"mistral-large-4","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`,
		``,
		`data: [DONE]`,
		``,
	}, "\n")

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
		_, _ = w.Write([]byte(sseBody))
	}))
	defer srv.Close()

	cfg := ConfigFrom("openai", "mistral-large-4", srv.URL+"/v1", "sk-test", "")
	cfg.Stream = true

	_, reply, err := TestConnection(context.Background(), cfg)
	if err != nil {
		t.Fatalf("TestConnection (stream) failed: %v", err)
	}
	if reply != "OK" {
		t.Fatalf("TestConnection (stream) reply = %q, want %q", reply, "OK")
	}

	prov, err := cfg.NewProvider()
	if err != nil {
		t.Fatalf("NewProvider failed: %v", err)
	}
	var thinkBuf, textBuf strings.Builder
	for ev, err := range prov.Stream(context.Background(), llm.CompletionRequest{
		Messages:  []llm.Message{{Role: llm.RoleUser, Content: []llm.ContentBlock{llm.TextBlock("ping")}}},
		MaxTokens: 128,
	}) {
		if err != nil {
			t.Fatalf("Stream error: %v", err)
		}
		switch ev.Type {
		case llm.SEThinkingDelta:
			thinkBuf.WriteString(ev.Text)
		case llm.SETextDelta:
			textBuf.WriteString(ev.Text)
		}
	}
	if thinkBuf.String() != "Let me think." {
		t.Fatalf("stream thinking = %q, want %q", thinkBuf.String(), "Let me think.")
	}
	if textBuf.String() != "OK" {
		t.Fatalf("stream text = %q, want %q", textBuf.String(), "OK")
	}
}

func TestOpenAIContentNormalizeThinkingOnlyError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"id": "cmpl-2",
			"object": "chat.completion",
			"model": "mistral-large-4",
			"choices": [{
				"index": 0,
				"finish_reason": "length",
				"message": {
					"role": "assistant",
					"content": [
						{"type": "thinking", "thinking": [{"type": "text", "text": "Still thinking..."}]}
					]
				}
			}]
		}`))
	}))
	defer srv.Close()

	cfg := ConfigFrom("openai", "mistral-large-4", srv.URL+"/v1", "sk-test", "")
	cfg.Stream = false
	_, _, err := TestConnection(context.Background(), cfg)
	if err == nil {
		t.Fatal("expected error for thinking-only response")
	}
	if !strings.Contains(err.Error(), "reasoning and no visible content") {
		t.Fatalf("err = %v, want reasoning-only message", err)
	}
}

func TestOpenAIContentNormalizeVariantsAndToolCalls(t *testing.T) {
	raw := []byte(`{
		"id": "cmpl-3",
		"object": "chat.completion",
		"model": "mistral-large-4",
		"choices": [{
			"index": 0,
			"finish_reason": "tool_calls",
			"message": {
				"role": "assistant",
				"reasoning_content": "Pre.",
				"content": [
					{"type": "thinking", "thinking": " Step 1."},
					{"type": "text", "text": "Hello "},
					{"type": "text", "text": "world"}
				],
				"tool_calls": [{
					"id": "call_1",
					"type": "function",
					"function": {"name": "bash", "arguments": "{\"cmd\":\"id\"}"}
				}]
			}
		}]
	}`)

	out, changed := normalizeOpenAIChatJSON(raw)
	if !changed {
		t.Fatal("expected normalization to apply")
	}
	var parsed struct {
		ID      string `json:"id"`
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				Content          string `json:"content"`
				ReasoningContent string `json:"reasoning_content"`
				ToolCalls        []struct {
					ID       string `json:"id"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(out, &parsed); err != nil {
		t.Fatalf("unmarshal normalized output: %v", err)
	}
	if parsed.ID != "cmpl-3" || len(parsed.Choices) != 1 {
		t.Fatalf("unexpected envelope: %+v", parsed)
	}
	m := parsed.Choices[0].Message
	if m.ReasoningContent != "Pre. Step 1." {
		t.Fatalf("reasoning_content = %q, want %q", m.ReasoningContent, "Pre. Step 1.")
	}
	if m.Content != "Hello world" {
		t.Fatalf("content = %q, want %q", m.Content, "Hello world")
	}
	if len(m.ToolCalls) != 1 || m.ToolCalls[0].ID != "call_1" || m.ToolCalls[0].Function.Name != "bash" {
		t.Fatalf("tool_calls not preserved: %+v", m.ToolCalls)
	}
}

func TestOpenAIContentNormalizeLargeSSELineAndPassthrough(t *testing.T) {
	largeThinking := strings.Repeat("a", 100*1024)
	largeChunk := `data: {"id":"cmpl-big","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":[{"type":"thinking","thinking":"` + largeThinking + `"},{"type":"text","text":"done"}]}}]}` + "\r\n"
	plainChunk := `data: {"id":"cmpl-plain","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"plain"}}]}` + "\n"

	stream := newOpenAISSEStreamNormalizer(io.NopCloser(strings.NewReader(largeChunk + plainChunk + "data: [DONE]\n")))
	defer stream.Close()

	gotBytes, err := io.ReadAll(stream)
	if err != nil {
		t.Fatalf("ReadAll on large SSE stream failed: %v", err)
	}
	got := string(gotBytes)
	if !strings.Contains(got, `"reasoning_content":"`+largeThinking+`"`) {
		t.Fatalf("large thinking payload was not normalized cleanly")
	}
	if !strings.Contains(got, `"content":"done"`) {
		t.Fatalf("expected text part after large thinking")
	}
	if !strings.Contains(got, "\r\n"+plainChunk) {
		t.Fatalf("expected CRLF preservation and verbatim plain chunk passthrough")
	}

	plainJSON := []byte(`{"id":"x","choices":[{"message":{"role":"assistant","content":"hi"}}]}`)
	out, changed := normalizeOpenAIChatJSON(plainJSON)
	if changed || !bytes.Equal(out, plainJSON) {
		t.Fatalf("plain OpenAI JSON must pass through unchanged: changed=%v out=%s", changed, out)
	}
}

func TestOpenAIContentNormalizeSkipsNon200AndCompressedAndPreservesRawCapture(t *testing.T) {
	// Non-200 and gzip responses are passed through untouched.
	var gzBuf bytes.Buffer
	gz := gzip.NewWriter(&gzBuf)
	_, _ = gz.Write([]byte(`{"choices":[{"message":{"content":[{"type":"text","text":"x"}]}}]}`))
	_ = gz.Close()

	tr := openaiContentNormalizeTransport{
		base: roundTripperFunc(func(req *http.Request) (*http.Response, error) {
			if req.URL.Path == "/err" {
				return &http.Response{
					StatusCode: http.StatusBadRequest,
					Header:     http.Header{"Content-Type": []string{"application/json"}},
					Body:       io.NopCloser(strings.NewReader(`{"choices":[{"message":{"content":[{"type":"text","text":"err"}]}}]}`)),
				}, nil
			}
			return &http.Response{
				StatusCode: http.StatusOK,
				Header: http.Header{
					"Content-Type":     []string{"application/json"},
					"Content-Encoding": []string{"gzip"},
				},
				Body: io.NopCloser(bytes.NewReader(gzBuf.Bytes())),
			}, nil
		}),
	}

	reqErr, _ := http.NewRequest(http.MethodPost, "https://example.test/err", nil)
	respErr, err := tr.RoundTrip(reqErr)
	if err != nil {
		t.Fatalf("non-200 RoundTrip error: %v", err)
	}
	bErr, _ := io.ReadAll(respErr.Body)
	_ = respErr.Body.Close()
	if !strings.Contains(string(bErr), `[{"type":"text","text":"err"}]`) {
		t.Fatalf("non-200 body was modified: %s", bErr)
	}

	reqGzip, _ := http.NewRequest(http.MethodPost, "https://example.test/gz", nil)
	respGzip, err := tr.RoundTrip(reqGzip)
	if err != nil {
		t.Fatalf("gzip RoundTrip error: %v", err)
	}
	bGzip, _ := io.ReadAll(respGzip.Body)
	_ = respGzip.Body.Close()
	if !bytes.Equal(bGzip, gzBuf.Bytes()) {
		t.Fatal("gzip body was modified")
	}

	// Raw upstream wire body must still land in llmrec.Capture beneath the normalizer.
	rawUpstream := `{"id":"cap-1","object":"chat.completion","model":"mistral-large-4","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":[{"type":"thinking","thinking":[{"type":"text","text":"hmm"}]},{"type":"text","text":"OK"}]}}]}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(rawUpstream))
	}))
	defer srv.Close()

	cfg := ConfigFrom("openai", "mistral-large-4", srv.URL+"/v1", "sk-test", "")
	cfg.Stream = false
	prov, err := cfg.NewProvider()
	if err != nil {
		t.Fatalf("NewProvider failed: %v", err)
	}
	ctx, capt := llmrec.NewCapture(context.Background())
	msg, _, _, err := prov.Complete(ctx, llm.CompletionRequest{
		Messages:  []llm.Message{{Role: llm.RoleUser, Content: []llm.ContentBlock{llm.TextBlock("ping")}}},
		MaxTokens: 64,
	})
	if err != nil {
		t.Fatalf("Complete failed: %v", err)
	}
	if len(msg.Content) == 0 {
		t.Fatal("expected decoded content")
	}
	attempts := capt.Attempts()
	if len(attempts) != 1 || attempts[0].Body != rawUpstream {
		t.Fatalf("captured raw body mismatch: got %+v, want %q", attempts, rawUpstream)
	}
}

func TestOpenAIContentNormalizeStripMessageReasoningContent(t *testing.T) {
	rawWithReasoning := []byte(`{
		"model": "mistral-large-4",
		"stream": true,
		"max_tokens": 4096,
		"messages": [
			{"role": "system", "content": "You are a planner."},
			{"role": "user", "content": "Analyze target."},
			{
				"role": "assistant",
				"content": "Running bash",
				"reasoning_content": "Internal chain of thought",
				"tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "Bash", "arguments": "{\"cmd\":\"curl -sI http://example.test\"}"}}]
			},
			{"role": "tool", "tool_call_id": "call_1", "content": "HTTP/1.1 200 OK"},
			{
				"role": "assistant",
				"content": "Done.",
				"reasoning_content": "Second thought"
			}
		],
		"tools": [{"type": "function", "function": {"name": "Bash", "description": "run", "parameters": {"type": "object"}}}]
	}`)

	out, changed := stripMessageReasoningContent(rawWithReasoning)
	if !changed {
		t.Fatal("expected stripMessageReasoningContent to report changed=true")
	}
	if bytes.Contains(out, []byte(`"reasoning_content"`)) {
		t.Fatalf("reasoning_content still present in output: %s", out)
	}
	var parsed struct {
		Model     string            `json:"model"`
		Stream    bool              `json:"stream"`
		MaxTokens int               `json:"max_tokens"`
		Tools     []json.RawMessage `json:"tools"`
		Messages  []struct {
			Role       string            `json:"role"`
			Content    string            `json:"content"`
			ToolCallID string            `json:"tool_call_id"`
			ToolCalls  []json.RawMessage `json:"tool_calls"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(out, &parsed); err != nil {
		t.Fatalf("unmarshal stripped request: %v", err)
	}
	if parsed.Model != "mistral-large-4" || !parsed.Stream || parsed.MaxTokens != 4096 || len(parsed.Tools) != 1 {
		t.Fatalf("top-level fields lost: %+v", parsed)
	}
	if len(parsed.Messages) != 5 {
		t.Fatalf("messages count = %d, want 5", len(parsed.Messages))
	}
	if len(parsed.Messages[2].ToolCalls) != 1 || parsed.Messages[2].Content != "Running bash" {
		t.Fatalf("assistant tool_call message altered: %+v", parsed.Messages[2])
	}
	if parsed.Messages[3].ToolCallID != "call_1" || parsed.Messages[3].Content != "HTTP/1.1 200 OK" {
		t.Fatalf("tool result message altered: %+v", parsed.Messages[3])
	}

	rawPlain := []byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"hi"}]}`)
	plainOut, changed := stripMessageReasoningContent(rawPlain)
	if changed || !bytes.Equal(plainOut, rawPlain) {
		t.Fatalf("plain request should pass through unchanged: changed=%v", changed)
	}
}

func TestOpenAIContentNormalizeMistralVsOtherHostsMultiTurn(t *testing.T) {
	history := []llm.Message{
		{Role: llm.RoleUser, Content: []llm.ContentBlock{llm.TextBlock("Check target")}},
		{Role: llm.RoleAssistant, Content: []llm.ContentBlock{
			{Type: llm.BlockThinking, Thinking: "Let me list assets first."},
			{Type: llm.BlockToolUse, ID: "call_1", Name: "list_assets", Input: json.RawMessage(`{"dsl":"domain=test"}`)},
		}},
		{Role: llm.RoleUser, Content: []llm.ContentBlock{
			{Type: llm.BlockToolResult, ToolUseID: "call_1", Content: []llm.ContentBlock{llm.TextBlock("id=1")}},
		}},
	}

	// 1. Mistral endpoint: reasoning_content must be stripped from outgoing messages[].
	var mistralSawBody []byte
	var mistralContentLength int64
	mistralCfg := ConfigFrom("openai", "mistral-large-4", "https://api.mistral.ai/v1", "sk-mistral", "")
	mistralCfg.Stream = false
	mistralCfg.HTTPTransport = roundTripperFunc(func(req *http.Request) (*http.Response, error) {
		var err error
		mistralSawBody, err = io.ReadAll(req.Body)
		if err != nil {
			return nil, err
		}
		mistralContentLength = req.ContentLength
		if req.GetBody != nil {
			rc, gerr := req.GetBody()
			if gerr != nil {
				return nil, gerr
			}
			gb, _ := io.ReadAll(rc)
			_ = rc.Close()
			if !bytes.Equal(gb, mistralSawBody) {
				t.Fatalf("GetBody mismatch with Body")
			}
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"application/json"}},
			Body: io.NopCloser(strings.NewReader(`{
				"id":"cmpl-mt","object":"chat.completion","model":"mistral-large-4",
				"choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":[{"type":"thinking","thinking":[{"type":"text","text":"Next step."}]},{"type":"text","text":"All done."}]}}]
			}`)),
		}, nil
	})

	prov, err := mistralCfg.NewProvider()
	if err != nil {
		t.Fatalf("NewProvider (mistral) failed: %v", err)
	}
	msg, stop, _, err := prov.Complete(context.Background(), llm.CompletionRequest{
		System:    []string{"Be concise."},
		Messages:  history,
		MaxTokens: 256,
	})
	if err != nil {
		t.Fatalf("Mistral multi-turn Complete failed: %v", err)
	}
	if stop != "end_turn" {
		t.Fatalf("stop = %q, want end_turn", stop)
	}
	if bytes.Contains(mistralSawBody, []byte(`"reasoning_content"`)) {
		t.Fatalf("Mistral request still contained reasoning_content: %s", mistralSawBody)
	}
	if mistralContentLength != int64(len(mistralSawBody)) {
		t.Fatalf("ContentLength = %d, want %d", mistralContentLength, len(mistralSawBody))
	}
	if len(msg.Content) < 2 || msg.Content[1].Text != "All done." {
		t.Fatalf("unexpected decoded multi-turn message: %+v", msg.Content)
	}

	// Streaming multi-turn against Mistral also strips reasoning_content.
	var mistralStreamBody []byte
	mistralCfg.Stream = true
	mistralCfg.HTTPTransport = roundTripperFunc(func(req *http.Request) (*http.Response, error) {
		mistralStreamBody, _ = io.ReadAll(req.Body)
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
			Body: io.NopCloser(strings.NewReader(
				`data: {"id":"cmpl-ms","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":[{"type":"text","text":"Stream OK"}]}}]}` + "\n\n" +
					`data: {"id":"cmpl-ms","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\n" +
					`data: [DONE]` + "\n\n",
			)),
		}, nil
	})
	streamProv, err := mistralCfg.NewProvider()
	if err != nil {
		t.Fatalf("NewProvider (mistral stream) failed: %v", err)
	}
	var streamed string
	for ev, serr := range streamProv.Stream(context.Background(), llm.CompletionRequest{Messages: history, MaxTokens: 128}) {
		if serr != nil {
			t.Fatalf("Mistral multi-turn Stream failed: %v", serr)
		}
		if ev.Type == llm.SETextDelta {
			streamed += ev.Text
		}
	}
	if streamed != "Stream OK" {
		t.Fatalf("streamed = %q, want %q", streamed, "Stream OK")
	}
	if bytes.Contains(mistralStreamBody, []byte(`"reasoning_content"`)) {
		t.Fatalf("Mistral streaming request still contained reasoning_content: %s", mistralStreamBody)
	}

	// 2. Non-Mistral endpoint (e.g. DeepSeek): reasoning_content MUST be preserved verbatim.
	var deepseekSawBody []byte
	dsCfg := ConfigFrom("openai", "deepseek-reasoner", "https://api.deepseek.com/v1", "sk-ds", "")
	dsCfg.Stream = false
	dsCfg.HTTPTransport = roundTripperFunc(func(req *http.Request) (*http.Response, error) {
		deepseekSawBody, _ = io.ReadAll(req.Body)
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"application/json"}},
			Body:       io.NopCloser(strings.NewReader(`{"id":"ds-1","object":"chat.completion","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"OK"}}]}`)),
		}, nil
	})
	dsProv, err := dsCfg.NewProvider()
	if err != nil {
		t.Fatalf("NewProvider (deepseek) failed: %v", err)
	}
	if _, _, _, err := dsProv.Complete(context.Background(), llm.CompletionRequest{Messages: history, MaxTokens: 128}); err != nil {
		t.Fatalf("DeepSeek multi-turn Complete failed: %v", err)
	}
	if !bytes.Contains(deepseekSawBody, []byte(`"reasoning_content":"Let me list assets first."`)) {
		t.Fatalf("DeepSeek request dropped reasoning_content: %s", deepseekSawBody)
	}
}

func TestOpenAIContentNormalizeOpenRouterAnthropicCacheControl(t *testing.T) {
	run := func(rawURL string, payload []byte) []byte {
		var sawBody []byte
		tr := openaiContentNormalizeTransport{
			base: roundTripperFunc(func(req *http.Request) (*http.Response, error) {
				var err error
				sawBody, err = io.ReadAll(req.Body)
				if err != nil {
					return nil, err
				}
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": []string{"application/json"}},
					Body:       io.NopCloser(strings.NewReader(`{"id":"ok","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"OK"}}]}`)),
				}, nil
			}),
		}
		req, err := http.NewRequest(http.MethodPost, rawURL, bytes.NewReader(payload))
		if err != nil {
			t.Fatalf("NewRequest(%q): %v", rawURL, err)
		}
		resp, err := tr.RoundTrip(req)
		if err != nil {
			t.Fatalf("RoundTrip(%q): %v", rawURL, err)
		}
		_ = resp.Body.Close()
		return sawBody
	}

	// 1. OpenRouter (global & EU) with anthropic/* injects 3 breakpoints:
	//    tools[last], first non-empty system message, and top-level cache_control.
	for _, endpoint := range []string{
		"https://openrouter.ai/api/v1/chat/completions",
		"https://eu.openrouter.ai/api/v1/chat/completions",
	} {
		in := []byte(`{
			"model": "anthropic/claude-sonnet-5.5",
			"stream": true,
			"tools": [
				{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}},
				{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}
			],
			"messages": [
				{"role": "system", "content": "Static system prompt."},
				{"role": "user", "content": "Check target."},
				{"role": "assistant", "content": "Running tool.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
				{"role": "tool", "tool_call_id": "call_1", "content": "HTTP 200 OK"}
			]
		}`)
		got := run(endpoint, in)
		var doc struct {
			Model        string            `json:"model"`
			Stream       bool              `json:"stream"`
			CacheControl json.RawMessage   `json:"cache_control"`
			Tools        []json.RawMessage `json:"tools"`
			Messages     []struct {
				Role       string          `json:"role"`
				Content    json.RawMessage `json:"content"`
				ToolCallID string          `json:"tool_call_id"`
			} `json:"messages"`
		}
		if err := json.Unmarshal(got, &doc); err != nil {
			t.Fatalf("%s: unmarshal body: %v", endpoint, err)
		}
		if doc.Model != "anthropic/claude-sonnet-5.5" || !doc.Stream {
			t.Fatalf("%s: top-level fields altered: %s", endpoint, got)
		}
		if string(doc.CacheControl) != `{"type":"ephemeral"}` {
			t.Fatalf("%s: top-level cache_control = %s, want {\"type\":\"ephemeral\"}", endpoint, doc.CacheControl)
		}
		if len(doc.Tools) != 2 {
			t.Fatalf("%s: tools count = %d, want 2", endpoint, len(doc.Tools))
		}
		if bytes.Contains(doc.Tools[0], []byte(`"cache_control"`)) {
			t.Fatalf("%s: tools[0] should not have cache_control: %s", endpoint, doc.Tools[0])
		}
		if !bytes.Contains(doc.Tools[1], []byte(`"cache_control":{"type":"ephemeral"}`)) {
			t.Fatalf("%s: tools[1] missing cache_control: %s", endpoint, doc.Tools[1])
		}
		var sysParts []struct {
			Type         string          `json:"type"`
			Text         string          `json:"text"`
			CacheControl json.RawMessage `json:"cache_control"`
		}
		if err := json.Unmarshal(doc.Messages[0].Content, &sysParts); err != nil {
			t.Fatalf("%s: expected array system content, got %s: %v", endpoint, doc.Messages[0].Content, err)
		}
		if len(sysParts) != 1 || sysParts[0].Type != "text" || sysParts[0].Text != "Static system prompt." || string(sysParts[0].CacheControl) != `{"type":"ephemeral"}` {
			t.Fatalf("%s: unexpected system parts: %+v", endpoint, sysParts)
		}
		if string(doc.Messages[3].Content) != `"HTTP 200 OK"` || doc.Messages[3].ToolCallID != "call_1" {
			t.Fatalf("%s: tool message altered: content=%s id=%s", endpoint, doc.Messages[3].Content, doc.Messages[3].ToolCallID)
		}
		if cnt := bytes.Count(got, []byte(`"cache_control"`)); cnt != 3 {
			t.Fatalf("%s: total cache_control count = %d, want 3: %s", endpoint, cnt, got)
		}
	}

	// 2. Multiple system messages [static, dynamic]: only the first gets cache_control.
	multiSys := []byte(`{
		"model": "anthropic/claude-haiku-5.5",
		"messages": [
			{"role": "system", "content": "Static worker prefix"},
			{"role": "system", "content": "Dynamic intent tail"},
			{"role": "user", "content": "Go"}
		]
	}`)
	multiGot := run("https://openrouter.ai/api/v1/chat/completions", multiSys)
	var multiDoc struct {
		Messages []struct {
			Role    string          `json:"role"`
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(multiGot, &multiDoc); err != nil {
		t.Fatalf("multiSys unmarshal: %v", err)
	}
	if !bytes.Contains(multiDoc.Messages[0].Content, []byte(`"cache_control":{"type":"ephemeral"}`)) {
		t.Fatalf("first system message missing cache_control: %s", multiDoc.Messages[0].Content)
	}
	if string(multiDoc.Messages[1].Content) != `"Dynamic intent tail"` {
		t.Fatalf("second system message should stay untouched, got %s", multiDoc.Messages[1].Content)
	}

	// 3. Array-content system message: last non-empty text part gets cache_control.
	arrSys := []byte(`{
		"model": "anthropic/claude-sonnet-5.5",
		"messages": [
			{"role": "system", "content": [{"type": "text", "text": "Part 1"}, {"type": "text", "text": "Part 2"}, {"type": "text", "text": "   "}]},
			{"role": "user", "content": "hi"}
		]
	}`)
	arrGot := run("https://openrouter.ai/api/v1/chat/completions", arrSys)
	var arrDoc struct {
		Messages []struct {
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(arrGot, &arrDoc); err != nil {
		t.Fatalf("arrSys unmarshal: %v", err)
	}
	var sysArrayParts []map[string]json.RawMessage
	if err := json.Unmarshal(arrDoc.Messages[0].Content, &sysArrayParts); err != nil {
		t.Fatalf("arrSys[0] content unmarshal: %v", err)
	}
	if len(sysArrayParts) != 3 {
		t.Fatalf("arrSys parts len = %d, want 3", len(sysArrayParts))
	}
	if _, has := sysArrayParts[0]["cache_control"]; has {
		t.Fatalf("arrSys[0] should not have cache_control")
	}
	if string(sysArrayParts[1]["cache_control"]) != `{"type":"ephemeral"}` {
		t.Fatalf("arrSys[1] cache_control = %s", sysArrayParts[1]["cache_control"])
	}
	if _, has := sysArrayParts[2]["cache_control"]; has {
		t.Fatalf("whitespace arrSys[2] should not have cache_control")
	}

	// 4. Empty system string + no tools: empty system stays string; top-level cache_control still set.
	emptySys := []byte(`{"model":"anthropic/claude-haiku-5.5","messages":[{"role":"system","content":"   "},{"role":"user","content":"hi"}]}`)
	emptyGot := run("https://openrouter.ai/api/v1/chat/completions", emptySys)
	var emptyDoc struct {
		CacheControl json.RawMessage `json:"cache_control"`
		Messages     []struct {
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(emptyGot, &emptyDoc); err != nil {
		t.Fatalf("emptySys unmarshal: %v", err)
	}
	if string(emptyDoc.CacheControl) != `{"type":"ephemeral"}` {
		t.Fatalf("emptySys missing top-level cache_control: %s", emptyGot)
	}
	if string(emptyDoc.Messages[0].Content) != `"   "` {
		t.Fatalf("empty system content should stay untouched: %s", emptyDoc.Messages[0].Content)
	}

	// 5. Existing cache_control (top-level or nested) is preserved verbatim.
	for _, existing := range [][]byte{
		[]byte(`{"model":"anthropic/claude-haiku-5.5","cache_control":{"type":"ephemeral","ttl":"1h"},"messages":[{"role":"user","content":"hi"}]}`),
		[]byte(`{"model":"anthropic/claude-haiku-5.5","tools":[{"type":"function","function":{"name":"f"},"cache_control":{"type":"ephemeral"}}],"messages":[{"role":"system","content":"sys"},{"role":"user","content":"hi"}]}`),
	} {
		if got := run("https://openrouter.ai/api/v1/chat/completions", existing); !bytes.Equal(got, existing) {
			t.Fatalf("existing cache_control overwritten: got=%s want=%s", got, existing)
		}
	}

	// 6. Non-Anthropic models on OpenRouter stay untouched.
	for _, model := range []string{"deepseek/deepseek-v4.1-flash", "openai/gpt-oss-120b"} {
		in := []byte(`{"model":"` + model + `","tools":[{"type":"function","function":{"name":"f"}}],"messages":[{"role":"system","content":"sys"},{"role":"user","content":"hi"}]}`)
		got := run("https://openrouter.ai/api/v1/chat/completions", in)
		if !bytes.Equal(got, in) {
			t.Fatalf("non-Anthropic model %q modified: %s", model, got)
		}
	}

	// 7. Non-OpenRouter host with anthropic/* stays untouched.
	anthropicPayload := []byte(`{"model":"anthropic/claude-sonnet-5.5","messages":[{"role":"system","content":"sys"},{"role":"user","content":"hi"}]}`)
	if got := run("https://api.openai.com/v1/chat/completions", anthropicPayload); !bytes.Equal(got, anthropicPayload) {
		t.Fatalf("non-OpenRouter host modified payload: %s", got)
	}

	// 8. Mistral endpoint strips reasoning_content and never injects cache_control.
	mistralIn := []byte(`{"model":"mistral-large-4","messages":[{"role":"assistant","content":"ok","reasoning_content":"think"}]}`)
	mistralGot := run("https://api.mistral.ai/v1/chat/completions", mistralIn)
	if bytes.Contains(mistralGot, []byte(`"reasoning_content"`)) || bytes.Contains(mistralGot, []byte(`"cache_control"`)) {
		t.Fatalf("unexpected Mistral rewrite result: %s", mistralGot)
	}
}
