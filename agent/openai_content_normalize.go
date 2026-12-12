package agent

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"mime"
	"net/http"
	"net/url"
	"strings"
)

// openaiContentNormalizeTransport normalizes OpenAI-compatible Chat Completions
// responses whose choices[].message.content or choices[].delta.content arrives as
// a structured array of thinking/text blocks (such as Mistral's reasoning models)
// into plain string content + reasoning_content so Norma's OpenAI decoder handles
// both streaming and non-streaming responses without unmarshal errors.
type openaiContentNormalizeTransport struct {
	base http.RoundTripper
}

func (t openaiContentNormalizeTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	outgoing, err := rewriteOpenAIRequest(req)
	if err != nil {
		return nil, err
	}
	resp, err := t.base.RoundTrip(outgoing)
	if err != nil || resp == nil || resp.Body == nil {
		return resp, err
	}
	if req == nil || req.Method != http.MethodPost || resp.StatusCode != http.StatusOK {
		return resp, nil
	}
	if strings.TrimSpace(resp.Header.Get("Content-Encoding")) != "" {
		return resp, nil
	}

	mediaType := parseMediaType(resp.Header.Get("Content-Type"))
	switch {
	case mediaType == "text/event-stream":
		resp.Body = newOpenAISSEStreamNormalizer(resp.Body)
		resp.ContentLength = -1
		resp.Header.Del("Content-Length")
	case mediaType == "application/json" || mediaType == "" || strings.HasSuffix(mediaType, "+json"):
		body, readErr := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if readErr != nil {
			resp.Body = &prefixErrReadCloser{data: body, err: readErr}
			resp.ContentLength = -1
			resp.Header.Del("Content-Length")
			return resp, nil
		}
		if out, changed := normalizeOpenAIChatJSON(body); changed {
			resp.Body = io.NopCloser(bytes.NewReader(out))
			resp.ContentLength = int64(len(out))
			resp.Header.Del("Content-Length")
			return resp, nil
		}
		resp.Body = io.NopCloser(bytes.NewReader(body))
		resp.ContentLength = int64(len(body))
	}
	return resp, nil
}

func parseMediaType(raw string) string {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return ""
	}
	if mt, _, err := mime.ParseMediaType(raw); err == nil {
		return strings.ToLower(strings.TrimSpace(mt))
	}
	lower := strings.ToLower(raw)
	if semi := strings.IndexByte(lower, ';'); semi >= 0 {
		lower = lower[:semi]
	}
	return strings.TrimSpace(lower)
}

type prefixErrReadCloser struct {
	data []byte
	off  int
	err  error
}

func (r *prefixErrReadCloser) Read(p []byte) (int, error) {
	if r.off < len(r.data) {
		n := copy(p, r.data[r.off:])
		r.off += n
		if r.off == len(r.data) {
			return n, r.err
		}
		return n, nil
	}
	return 0, r.err
}

func (r *prefixErrReadCloser) Close() error { return nil }

type openAISSEStreamNormalizer struct {
	rc     io.ReadCloser
	reader *bufio.Reader
	buf    []byte
	err    error
}

func newOpenAISSEStreamNormalizer(rc io.ReadCloser) io.ReadCloser {
	return &openAISSEStreamNormalizer{
		rc:     rc,
		reader: bufio.NewReader(rc),
	}
}

func (s *openAISSEStreamNormalizer) Read(p []byte) (int, error) {
	for len(s.buf) == 0 {
		if s.err != nil {
			return 0, s.err
		}
		line, err := s.reader.ReadBytes('\n')
		if len(line) > 0 {
			s.buf = normalizeSSELine(line)
		}
		if err != nil {
			s.err = err
			if len(s.buf) == 0 {
				return 0, err
			}
		}
	}
	n := copy(p, s.buf)
	s.buf = s.buf[n:]
	return n, nil
}

func (s *openAISSEStreamNormalizer) Close() error {
	return s.rc.Close()
}

func normalizeSSELine(line []byte) []byte {
	eolLen := 0
	if bytes.HasSuffix(line, []byte("\r\n")) {
		eolLen = 2
	} else if bytes.HasSuffix(line, []byte("\n")) {
		eolLen = 1
	}
	body := line[:len(line)-eolLen]
	eol := line[len(line)-eolLen:]

	if !bytes.HasPrefix(body, []byte("data:")) {
		return line
	}
	payload := bytes.TrimSpace(body[len("data:"):])
	if len(payload) == 0 || bytes.Equal(payload, []byte("[DONE]")) {
		return line
	}
	normalized, changed := normalizeOpenAIChatJSON(payload)
	if !changed {
		return line
	}
	out := make([]byte, 0, len("data: ")+len(normalized)+len(eol))
	out = append(out, "data: "...)
	out = append(out, normalized...)
	out = append(out, eol...)
	return out
}

type openAIContentPart struct {
	Type     string          `json:"type"`
	Text     string          `json:"text"`
	Thinking json.RawMessage `json:"thinking"`
}

func normalizeOpenAIChatJSON(raw []byte) ([]byte, bool) {
	if !bytes.Contains(raw, []byte(`"content"`)) || !bytes.ContainsRune(raw, '[') {
		return raw, false
	}
	var doc map[string]json.RawMessage
	if err := json.Unmarshal(raw, &doc); err != nil || doc == nil {
		return raw, false
	}
	choicesRaw, ok := doc["choices"]
	if !ok {
		return raw, false
	}
	var choices []json.RawMessage
	if err := json.Unmarshal(choicesRaw, &choices); err != nil || len(choices) == 0 {
		return raw, false
	}

	anyChanged := false
	for i, choiceRaw := range choices {
		var choice map[string]json.RawMessage
		if err := json.Unmarshal(choiceRaw, &choice); err != nil || choice == nil {
			continue
		}
		choiceChanged := false
		for _, key := range [2]string{"message", "delta"} {
			subRaw, exists := choice[key]
			if !exists {
				continue
			}
			if nextSub, changed := normalizeChatContainer(subRaw); changed {
				choice[key] = nextSub
				choiceChanged = true
			}
		}
		if choiceChanged {
			encodedChoice, err := json.Marshal(choice)
			if err != nil {
				return raw, false
			}
			choices[i] = encodedChoice
			anyChanged = true
		}
	}
	if !anyChanged {
		return raw, false
	}
	encodedChoices, err := json.Marshal(choices)
	if err != nil {
		return raw, false
	}
	doc["choices"] = encodedChoices
	out, err := json.Marshal(doc)
	if err != nil {
		return raw, false
	}
	return out, true
}

func normalizeChatContainer(raw json.RawMessage) (json.RawMessage, bool) {
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
		return raw, false
	}
	contentRaw, ok := obj["content"]
	if !ok {
		return raw, false
	}
	trimmed := bytes.TrimSpace(contentRaw)
	if len(trimmed) == 0 || trimmed[0] != '[' {
		return raw, false
	}

	var parts []openAIContentPart
	if err := json.Unmarshal(trimmed, &parts); err != nil {
		return raw, false
	}

	var textBuf strings.Builder
	var thinkBuf strings.Builder
	for _, p := range parts {
		switch p.Type {
		case "thinking", "reasoning":
			thinkBuf.WriteString(extractThinkingText(p.Thinking, p.Text))
		case "text", "":
			textBuf.WriteString(p.Text)
		}
	}

	if thinkText := thinkBuf.String(); thinkText != "" {
		var existing string
		if cur, hasReasoning := obj["reasoning_content"]; hasReasoning {
			_ = json.Unmarshal(cur, &existing)
		}
		encoded, err := json.Marshal(existing + thinkText)
		if err != nil {
			return raw, false
		}
		obj["reasoning_content"] = encoded
	}

	if text := textBuf.String(); text != "" {
		encoded, err := json.Marshal(text)
		if err != nil {
			return raw, false
		}
		obj["content"] = encoded
	} else {
		delete(obj, "content")
	}

	out, err := json.Marshal(obj)
	if err != nil {
		return raw, false
	}
	return out, true
}

func extractThinkingText(raw json.RawMessage, fallback string) string {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) > 0 && !bytes.Equal(trimmed, []byte("null")) {
		var s string
		if json.Unmarshal(trimmed, &s) == nil {
			return s
		}
		var nested []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		}
		if json.Unmarshal(trimmed, &nested) == nil {
			var b strings.Builder
			for _, item := range nested {
				if item.Type == "" || item.Type == "text" {
					b.WriteString(item.Text)
				}
			}
			if b.Len() > 0 {
				return b.String()
			}
		}
	}
	return fallback
}

func isMistralEndpoint(u *url.URL) bool {
	if u == nil {
		return false
	}
	host := strings.ToLower(strings.TrimSpace(u.Hostname()))
	return host == "api.mistral.ai" || strings.HasSuffix(host, ".mistral.ai")
}

func isOpenRouterEndpoint(u *url.URL) bool {
	if u == nil {
		return false
	}
	host := strings.ToLower(strings.TrimSpace(u.Hostname()))
	return host == "openrouter.ai" || strings.HasSuffix(host, ".openrouter.ai")
}

// rewriteOpenAIRequest applies endpoint-specific OpenAI Chat Completions
// request rewrites: stripping unsupported messages[].reasoning_content for
// Mistral endpoints, and enabling OpenRouter automatic top-level prompt caching
// for anthropic/* models when no explicit cache_control is already set.
func rewriteOpenAIRequest(req *http.Request) (*http.Request, error) {
	if req == nil || req.Method != http.MethodPost || req.Body == nil {
		return req, nil
	}
	switch {
	case isMistralEndpoint(req.URL):
		return rewriteJSONRequest(req, stripMessageReasoningContent)
	case isOpenRouterEndpoint(req.URL):
		return rewriteJSONRequest(req, injectOpenRouterAnthropicCacheControl)
	default:
		return req, nil
	}
}

func rewriteJSONRequest(req *http.Request, fn func([]byte) ([]byte, bool)) (*http.Request, error) {
	if req == nil || req.Method != http.MethodPost || req.Body == nil {
		return req, nil
	}
	var data []byte
	var err error
	usedGetBody := false
	if req.GetBody != nil {
		rc, gerr := req.GetBody()
		if gerr != nil {
			return nil, gerr
		}
		data, err = io.ReadAll(rc)
		_ = rc.Close()
		usedGetBody = true
	} else {
		data, err = io.ReadAll(req.Body)
		_ = req.Body.Close()
	}
	if err != nil {
		return nil, err
	}

	out, changed := fn(data)
	if !changed {
		if usedGetBody {
			return req, nil
		}
		outgoing := req.Clone(req.Context())
		outgoing.GetBody = func() (io.ReadCloser, error) { return io.NopCloser(bytes.NewReader(data)), nil }
		outgoing.Body, _ = outgoing.GetBody()
		return outgoing, nil
	}

	if usedGetBody {
		_ = req.Body.Close()
	}
	outgoing := req.Clone(req.Context())
	outgoing.GetBody = func() (io.ReadCloser, error) { return io.NopCloser(bytes.NewReader(out)), nil }
	outgoing.Body, _ = outgoing.GetBody()
	outgoing.ContentLength = int64(len(out))
	outgoing.Header.Del("Content-Length")
	return outgoing, nil
}

var ephemeralCacheControl = json.RawMessage(`{"type":"ephemeral"}`)

func injectOpenRouterAnthropicCacheControl(raw []byte) ([]byte, bool) {
	if bytes.Contains(raw, []byte(`"cache_control"`)) {
		return raw, false
	}
	var doc map[string]json.RawMessage
	if err := json.Unmarshal(raw, &doc); err != nil || doc == nil {
		return raw, false
	}
	msgsRaw, hasMessages := doc["messages"]
	if !hasMessages {
		return raw, false
	}
	modelRaw, ok := doc["model"]
	if !ok {
		return raw, false
	}
	var model string
	if err := json.Unmarshal(modelRaw, &model); err != nil {
		return raw, false
	}
	if !strings.HasPrefix(strings.ToLower(strings.TrimSpace(model)), "anthropic/") {
		return raw, false
	}

	if toolsRaw, hasTools := doc["tools"]; hasTools {
		if updatedTools, changed := markLastToolCacheControl(toolsRaw); changed {
			doc["tools"] = updatedTools
		}
	}
	if updatedMsgs, changed := markFirstSystemMessageCacheControl(msgsRaw); changed {
		doc["messages"] = updatedMsgs
	}
	doc["cache_control"] = ephemeralCacheControl

	out, err := json.Marshal(doc)
	if err != nil {
		return raw, false
	}
	return out, true
}

func markLastToolCacheControl(toolsRaw json.RawMessage) (json.RawMessage, bool) {
	var tools []json.RawMessage
	if err := json.Unmarshal(toolsRaw, &tools); err != nil || len(tools) == 0 {
		return toolsRaw, false
	}
	lastIdx := len(tools) - 1
	var tool map[string]json.RawMessage
	if err := json.Unmarshal(tools[lastIdx], &tool); err != nil || tool == nil {
		return toolsRaw, false
	}
	tool["cache_control"] = ephemeralCacheControl
	encodedTool, err := json.Marshal(tool)
	if err != nil {
		return toolsRaw, false
	}
	tools[lastIdx] = encodedTool
	encodedTools, err := json.Marshal(tools)
	if err != nil {
		return toolsRaw, false
	}
	return encodedTools, true
}

func markFirstSystemMessageCacheControl(msgsRaw json.RawMessage) (json.RawMessage, bool) {
	var msgs []json.RawMessage
	if err := json.Unmarshal(msgsRaw, &msgs); err != nil || len(msgs) == 0 {
		return msgsRaw, false
	}
	for i, msgRaw := range msgs {
		var msg map[string]json.RawMessage
		if err := json.Unmarshal(msgRaw, &msg); err != nil || msg == nil {
			continue
		}
		var role string
		if roleRaw, ok := msg["role"]; !ok || json.Unmarshal(roleRaw, &role) != nil || role != "system" {
			continue
		}
		contentRaw, hasContent := msg["content"]
		if !hasContent {
			continue
		}
		updatedContent, changed := attachCacheControlToSystemContent(contentRaw)
		if !changed {
			continue
		}
		msg["content"] = updatedContent
		encodedMsg, err := json.Marshal(msg)
		if err != nil {
			return msgsRaw, false
		}
		msgs[i] = encodedMsg
		encodedMsgs, err := json.Marshal(msgs)
		if err != nil {
			return msgsRaw, false
		}
		return encodedMsgs, true
	}
	return msgsRaw, false
}

func attachCacheControlToSystemContent(contentRaw json.RawMessage) (json.RawMessage, bool) {
	trimmed := bytes.TrimSpace(contentRaw)
	if len(trimmed) == 0 {
		return contentRaw, false
	}
	if trimmed[0] == '"' {
		var text string
		if err := json.Unmarshal(trimmed, &text); err != nil || strings.TrimSpace(text) == "" {
			return contentRaw, false
		}
		parts := []map[string]any{
			{
				"type":          "text",
				"text":          text,
				"cache_control": ephemeralCacheControl,
			},
		}
		out, err := json.Marshal(parts)
		if err != nil {
			return contentRaw, false
		}
		return out, true
	}
	if trimmed[0] == '[' {
		var parts []map[string]json.RawMessage
		if err := json.Unmarshal(trimmed, &parts); err != nil || len(parts) == 0 {
			return contentRaw, false
		}
		for i := len(parts) - 1; i >= 0; i-- {
			var pType, pText string
			if typeRaw, ok := parts[i]["type"]; !ok || json.Unmarshal(typeRaw, &pType) != nil || pType != "text" {
				continue
			}
			if textRaw, ok := parts[i]["text"]; !ok || json.Unmarshal(textRaw, &pText) != nil || strings.TrimSpace(pText) == "" {
				continue
			}
			parts[i]["cache_control"] = ephemeralCacheControl
			out, err := json.Marshal(parts)
			if err != nil {
				return contentRaw, false
			}
			return out, true
		}
	}
	return contentRaw, false
}

func stripMessageReasoningContent(raw []byte) ([]byte, bool) {
	if !bytes.Contains(raw, []byte(`"reasoning_content"`)) {
		return raw, false
	}
	var doc map[string]json.RawMessage
	if err := json.Unmarshal(raw, &doc); err != nil || doc == nil {
		return raw, false
	}
	msgsRaw, ok := doc["messages"]
	if !ok {
		return raw, false
	}
	var msgs []json.RawMessage
	if err := json.Unmarshal(msgsRaw, &msgs); err != nil || len(msgs) == 0 {
		return raw, false
	}

	anyChanged := false
	for i, msgRaw := range msgs {
		var msg map[string]json.RawMessage
		if err := json.Unmarshal(msgRaw, &msg); err != nil || msg == nil {
			continue
		}
		if _, hasReasoning := msg["reasoning_content"]; !hasReasoning {
			continue
		}
		delete(msg, "reasoning_content")
		encodedMsg, err := json.Marshal(msg)
		if err != nil {
			return raw, false
		}
		msgs[i] = encodedMsg
		anyChanged = true
	}
	if !anyChanged {
		return raw, false
	}
	encodedMsgs, err := json.Marshal(msgs)
	if err != nil {
		return raw, false
	}
	doc["messages"] = encodedMsgs
	out, err := json.Marshal(doc)
	if err != nil {
		return raw, false
	}
	return out, true
}
