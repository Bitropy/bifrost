package bedrock

import (
	"testing"

	"github.com/maximhq/bifrost/core/schemas"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestConverseClaude56_NoneAndForcedServerTool(t *testing.T) {
	build := func(model string, params *schemas.ChatParameters) (*BedrockConverseRequest, schemas.Adaptation) {
		ctx := schemas.NewBifrostContext(nil, schemas.NoDeadline)
		req, err := ToBedrockChatCompletionRequest(ctx, &schemas.BifrostChatRequest{
			Provider: schemas.Bedrock, Model: model, Params: params,
			Input: []schemas.ChatMessage{{
				Role:    schemas.ChatMessageRoleUser,
				Content: &schemas.ChatMessageContent{ContentStr: new("hi")},
			}},
		})
		require.NoError(t, err)
		require.NotNil(t, req.AdditionalModelRequestFields)
		return req, schemas.AdaptationsFromContext(ctx)
	}
	for model, older := range map[string]bool{
		"us.anthropic.claude-opus-5-6-v1:0":   false,
		"us.anthropic.claude-sonnet-5-6-v1:0": false,
		"us.anthropic.claude-sonnet-5-v1:0":   true,
	} {
		req, _ := build(model, &schemas.ChatParameters{Reasoning: &schemas.ChatReasoning{Effort: new("none")}})
		_, disabled := req.AdditionalModelRequestFields.Get("thinking")
		assert.Equal(t, older, disabled, "%s: thinking disabled", model)

		req, adapted := build(model, &schemas.ChatParameters{
			Tools:      []schemas.ChatTool{{Type: "bash_20250124", Name: "bash"}},
			ToolChoice: &schemas.ChatToolChoice{ChatToolChoiceStr: new(string(schemas.ChatToolChoiceTypeRequired))},
		})
		_, forced := req.AdditionalModelRequestFields.Get("tool_choice")
		assert.Equal(t, older, forced, "%s: forced tool_choice", model)
		assert.Equal(t, !older, adapted.Has(schemas.AdaptationToolChoice), "%s: adaptation", model)
	}
}
