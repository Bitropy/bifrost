package anthropic

import (
	"testing"

	"github.com/maximhq/bifrost/core/schemas"
)

// TestRouteStructuredOutput_OptInUnset pins that without the key opt-in (core v1.21.0's
// useNativeStructuredOutput) the route is the pinned fork's: native where the provider takes
// the format (none beside citations), and on Vertex Claude 4.5+ only where the stand-in cannot
// be forced and there are no citations; the stand-in everywhere else. With the opt-in, a
// synthetic-output host goes native.
func TestRouteStructuredOutput_OptInUnset(t *testing.T) {
	t.Parallel()
	pinned := func(p schemas.ModelProvider, caps schemas.ModelCaps, unforceable, citations bool) structuredOutputRoute {
		if !ProviderRequiresSyntheticStructuredOutput(p) {
			if citations {
				return structuredOutputNone
			}
			return structuredOutputNative
		}
		if p == schemas.Vertex && unforceable && !citations && caps.SupportsNativeStructuredOutput(IsClaude45Plus(caps.Model())) {
			return structuredOutputNative
		}
		return structuredOutputStandIn
	}
	for _, p := range []schemas.ModelProvider{schemas.Anthropic, schemas.Vertex, schemas.Azure, schemas.BedrockMantle} {
		for _, model := range []string{"claude-sonnet-4-5", "claude-3-7-sonnet"} {
			caps := schemas.ResolveModelCaps(p, model)
			for _, unforceable := range []bool{false, true} {
				for _, citations := range []bool{false, true} {
					want := pinned(p, caps, unforceable, citations)
					if got := routeStructuredOutput(p, caps, false, unforceable, citations); got != want {
						t.Errorf("%s/%s unforceable=%v citations=%v: route %d, want the pinned %d", p, model, unforceable, citations, got, want)
					}
					if ProviderRequiresSyntheticStructuredOutput(p) {
						if got := routeStructuredOutput(p, caps, true, unforceable, citations); got != structuredOutputNative {
							t.Errorf("%s/%s opted in: route %d, want native", p, model, got)
						}
					}
				}
			}
		}
	}
}
