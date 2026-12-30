package bifrost

import (
	"fmt"
	"net/http"

	"github.com/maximhq/bifrost/core/schemas"
)

// passthroughPolicyRoute is the version and path a policy matches: a ClaudeRoute request is checked
// as the Anthropic route the client called, on every provider.
func passthroughPolicyRoute(req *schemas.BifrostPassthroughRequest) (apiVersion, path string) {
	if req.ClaudeRoute != "" {
		return "", req.ClaudeRoute.AnthropicPath()
	}
	return req.APIVersion, req.Path
}

// passthroughRouteAllowed reports whether a provider's passthrough policy forwards req.
// Host-backed routes (UpstreamURL) are not governed by the provider policy: they carry their
// own fixed route list and the caller's credential.
func passthroughRouteAllowed(policy *schemas.PassthroughPolicy, req *schemas.BifrostPassthroughRequest) bool {
	if policy == nil || req.UpstreamURL != "" {
		return true
	}
	apiVersion, path := passthroughPolicyRoute(req)
	for i := range policy.AllowedRoutes {
		if policy.AllowedRoutes[i].Matches(req.Method, apiVersion, path) {
			return true
		}
	}
	return false
}

// newPassthroughRouteNotAllowedError names the route as the client called it, so the
// operator can copy it into the provider's allowed routes.
func newPassthroughRouteNotAllowedError(provider schemas.ModelProvider, requestType schemas.RequestType, req *schemas.BifrostPassthroughRequest) schemas.BifrostError {
	apiVersion, routePath := passthroughPolicyRoute(req)
	if apiVersion != "" {
		routePath = "/" + apiVersion + routePath
	}
	return schemas.BifrostError{
		IsBifrostError: true,
		StatusCode:     new(http.StatusForbidden),
		Error: &schemas.ErrorField{
			Message: fmt.Sprintf("passthrough route %s %s is not allowed for provider %s; add it to the provider's passthrough allowed routes", req.Method, routePath, provider),
			Code:    new("passthrough_route_not_allowed"),
		},
		ExtraFields: schemas.BifrostErrorExtraFields{
			Provider:               provider,
			RequestType:            requestType,
			OriginalModelRequested: req.Model,
			ResolvedModelUsed:      req.Model,
		},
	}
}

// callerCredentialRefused is the refusal's Go cause. It answers Undialled, so an embedder can tell the refusal from a
// provider's own 503, which carries no cause of this kind.
type callerCredentialRefused struct{ provider schemas.ModelProvider }

func (e callerCredentialRefused) Error() string {
	return fmt.Sprintf("provider %s changed while the call waited, so the caller's own credential was not sent; send the request again", e.provider)
}

// Undialled reports that no provider was contacted.
func (callerCredentialRefused) Undialled() bool { return true }

// newCallerCredentialRefusedError is retryable: the caller reads the scope from the provider's config before it sends,
// so a call refused here waited while that config changed.
func newCallerCredentialRefusedError(provider schemas.ModelProvider, requestType schemas.RequestType, model string) schemas.BifrostError {
	cause := callerCredentialRefused{provider}
	return schemas.BifrostError{
		IsBifrostError: true,
		StatusCode:     new(http.StatusServiceUnavailable),
		Error: &schemas.ErrorField{
			Message: cause.Error(),
			Error:   cause,
			Code:    new("caller_credential_refused"),
		},
		ExtraFields: schemas.BifrostErrorExtraFields{
			Provider:               provider,
			RequestType:            requestType,
			OriginalModelRequested: model,
			ResolvedModelUsed:      model,
		},
	}
}
