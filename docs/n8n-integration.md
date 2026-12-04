# Optional n8n integration gateway

EstateFlow already handles lead intake, Meta webhooks, messaging and voice integrations, email delivery, scheduling, and calendar feeds in Python. Keep those working paths enabled. Use this gateway only for a missing-app action that you deliberately configure.

## Configure the gateway

Set these values in the application host's private environment (for Render, use the service's Environment page). Do not commit real credentials.

- `N8N_GATEWAY_API_KEY`: strong random secret required by callers of EstateFlow's dispatch endpoint.
- `N8N_WEBHOOK_TOKEN`: separate strong secret sent from EstateFlow to n8n as `Authorization: Bearer ...`.
- `N8N_AGENCY_ID`: the one agency identifier this deployment is allowed to serve. Requests with any other identifier are rejected. This is a single-agency boundary; run isolated deployments or add trusted tenant authentication before serving multiple agencies from one process.
- `N8N_ACTION_WEBHOOKS`: JSON object mapping explicit action names to their production HTTPS webhook URLs, for example `{"create_invoice":"https://n8n.example.com/webhook/estateflow/create-invoice"}`. Only these action names can dispatch. The gateway rejects non-HTTPS URLs.
- `N8N_TIMEOUT_SECONDS`: request timeout from 1 to 30 seconds; defaults to 8.

Call `POST /api/v1/integrations/n8n/dispatch` with a bearer token matching `N8N_GATEWAY_API_KEY` and a JSON body:

```json
{
  "agency_id": "agency_123",
  "action": "create_invoice",
  "idempotency_key": "invoice-lead-482-v1",
  "data": {
    "lead_id": "lead_482",
    "amount": 250
  }
}
```

The gateway validates the body, enforces the configured agency, checks the action allowlist, applies a bounded timeout, and forwards the webhook bearer token. It returns generic errors without forwarding n8n's error text. The optional idempotency key is forwarded in both the JSON body and the `Idempotency-Key` header. Make the n8n workflow deduplicate on that key (scoped by agency and action) before performing side effects; the gateway does not claim exactly-once execution.

## Import and configure an n8n workflow

1. In n8n, create or import a workflow for one action. Set a **Webhook** trigger to POST and use a unique production path. Publish the workflow and copy its production URL (test URLs only work while listening for a test event).
2. Protect the Webhook trigger with **Header Auth**. Set the header name to `Authorization` and the value to `Bearer <same N8N_WEBHOOK_TOKEN>`. If the n8n version/hosting setup does not support this auth mode, validate the same bearer token in an early Code/IF node and stop execution on failure.
3. Add a Switch node that checks `action`, or create one workflow per action and use the action-specific URL. Reject unexpected actions and agency IDs before calling external services.
4. Add a deduplication check using `agency_id + action + idempotency_key` before any non-idempotent side effect. Persist processed keys in a store with suitable retention.
5. For each external app, add its n8n node and select an OAuth credential. Create the OAuth credential in n8n's Credentials area using the provider's current OAuth app/client setup, required scopes, and redirect URL shown by n8n. Complete consent, then select the saved credential on the node. Keep client secrets and refresh tokens in n8n's credential store; never place them in this repository or send them through the EstateFlow gateway.
6. Test with a non-production action and verify the agency, action, and idempotency checks. Then activate the workflow and add only its production HTTPS URL to `N8N_ACTION_WEBHOOKS`.

Import JSON from the workflow editor's **Workflow → Import from File** menu, or copy the workflow JSON and paste it onto the editor canvas. Then configure credentials after import. Exported workflows may include credential names and IDs, so anonymize them before sharing; never include authentication headers or secrets in workflow JSON. n8n's current production webhook flow registers the production URL when you publish the workflow. Review imported nodes and expressions before activation, since workflows can execute external side effects.

The repository does not prescribe an app-specific OAuth workflow because the missing app and its required scopes are selected by the operator. Use n8n's official node and credential documentation for that provider.
