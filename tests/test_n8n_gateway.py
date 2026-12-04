import json
import os
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from n8n_gateway import DispatchRequest, dispatch_to_n8n


class FakeResponse:
    def __init__(self, body=b'{"workflow_id":"ok"}'):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, limit=-1):
        return self.body[:limit]


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {
            "N8N_GATEWAY_API_KEY": "caller-secret",
            "N8N_WEBHOOK_TOKEN": "webhook-secret",
            "N8N_AGENCY_ID": "agency_123",
            "N8N_ACTION_WEBHOOKS": json.dumps({
                "create_invoice": "https://n8n.example/webhook/invoice"
            }),
            "N8N_TIMEOUT_SECONDS": "8",
        })
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_dispatch_forwards_auth_and_idempotency(self):
        payload = DispatchRequest(
            agency_id="agency_123",
            action="create_invoice",
            idempotency_key="invoice-123-v1",
            data={"lead_id": "lead_123"},
        )
        with patch("n8n_gateway.urllib.request.urlopen", return_value=FakeResponse()) as urlopen:
            result = dispatch_to_n8n(payload, "Bearer caller-secret")

        self.assertEqual(result["status"], "accepted")
        request = urlopen.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer webhook-secret")
        self.assertEqual(request.get_header("Idempotency-key"), "invoice-123-v1")
        self.assertEqual(json.loads(request.data)["agency_id"], "agency_123")
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 8)

    def test_rejects_bad_caller_token(self):
        payload = DispatchRequest(agency_id="agency_123", action="create_invoice")
        with self.assertRaises(HTTPException) as raised:
            dispatch_to_n8n(payload, "Bearer wrong")
        self.assertEqual(raised.exception.status_code, 401)

    def test_rejects_other_agency(self):
        payload = DispatchRequest(agency_id="agency_other", action="create_invoice")
        with self.assertRaises(HTTPException) as raised:
            dispatch_to_n8n(payload, "Bearer caller-secret")
        self.assertEqual(raised.exception.status_code, 403)

    def test_rejects_unconfigured_action_without_network_call(self):
        payload = DispatchRequest(agency_id="agency_123", action="delete_everything")
        with patch("n8n_gateway.urllib.request.urlopen") as urlopen:
            with self.assertRaises(HTTPException) as raised:
                dispatch_to_n8n(payload, "Bearer caller-secret")
        self.assertEqual(raised.exception.status_code, 404)
        urlopen.assert_not_called()

    def test_rejects_non_https_webhook(self):
        os.environ["N8N_ACTION_WEBHOOKS"] = json.dumps({
            "create_invoice": "http://n8n.example/webhook/invoice"
        })
        payload = DispatchRequest(agency_id="agency_123", action="create_invoice")
        with self.assertRaises(HTTPException) as raised:
            dispatch_to_n8n(payload, "Bearer caller-secret")
        self.assertEqual(raised.exception.status_code, 503)

    def test_rejects_oversized_payload(self):
        payload = DispatchRequest(
            agency_id="agency_123", action="create_invoice",
            data={"large": "x" * (17 * 1024)},
        )
        with self.assertRaises(HTTPException) as raised:
            dispatch_to_n8n(payload, "Bearer caller-secret")
        self.assertEqual(raised.exception.status_code, 413)

    def test_maps_upstream_timeout_to_gateway_timeout(self):
        import urllib.error
        payload = DispatchRequest(agency_id="agency_123", action="create_invoice")
        failure = urllib.error.HTTPError(
            "https://n8n.example", 504, "timeout details", {}, None
        )
        with patch("n8n_gateway.urllib.request.urlopen", side_effect=failure):
            with self.assertRaises(HTTPException) as raised:
                dispatch_to_n8n(payload, "Bearer caller-secret")
        self.assertEqual(raised.exception.status_code, 504)
        self.assertEqual(raised.exception.detail, "n8n request timed out")

    def test_hides_upstream_failure_details(self):
        import urllib.error
        payload = DispatchRequest(agency_id="agency_123", action="create_invoice")
        failure = urllib.error.HTTPError(
            "https://n8n.example", 500, "failed", {}, None
        )
        with patch("n8n_gateway.urllib.request.urlopen", side_effect=failure):
            with self.assertRaises(HTTPException) as raised:
                dispatch_to_n8n(payload, "Bearer caller-secret")
        self.assertEqual(raised.exception.status_code, 502)
        self.assertEqual(raised.exception.detail, "n8n request failed")


if __name__ == "__main__":
    unittest.main()
