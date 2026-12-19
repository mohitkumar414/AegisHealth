import contextlib
import io
import os
import py_compile
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from google.genai import types as genai_types

SERVICE_DIR = Path(__file__).resolve().parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

import main  # noqa: E402


class TestPredictionServiceOptimization(unittest.TestCase):
    def test_syntax_and_no_obsolete_references(self):
        main_path = SERVICE_DIR / "main.py"
        py_compile.compile(str(main_path), doraise=True)
        source = main_path.read_text(encoding="utf-8")
        for forbidden in [
            "SentenceTransformer",
            "sentence_transformers",
            "DISEASE_EMBEDDINGS",
            "import numpy",
            "import pandas",
            'patient_name="Alex Rivera"',
            "Prescribed medication",
            "gemini-2.0-flash",
            "gemini-1.5-flash",
            "gemini-2.0-flash-lite-preview-02-05",
            "gemini-1.5-pro",
        ]:
            self.assertNotIn(forbidden, source)

    def test_sanitize_db_url_strips_prisma_schema_param(self):
        sanitized = main._sanitize_db_url_for_psycopg2(
            "postgresql://user:pass@localhost:5432/db?sslmode=require&schema=public"
        )
        self.assertNotIn("schema=", sanitized)
        self.assertIn("sslmode=require", sanitized)

    def test_routes_registered_and_basic_endpoints(self):
        paths = {route.path for route in main.app.routes}
        for expected in [
            "/",
            "/health",
            "/symptoms",
            "/predict",
            "/follow-up-question",
            "/doctor-recommendation",
            "/parse-prescription",
            "/docs",
        ]:
            self.assertIn(expected, paths)

        with TestClient(main.app) as client:
            health_res = client.get("/health")
            self.assertEqual(health_res.status_code, 200)
            self.assertEqual(health_res.json().get("status"), "ok")

            docs_res = client.get("/docs")
            self.assertEqual(docs_res.status_code, 200)

            symptoms_res = client.get("/symptoms")
            self.assertEqual(symptoms_res.status_code, 200)
            self.assertGreater(len(symptoms_res.json().get("symptoms", [])), 100)

    def test_keyword_retrieval_cases(self):
        matches = main.retrieve_matching_diseases("chest pain cough palpitations", limit=5)
        self.assertIn("Disease:", matches)
        self.assertIn("Specialist:", matches)

        self.assertEqual(main.retrieve_matching_diseases("", limit=5), "")
        self.assertEqual(main.retrieve_matching_diseases("   ", limit=5), "")
        self.assertEqual(main.retrieve_matching_diseases("zzzznonexistentxyz", limit=5), "")

    def test_unavailable_ai_fallback_no_fabrication(self):
        with patch.object(main, "gemini_client", None), patch.object(main, "openai_client", None):
            with TestClient(main.app) as client:
                pred_res = client.post(
                    "/predict",
                    json={"symptoms_text": "fever and headache", "symptoms_tags": ["chills"]},
                )
                self.assertEqual(pred_res.status_code, 200)
                data = pred_res.json()
                self.assertFalse(data["success"])
                self.assertTrue(data["follow_up_required"])
                self.assertEqual(data["predictions"], [])
                self.assertEqual(data["model_used"], "Unavailable")

                ocr_res = client.post(
                    "/parse-prescription",
                    json={"text": "Rx: Lisinopril 10mg once daily. Dr. Smith."},
                )
                self.assertEqual(ocr_res.status_code, 200)
                ocr_data = ocr_res.json()
                self.assertFalse(ocr_data["success"])
                self.assertFalse(ocr_data["is_prescription"])
                self.assertIsNone(ocr_data["patient_name"])
                self.assertIsNone(ocr_data["disease"])
                self.assertEqual(ocr_data["medications"], [])

    def test_malformed_ai_json_handled_safely(self):
        mock_gemini = MagicMock()
        mock_gemini.models.generate_content.return_value = MagicMock(text="not valid json {{{")

        with patch.object(main, "gemini_client", mock_gemini), patch.object(main, "openai_client", None):
            with TestClient(main.app) as client:
                pred_res = client.post(
                    "/predict",
                    json={"symptoms_text": "persistent cough", "symptoms_tags": ["cough"]},
                )
                self.assertEqual(pred_res.status_code, 200)
                data = pred_res.json()
                self.assertFalse(data["success"])
                self.assertEqual(data["predictions"], [])
                self.assertEqual(data["model_used"], "Unavailable")

    def test_ai_provider_fallback_to_openai(self):
        mock_gemini = MagicMock()
        mock_gemini.models.generate_content.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED")

        mock_openai = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = '{"follow_up_required": false, "predictions": [{"disease": "Common Cold", "confidence": 0.72, "severity": "Low", "emergency_warning": null, "specialist": "Pulmonologist", "description": "Upper respiratory viral infection.", "precautions": ["rest well"]}], "disclaimer": "Informational only."}'
        mock_openai.chat.completions.create.return_value = MagicMock(choices=[mock_choice])

        with patch.object(main, "gemini_client", mock_gemini), patch.object(main, "openai_client", mock_openai):
            with TestClient(main.app) as client:
                pred_res = client.post(
                    "/predict",
                    json={"symptoms_text": "sneezing and runny nose", "symptoms_tags": ["continuous_sneezing"]},
                )
                self.assertEqual(pred_res.status_code, 200)
                data = pred_res.json()
                self.assertTrue(data["success"])
                self.assertEqual(data["model_used"], "AI")
                self.assertEqual(data["predictions"][0]["disease"], "Common Cold")

    def test_doctor_recommendation_preserves_mapping(self):
        with TestClient(main.app) as client:
            res = client.post("/doctor-recommendation", json={"disease": "hypertension"})
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json(), {"specialty": "Cardiology", "specialist": "Cardiologist"})

    def test_db_connection_closes_safely_on_error_and_success(self):
        mock_cursor = MagicMock()
        mock_cursor.execute.side_effect = RuntimeError("db error")
        mock_conn = MagicMock()
        mock_conn.cursor.return_value = mock_cursor

        with patch.object(main, "get_db_connection", return_value=mock_conn):
            main.startup_event()

        mock_cursor.close.assert_called_once()
        mock_conn.close.assert_called_once()

        ok_cursor = MagicMock()
        ok_cursor.fetchall.return_value = [
            ("TestCondition", "Test description", ["rest"], "General Physician")
        ]
        ok_conn = MagicMock()
        ok_conn.cursor.return_value = ok_cursor

        try:
            with patch.object(main, "get_db_connection", return_value=ok_conn):
                main.startup_event()
            self.assertIn("TestCondition", main.DISEASES_KB)
            ok_cursor.close.assert_called_once()
            ok_conn.close.assert_called_once()
        finally:
            main.DISEASES_KB.pop("TestCondition", None)

    def test_env_loader_skips_on_render_and_no_secret_logs(self):
        with patch.dict(os.environ, {"RENDER": "true"}, clear=False):
            with patch.object(main, "load_dotenv") as mock_load:
                main._load_local_env()
                mock_load.assert_not_called()

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RENDER", None)
            with patch.object(main, "load_dotenv") as mock_load:
                main._load_local_env()
                expected_env = SERVICE_DIR.parent / ".env"
                if expected_env.is_file():
                    mock_load.assert_called_once_with(dotenv_path=expected_env, override=False)

        # Ensure startup + endpoint execution does not print secret values
        secret_markers = [
            v for k in ("GEMINI_API_KEY", "OPENAI_API_KEY", "DATABASE_URL")
            if (v := os.environ.get(k)) and len(v) > 6
        ]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main.startup_event()
        logs = buf.getvalue()
        for secret in secret_markers:
            self.assertNotIn(secret, logs)

    def test_predict_null_disclaimer_falls_back_to_default(self):
        mock_gemini = MagicMock()
        mock_gemini.models.generate_content.return_value = MagicMock(
            text='{"follow_up_required": false, "follow_up_question": null, "predictions": [{"disease": "Migraine", "confidence": 0.85, "severity": "Medium", "emergency_warning": null, "specialist": "Neurologist", "description": "Recurring headache disorder.", "precautions": ["rest in dark quiet room"]}], "disclaimer": null}'
        )

        with patch.object(main, "gemini_client", mock_gemini), patch.object(main, "openai_client", None):
            with TestClient(main.app) as client:
                res = client.post(
                    "/predict",
                    json={"symptoms_text": "severe throbbing headache", "symptoms_tags": ["headache"]},
                )
                self.assertEqual(res.status_code, 200)
                data = res.json()
                self.assertTrue(data["success"])
                self.assertEqual(data["predictions"][0]["disease"], "Migraine")
                self.assertEqual(
                    data["disclaimer"],
                    "This prediction is for informational purposes only and is not a substitute for professional medical advice, diagnosis, or treatment.",
                )

    def test_parse_prescription_null_lists_and_no_phi_in_logs(self):
        mock_gemini = MagicMock()
        mock_gemini.models.generate_content.return_value = MagicMock(
            text='{"is_prescription": true, "patient_name": "Jane Doe", "doctor_name": "Dr. John Smith", "disease": "Hypertension", "medications": null, "symptoms": null, "precautions": null}'
        )

        buf = io.StringIO()
        with patch.object(main, "gemini_client", mock_gemini), patch.object(main, "openai_client", None):
            with contextlib.redirect_stdout(buf):
                with TestClient(main.app) as client:
                    res = client.post(
                        "/parse-prescription",
                        json={"text": "Patient: Jane Doe. Dr. John Smith. Diagnosis: Hypertension."},
                    )

        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["success"])
        self.assertTrue(data["is_prescription"])
        self.assertEqual(data["patient_name"], "Jane Doe")
        self.assertEqual(data["doctor_name"], "Dr. John Smith")
        self.assertEqual(data["disease"], "Hypertension")
        self.assertEqual(data["medications"], [])
        self.assertEqual(data["symptoms"], [])
        self.assertEqual(data["precautions"], [])

        logs = buf.getvalue()
        self.assertIn("OCR parse successful.", logs)
        for sensitive in ["Jane Doe", "Dr. John Smith", "Hypertension", "result_json"]:
            self.assertNotIn(sensitive, logs)

    def test_parse_prescription_non_empty_data_not_logged_on_success(self):
        mock_gemini = MagicMock()
        mock_gemini.models.generate_content.return_value = MagicMock(
            text='{"is_prescription": true, "patient_name": "Patel Patient", "doctor_name": "Dr. Mehta", "disease": "Diabetes", "medications": ["Metformin 500mg"], "symptoms": ["fatigue"], "precautions": ["monitor blood glucose regularly"]}'
        )

        buf = io.StringIO()
        with patch.object(main, "gemini_client", mock_gemini), patch.object(main, "openai_client", None):
            with contextlib.redirect_stdout(buf):
                with TestClient(main.app) as client:
                    res = client.post(
                        "/parse-prescription",
                        json={"text": "Rx Metformin 500mg for Patel Patient by Dr. Mehta"},
                    )

        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["success"])
        self.assertEqual(data["medications"], ["Metformin 500mg"])
        self.assertEqual(data["symptoms"], ["fatigue"])
        self.assertEqual(data["precautions"], ["monitor blood glucose regularly"])

        logs = buf.getvalue()
        self.assertIn("OCR parse successful.", logs)
        for sensitive in [
            "Patel Patient",
            "Dr. Mehta",
            "Diabetes",
            "Metformin 500mg",
            "fatigue",
            "monitor blood glucose regularly",
        ]:
            self.assertNotIn(sensitive, logs)

    def test_gemini_model_config_defaults_and_env_overrides(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GEMINI_MODEL", None)
            os.environ.pop("GEMINI_FALLBACK_MODELS", None)
            self.assertEqual(
                main._get_gemini_models(),
                ["gemini-3.8-flash", "gemini-3.5-flash-lite"],
            )

        with patch.dict(
            os.environ,
            {
                "GEMINI_MODEL": "custom-primary",
                "GEMINI_FALLBACK_MODELS": "custom-primary, custom-fallback-1, , custom-fallback-2",
            },
            clear=False,
        ):
            self.assertEqual(
                main._get_gemini_models(),
                ["custom-primary", "custom-fallback-1", "custom-fallback-2"],
            )

        with patch.dict(
            os.environ,
            {"GEMINI_MODEL": "custom-only", "GEMINI_FALLBACK_MODELS": ""},
            clear=False,
        ):
            self.assertEqual(main._get_gemini_models(), ["custom-only"])

    def test_gemini_primary_model_success_with_typed_config(self):
        mock_gemini = MagicMock()
        mock_gemini.models.generate_content.return_value = MagicMock(
            text='{"follow_up_required": false, "follow_up_question": null, "predictions": [{"disease": "Migraine", "confidence": 0.88, "severity": "Medium", "emergency_warning": null, "specialist": "Neurologist", "description": "Recurring headache disorder.", "precautions": ["rest"]}], "disclaimer": "Informational only."}'
        )

        with (
            patch.dict(os.environ, {}, clear=False),
            patch.object(main, "gemini_client", mock_gemini),
            patch.object(main, "openai_client", None),
        ):
            os.environ.pop("GEMINI_MODEL", None)
            os.environ.pop("GEMINI_FALLBACK_MODELS", None)
            with TestClient(main.app) as client:
                res = client.post(
                    "/predict",
                    json={"symptoms_text": "throbbing headache", "symptoms_tags": ["headache"]},
                )

        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["success"])
        self.assertEqual(data["predictions"][0]["disease"], "Migraine")
        self.assertEqual(mock_gemini.models.generate_content.call_count, 1)
        call_kwargs = mock_gemini.models.generate_content.call_args.kwargs
        self.assertEqual(call_kwargs["model"], "gemini-3.8-flash")
        self.assertIsInstance(call_kwargs["config"], genai_types.GenerateContentConfig)
        self.assertEqual(call_kwargs["config"].response_mime_type, "application/json")

    def test_gemini_404_moves_immediately_to_fallback(self):
        not_found = genai_errors.ClientError(
            404,
            {"error": {"code": 404, "status": "NOT_FOUND", "message": "Model not found"}},
        )
        ok_resp = MagicMock(
            text='{"follow_up_required": false, "follow_up_question": null, "predictions": [{"disease": "Common Cold", "confidence": 0.75, "severity": "Low", "emergency_warning": null, "specialist": "Pulmonologist", "description": "Viral infection.", "precautions": ["rest"]}], "disclaimer": "Informational only."}'
        )
        mock_gemini = MagicMock()
        mock_gemini.models.generate_content.side_effect = [not_found, ok_resp]

        buf = io.StringIO()
        with (
            patch.dict(os.environ, {}, clear=False),
            patch.object(main, "gemini_client", mock_gemini),
            patch.object(main, "openai_client", None),
            patch.object(main.time, "sleep") as mock_sleep,
            contextlib.redirect_stdout(buf),
        ):
            os.environ.pop("GEMINI_MODEL", None)
            os.environ.pop("GEMINI_FALLBACK_MODELS", None)
            with TestClient(main.app) as client:
                res = client.post(
                    "/predict",
                    json={"symptoms_text": "runny nose", "symptoms_tags": ["cough"]},
                )

        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.json()["success"])
        models_called = [c.kwargs["model"] for c in mock_gemini.models.generate_content.call_args_list]
        self.assertEqual(models_called, ["gemini-3.8-flash", "gemini-3.5-flash-lite"])
        mock_sleep.assert_not_called()
        logs = buf.getvalue()
        self.assertIn("category=model_unavailable", logs)
        self.assertIn("http_status=404", logs)
        self.assertIn("api_status=NOT_FOUND", logs)

    def test_gemini_auth_errors_fail_fast_without_fallback(self):
        auth_cases = [
            (401, "UNAUTHENTICATED", "Request had invalid authentication credentials."),
            (403, "PERMISSION_DENIED", "The caller does not have permission."),
            (400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key."),
        ]
        for code, status, msg in auth_cases:
            with self.subTest(code=code, status=status):
                err = genai_errors.ClientError(
                    code,
                    {"error": {"code": code, "status": status, "message": msg}},
                )
                mock_gemini = MagicMock()
                mock_gemini.models.generate_content.side_effect = err

                buf = io.StringIO()
                with (
                    patch.dict(os.environ, {}, clear=False),
                    patch.object(main, "gemini_client", mock_gemini),
                    patch.object(main, "openai_client", None),
                    patch.object(main.time, "sleep") as mock_sleep,
                    contextlib.redirect_stdout(buf),
                ):
                    os.environ.pop("GEMINI_MODEL", None)
                    os.environ.pop("GEMINI_FALLBACK_MODELS", None)
                    with TestClient(main.app) as client:
                        res = client.post(
                            "/predict",
                            json={"symptoms_text": "fever", "symptoms_tags": ["chills"]},
                        )

                self.assertEqual(res.status_code, 200)
                data = res.json()
                self.assertFalse(data["success"])
                self.assertEqual(data["model_used"], "Unavailable")
                self.assertEqual(mock_gemini.models.generate_content.call_count, 1)
                mock_sleep.assert_not_called()
                logs = buf.getvalue()
                self.assertIn("category=auth_error", logs)
                self.assertIn(f"http_status={code}", logs)
                self.assertIn(f"api_status={status}", logs)

    def test_gemini_invalid_request_stops_without_retries(self):
        err = genai_errors.ClientError(
            400,
            {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "Invalid JSON field."}},
        )
        mock_gemini = MagicMock()
        mock_gemini.models.generate_content.side_effect = err

        buf = io.StringIO()
        with (
            patch.dict(os.environ, {}, clear=False),
            patch.object(main, "gemini_client", mock_gemini),
            patch.object(main, "openai_client", None),
            patch.object(main.time, "sleep") as mock_sleep,
            contextlib.redirect_stdout(buf),
        ):
            os.environ.pop("GEMINI_MODEL", None)
            os.environ.pop("GEMINI_FALLBACK_MODELS", None)
            with TestClient(main.app) as client:
                res = client.post(
                    "/predict",
                    json={"symptoms_text": "cough", "symptoms_tags": ["cough"]},
                )

        self.assertEqual(res.status_code, 200)
        self.assertFalse(res.json()["success"])
        self.assertEqual(mock_gemini.models.generate_content.call_count, 1)
        mock_sleep.assert_not_called()
        logs = buf.getvalue()
        self.assertIn("category=invalid_request", logs)
        self.assertIn("http_status=400", logs)
        self.assertIn("api_status=INVALID_ARGUMENT", logs)

    def test_gemini_429_bounded_retries_then_fallback_success(self):
        rate_err = genai_errors.ClientError(
            429,
            {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded."}},
        )
        ok_resp = MagicMock(
            text='{"follow_up_required": false, "follow_up_question": null, "predictions": [{"disease": "Allergy", "confidence": 0.7, "severity": "Low", "emergency_warning": null, "specialist": "Pulmonologist", "description": "Immune reaction.", "precautions": ["avoid allergens"]}], "disclaimer": "Informational only."}'
        )
        mock_gemini = MagicMock()
        mock_gemini.models.generate_content.side_effect = [rate_err, rate_err, rate_err, ok_resp]

        buf = io.StringIO()
        with (
            patch.dict(os.environ, {}, clear=False),
            patch.object(main, "gemini_client", mock_gemini),
            patch.object(main, "openai_client", None),
            patch.object(main.time, "sleep") as mock_sleep,
            contextlib.redirect_stdout(buf),
        ):
            os.environ.pop("GEMINI_MODEL", None)
            os.environ.pop("GEMINI_FALLBACK_MODELS", None)
            with TestClient(main.app) as client:
                res = client.post(
                    "/predict",
                    json={"symptoms_text": "sneezing", "symptoms_tags": ["continuous_sneezing"]},
                )

        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.json()["success"])
        models_called = [c.kwargs["model"] for c in mock_gemini.models.generate_content.call_args_list]
        self.assertEqual(
            models_called,
            [
                "gemini-3.8-flash",
                "gemini-3.8-flash",
                "gemini-3.8-flash",
                "gemini-3.5-flash-lite",
            ],
        )
        sleep_args = [c.args[0] for c in mock_sleep.call_args_list]
        self.assertEqual(sleep_args, [0.5, 1.0])
        logs = buf.getvalue()
        self.assertIn("category=rate_limit", logs)
        self.assertIn("http_status=429", logs)

    def test_gemini_5xx_bounded_retries_all_models_exhausted(self):
        srv_err = genai_errors.ServerError(
            503,
            {"error": {"code": 503, "status": "UNAVAILABLE", "message": "Service temporarily unavailable."}},
        )
        mock_gemini = MagicMock()
        mock_gemini.models.generate_content.side_effect = srv_err

        buf = io.StringIO()
        with (
            patch.dict(os.environ, {}, clear=False),
            patch.object(main, "gemini_client", mock_gemini),
            patch.object(main, "openai_client", None),
            patch.object(main.time, "sleep") as mock_sleep,
            contextlib.redirect_stdout(buf),
        ):
            os.environ.pop("GEMINI_MODEL", None)
            os.environ.pop("GEMINI_FALLBACK_MODELS", None)
            with TestClient(main.app) as client:
                res = client.post(
                    "/predict",
                    json={"symptoms_text": "dizziness", "symptoms_tags": ["dizziness"]},
                )

        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertFalse(data["success"])
        self.assertEqual(data["model_used"], "Unavailable")
        models_called = [c.kwargs["model"] for c in mock_gemini.models.generate_content.call_args_list]
        self.assertEqual(
            models_called,
            [
                "gemini-3.8-flash",
                "gemini-3.8-flash",
                "gemini-3.8-flash",
                "gemini-3.5-flash-lite",
                "gemini-3.5-flash-lite",
                "gemini-3.5-flash-lite",
            ],
        )
        sleep_args = [c.args[0] for c in mock_sleep.call_args_list]
        self.assertEqual(sleep_args, [0.5, 1.0, 0.5, 1.0])
        logs = buf.getvalue()
        self.assertIn("category=server_error", logs)
        self.assertIn("http_status=503", logs)
        self.assertIn("api_status=UNAVAILABLE", logs)

    def test_error_logs_sanitized_no_secrets_or_patient_data(self):
        fake_key = "AIzaSyFakeSecretKeyValue1234567890abcd"
        err = genai_errors.ClientError(
            403,
            {
                "error": {
                    "code": 403,
                    "status": "PERMISSION_DENIED",
                    "message": (
                        f"Denied for key={fake_key} "
                        "Authorization: Bearer super_secret_token_xyz "
                        f"raw={fake_key}"
                    ),
                }
            },
        )
        mock_gemini = MagicMock()
        mock_gemini.models.generate_content.side_effect = err

        buf = io.StringIO()
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": fake_key}, clear=False),
            patch.object(main, "gemini_client", mock_gemini),
            patch.object(main, "openai_client", None),
            contextlib.redirect_stdout(buf),
        ):
            with TestClient(main.app) as client:
                pred_res = client.post(
                    "/predict",
                    json={
                        "symptoms_text": "PrivatePatientUniqueSymptomXYZ",
                        "symptoms_tags": ["chest_pain"],
                    },
                )
                ocr_res = client.post(
                    "/parse-prescription",
                    json={"text": "Patient: UniquePHIJohnDoe Rx: SecretMed999"},
                )

        self.assertFalse(pred_res.json()["success"])
        self.assertNotIn(fake_key, pred_res.text)
        self.assertNotIn("super_secret_token_xyz", pred_res.text)
        self.assertFalse(ocr_res.json()["success"])
        self.assertNotIn(fake_key, ocr_res.text)

        logs = buf.getvalue()
        self.assertIn("model=gemini-3.8-flash", logs)
        self.assertIn("http_status=403", logs)
        self.assertIn("api_status=PERMISSION_DENIED", logs)
        for forbidden in [
            fake_key,
            "super_secret_token_xyz",
            "PrivatePatientUniqueSymptomXYZ",
            "UniquePHIJohnDoe",
            "SecretMed999",
            "chest_pain",
        ]:
            self.assertNotIn(forbidden, logs)

    def test_malformed_prescription_json_handled_safely(self):
        mock_gemini = MagicMock()
        mock_gemini.models.generate_content.return_value = MagicMock(text="invalid-json{{{")

        with (
            patch.object(main, "gemini_client", mock_gemini),
            patch.object(main, "openai_client", None),
        ):
            with TestClient(main.app) as client:
                res = client.post(
                    "/parse-prescription",
                    json={"text": "Patient: Test Rx: Something 10mg"},
                )

        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertFalse(data["success"])
        self.assertFalse(data["is_prescription"])
        self.assertIsNone(data["patient_name"])
        self.assertIsNone(data["disease"])
        self.assertEqual(data["medications"], [])

    def test_gemini_network_errors_bounded_retries_then_fallback_and_unavailable(self):
        ok_resp = MagicMock(
            text='{"follow_up_required": false, "follow_up_question": null, "predictions": [{"disease": "Common Cold", "confidence": 0.7, "severity": "Low", "emergency_warning": null, "specialist": "Pulmonologist", "description": "Viral infection.", "precautions": ["rest"]}], "disclaimer": "Informational only."}'
        )
        max_attempts = main.GEMINI_MAX_RETRIES_PER_MODEL + 1
        expected_backoff = [
            main.GEMINI_BACKOFF_BASE_SECONDS * (2 ** attempt)
            for attempt in range(main.GEMINI_MAX_RETRIES_PER_MODEL)
        ]

        # 1. TimeoutError exhausts retries on primary, then succeeds on fallback model
        with self.subTest(case="timeout_then_fallback_success"):
            timeout_err = TimeoutError("upstream timeout detail")
            mock_gemini = MagicMock()
            mock_gemini.models.generate_content.side_effect = [
                *([timeout_err] * max_attempts),
                ok_resp,
            ]
            buf = io.StringIO()
            with (
                patch.dict(os.environ, {}, clear=False),
                patch.object(main, "gemini_client", mock_gemini),
                patch.object(main, "openai_client", None),
                patch.object(main.time, "sleep") as mock_sleep,
                contextlib.redirect_stdout(buf),
            ):
                os.environ.pop("GEMINI_MODEL", None)
                os.environ.pop("GEMINI_FALLBACK_MODELS", None)
                with TestClient(main.app) as client:
                    res = client.post(
                        "/predict",
                        json={"symptoms_text": "runny nose", "symptoms_tags": ["cough"]},
                    )

            self.assertEqual(res.status_code, 200)
            data = res.json()
            self.assertTrue(data["success"])
            self.assertEqual(data["model_used"], "AI")
            models_called = [
                c.kwargs["model"] for c in mock_gemini.models.generate_content.call_args_list
            ]
            self.assertEqual(
                models_called,
                ["gemini-3.8-flash"] * max_attempts + ["gemini-3.5-flash-lite"],
            )
            sleep_args = [c.args[0] for c in mock_sleep.call_args_list]
            self.assertEqual(sleep_args, expected_backoff)
            logs = buf.getvalue()
            self.assertIn("category=network_error", logs)
            self.assertIn("message=TimeoutError", logs)
            self.assertNotIn("upstream timeout detail", logs)

        # 2. ConnectionError exhausts retries on all models, then returns safe unavailable response
        with self.subTest(case="connection_error_all_models_exhausted"):
            conn_err = ConnectionError("connection reset detail")
            mock_gemini = MagicMock()
            mock_gemini.models.generate_content.side_effect = conn_err
            buf = io.StringIO()
            with (
                patch.dict(os.environ, {}, clear=False),
                patch.object(main, "gemini_client", mock_gemini),
                patch.object(main, "openai_client", None),
                patch.object(main.time, "sleep") as mock_sleep,
                contextlib.redirect_stdout(buf),
            ):
                os.environ.pop("GEMINI_MODEL", None)
                os.environ.pop("GEMINI_FALLBACK_MODELS", None)
                with TestClient(main.app) as client:
                    res = client.post(
                        "/predict",
                        json={"symptoms_text": "dizziness", "symptoms_tags": ["dizziness"]},
                    )

            self.assertEqual(res.status_code, 200)
            data = res.json()
            self.assertFalse(data["success"])
            self.assertTrue(data["follow_up_required"])
            self.assertEqual(data["predictions"], [])
            self.assertEqual(data["model_used"], "Unavailable")
            models_called = [
                c.kwargs["model"] for c in mock_gemini.models.generate_content.call_args_list
            ]
            self.assertEqual(
                models_called,
                ["gemini-3.8-flash"] * max_attempts + ["gemini-3.5-flash-lite"] * max_attempts,
            )
            sleep_args = [c.args[0] for c in mock_sleep.call_args_list]
            self.assertEqual(sleep_args, expected_backoff + expected_backoff)
            logs = buf.getvalue()
            self.assertIn("category=network_error", logs)
            self.assertIn("message=ConnectionError", logs)
            self.assertNotIn("connection reset detail", logs)


if __name__ == "__main__":
    unittest.main()
