import contextlib
import io
import os
import py_compile
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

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


if __name__ == "__main__":
    unittest.main()
