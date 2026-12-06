import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock

import speech_recognition as sr

from src.transcriber import AudioTranscriber


class TestAudioTranscriber(unittest.TestCase):
    def setUp(self):
        # Реальный временный WAV с тишиной: 0.1 с, 16 кГц, моно, 16 бит
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)

        self.wav_path = Path(tmp_dir.name) / "sample.wav"
        with wave.open(str(self.wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * 1600)

        # Мок движка: обращаемся к сети, но не к файловой системе
        self.recognizer = MagicMock(spec=sr.Recognizer)
        self.audio = MagicMock(spec=sr.AudioData)
        self.recognizer.record.return_value = self.audio

        self.transcriber = AudioTranscriber(recognizer=self.recognizer)

    # --- Базовая транскрибация ---

    def test_transcribe_file_success(self):
        self.recognizer.recognize_google.return_value = "Привет мир"

        result = self.transcriber.transcribe_file(self.wav_path, language="ru-RU")

        self.assertEqual(result, "Привет мир")
        self.recognizer.recognize_google.assert_called_once_with(
            self.audio, language="ru-RU"
        )

    def test_transcribe_file_unknown_value(self):
        self.recognizer.recognize_google.side_effect = sr.UnknownValueError()

        result = self.transcriber.transcribe_file(self.wav_path)

        self.assertEqual(result, "Распознавание не удалось: речь неразборчива")

    def test_transcribe_file_request_error(self):
        self.recognizer.recognize_google.side_effect = sr.RequestError("нет сети")

        result = self.transcriber.transcribe_file(self.wav_path)

        self.assertIn("Ошибка сервиса распознавания", result)

    def test_unsupported_engine(self):
        with self.assertRaises(ValueError):
            self.transcriber.transcribe_file(self.wav_path, engine="yandex")

    def test_file_not_found(self):
        missing = self.wav_path.parent / "missing.wav"

        with self.assertRaises(FileNotFoundError) as ctx:
            self.transcriber.transcribe_file(missing)

        self.assertIn("Аудиофайл не найден", str(ctx.exception))
        self.recognizer.recognize_google.assert_not_called()

    # --- Confidence score (show_all=True) ---

    def test_confidence_high(self):
        self.recognizer.recognize_google.return_value = {
            "alternative": [{"transcript": "тестовая фраза", "confidence": 0.95}]
        }

        result = self.transcriber.transcribe_with_confidence(self.wav_path, min_confidence=0.8)

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["text"], "тестовая фраза")
        self.assertEqual(result["confidence"], 0.95)

    def test_confidence_low(self):
        self.recognizer.recognize_google.return_value = {
            "alternative": [{"transcript": "непонятная фраза", "confidence": 0.65}]
        }

        result = self.transcriber.transcribe_with_confidence(self.wav_path, min_confidence=0.8)

        self.assertEqual(result["status"], "low_confidence")
        self.assertEqual(result["confidence"], 0.65)

    def test_confidence_empty_response(self):
        self.recognizer.recognize_google.return_value = {}

        result = self.transcriber.transcribe_with_confidence(self.wav_path)

        self.assertEqual(result["status"], "no_alternatives")
        self.assertEqual(result["text"], "")

    def test_confidence_missing_field(self):
        # Google иногда не возвращает confidence — не должны упасть
        self.recognizer.recognize_google.return_value = {
            "alternative": [{"transcript": "без оценки"}]
        }

        result = self.transcriber.transcribe_with_confidence(self.wav_path)

        self.assertEqual(result["status"], "low_confidence")
        self.assertEqual(result["confidence"], 0.0)

    def test_show_all_flag_is_passed(self):
        self.recognizer.recognize_google.return_value = {"alternative": []}

        self.transcriber.transcribe_with_confidence(self.wav_path, language="en-US")

        self.recognizer.recognize_google.assert_called_once_with(
            self.audio, language="en-US", show_all=True
        )


if __name__ == "__main__":
    unittest.main()